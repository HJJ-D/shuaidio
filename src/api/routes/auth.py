"""Spotify OAuth for the single-user desktop and HTTPS web player."""

from __future__ import annotations

import logging
import os
import secrets
from threading import Lock
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from requests import RequestException
from spotipy.exceptions import SpotifyOauthError
from spotipy.oauth2 import SpotifyOAuth

from src.services.spotify.auth import spotify_oauth

log = logging.getLogger(__name__)
router = APIRouter()

LOGIN_PATH = "/api/auth/spotify/login"
CALLBACK_PATH = "/api/auth/spotify/callback"
STATE_COOKIE = "__Host-mooddj_spotify_state"
NO_STORE = {"Cache-Control": "no-store"}
_oauth_lock = Lock()


class SpotifyTokenResponse(BaseModel):
    access_token: str
    expires_at: int
    token_type: str = "Bearer"


def _web_callback(request: Request) -> str | None:
    origin = urlsplit(os.environ.get("SPOTIFY_WEB_ORIGIN", "").strip().rstrip("/"))
    if (
        origin.scheme == "https"
        and origin.netloc
        and not (origin.path or origin.query or origin.fragment or origin.username)
        and request.headers.get("host", "").lower() == origin.netloc.lower()
    ):
        return f"{origin.geturl()}{CALLBACK_PATH}"
    return None


def _cached_token(oauth: SpotifyOAuth) -> dict | None:
    try:
        return oauth.validate_token(oauth.cache_handler.get_cached_token())
    except SpotifyOauthError as exc:
        if exc.error == "invalid_grant":
            return None
        raise


@router.get("/auth/spotify-token", response_model=SpotifyTokenResponse)
def get_spotify_token(request: Request, response: Response) -> SpotifyTokenResponse:
    callback = _web_callback(request)
    try:
        with _oauth_lock:
            token = _cached_token(spotify_oauth(redirect_uri=callback))
    except (KeyError, RequestException, SpotifyOauthError) as exc:
        log.warning("Spotify token lookup failed: %s", type(exc).__name__)
        raise HTTPException(502, "Spotify token unavailable", headers=NO_STORE) from exc

    if not token:
        raise HTTPException(
            401,
            detail={"connect_url": LOGIN_PATH if callback else None},
            headers=NO_STORE,
        )

    response.headers.update(NO_STORE)
    return SpotifyTokenResponse(
        access_token=token["access_token"],
        expires_at=int(token["expires_at"]),
    )


@router.get("/auth/spotify/login", include_in_schema=False)
def spotify_login(request: Request) -> RedirectResponse:
    callback = _web_callback(request)
    if not callback:
        raise HTTPException(404, "Spotify web authorization is unavailable")

    state = secrets.token_urlsafe(32)
    url = spotify_oauth(redirect_uri=callback).get_authorize_url(state=state)
    response = RedirectResponse(url, status_code=303, headers=NO_STORE)
    response.set_cookie(STATE_COOKIE, state, max_age=600, secure=True, httponly=True)
    return response


@router.get("/auth/spotify/callback", include_in_schema=False)
def spotify_callback(
    request: Request, code: str = "", state: str = "", error: str = ""
) -> RedirectResponse:
    callback = _web_callback(request)
    if not callback:
        raise HTTPException(404, "Spotify web authorization is unavailable")

    expected = request.cookies.get(STATE_COOKIE, "")
    valid_state = bool(expected) and secrets.compare_digest(state.encode(), expected.encode())
    result = "cancelled" if valid_state and error == "access_denied" else "failed"
    if code and not error and valid_state:
        oauth = spotify_oauth(redirect_uri=callback)
        try:
            with _oauth_lock:
                # The first successful authorization owns this single-user instance.
                if not _cached_token(oauth):
                    oauth.get_access_token(code, as_dict=False, check_cache=False)
            result = "connected"
        except (RequestException, SpotifyOauthError) as exc:
            log.warning("Spotify code exchange failed: %s", type(exc).__name__)

    response = RedirectResponse(f"/?spotify={result}", status_code=303, headers=NO_STORE)
    response.delete_cookie(STATE_COOKIE, secure=True, httponly=True)
    return response
