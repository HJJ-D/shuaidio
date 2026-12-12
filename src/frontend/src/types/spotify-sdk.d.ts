// Spotify Web Playback SDK 类型声明。
// 官方未发 npm @types 包；我们只声明用到的部分。
// 参考: https://developer.spotify.com/documentation/web-playback-sdk

export {};

declare global {
  interface Window {
    /** SDK 脚本加载完成时调用一次。 */
    onSpotifyWebPlaybackSDKReady?: () => void;
    Spotify?: typeof Spotify;
  }

  namespace Spotify {
    interface PlayerInit {
      name: string;
      getOAuthToken: (cb: (token: string) => void) => void;
      volume?: number; // 0..1
    }

    /** 简化版 — 只列我们用到的字段。完整定义见官方文档。 */
    interface Track {
      id: string | null;          // spotify track id (null 偶尔出现，比如广告)
      uri: string;                // spotify:track:xxx
      name: string;
      duration_ms: number;
      artists: { name: string; uri: string }[];
      album: { name: string; uri: string; images: { url: string }[] };
    }

    interface PlayerState {
      paused: boolean;
      position: number;           // ms
      duration: number;           // ms
      track_window: {
        current_track: Track;
        previous_tracks: Track[];
        next_tracks: Track[];
      };
      context: { uri: string | null; metadata: Record<string, unknown> | null };
      timestamp: number;
    }

    type ReadyEvent = { device_id: string };
    type NotReadyEvent = { device_id: string };
    type ErrorEvent = { message: string };

    type EventMap = {
      ready: ReadyEvent;
      not_ready: NotReadyEvent;
      player_state_changed: PlayerState | null;
      initialization_error: ErrorEvent;
      authentication_error: ErrorEvent;
      account_error: ErrorEvent;
      playback_error: ErrorEvent;
      autoplay_failed: void;
    };

    class Player {
      constructor(init: PlayerInit);
      connect(): Promise<boolean>;
      disconnect(): void;
      addListener<K extends keyof EventMap>(
        event: K,
        cb: (data: EventMap[K]) => void,
      ): boolean;
      removeListener(event: keyof EventMap): boolean;
      getCurrentState(): Promise<PlayerState | null>;
      setName(name: string): Promise<void>;
      getVolume(): Promise<number>;
      setVolume(volume: number): Promise<void>;
      pause(): Promise<void>;
      resume(): Promise<void>;
      togglePlay(): Promise<void>;
      seek(position_ms: number): Promise<void>;
      previousTrack(): Promise<void>;
      nextTrack(): Promise<void>;
      activateElement(): Promise<void>;
    }
  }
}
