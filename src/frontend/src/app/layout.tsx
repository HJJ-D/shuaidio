import type { Metadata, Viewport } from "next";
import { VT323, Special_Elite, JetBrains_Mono } from "next/font/google";
import Script from "next/script";
import "./globals.css";
import "./mobile.css";

const vt323 = VT323({
  variable: "--font-vt323",
  subsets: ["latin"],
  weight: "400",
  display: "swap",
});

const specialElite = Special_Elite({
  variable: "--font-special-elite",
  subsets: ["latin"],
  weight: "400",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-jetbrains-mono",
  subsets: ["latin"],
  weight: ["400", "500", "700"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "MoodDJ",
  description: "Your personal AI DJ",
};

export const viewport: Viewport = {
  viewportFit: "cover",
  themeColor: "#d9c9a8",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html
      lang="en"
      className={`${vt323.variable} ${specialElite.variable} ${jetbrainsMono.variable}`}
    >
      <body>
        {children}
        {/*
          Spotify Web Playback SDK. 注入到全局，由 useSpotifyPlayer hook 等
          window.onSpotifyWebPlaybackSDKReady 触发后初始化 Player。
          afterInteractive: 等首屏渲染完再加载，不阻塞首屏。
        */}
        <Script
          src="https://sdk.scdn.co/spotify-player.js"
          strategy="afterInteractive"
        />
      </body>
    </html>
  );
}
