import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import { Navbar } from "@/components/layout/navbar";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "NeuroVision | Neural Network Explorer",
  description: "NeuroVision | Neural Network Explorer",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className={`${geistSans.variable} ${geistMono.variable} bg-background text-foreground antialiased selection:bg-cyan-400/20`}>
        <div className="app-shell pt-20">
          <Navbar />
          {children}
        </div>
        <p role="alert" className="screen-notice p-4 text-center">
          Please widen the window to at least 320 pixels or rotate your device to use NeuroVision.
        </p>
      </body>
    </html>
  );
}
