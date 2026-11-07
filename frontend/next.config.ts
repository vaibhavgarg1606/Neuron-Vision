
import type { NextConfig } from "next";

const backendUrl = (process.env.BACKEND_URL ?? "").replace(/\/+$/, "");
if (!backendUrl) {
  throw new Error("BACKEND_URL is not set (see frontend/.env.local.example).");
}

const allowedDevOrigins = (process.env.ALLOWED_DEV_ORIGINS ?? "")
  .split(",")
  .map((origin) => origin.trim())
  .filter(Boolean);

const nextConfig: NextConfig = {
  reactCompiler: true,
  allowedDevOrigins,
  // Django routes end in "/"; Next must not strip it before the rewrite.
  skipTrailingSlashRedirect: true,

  images: {
    remotePatterns: [
      {
        protocol: "https",
        hostname: "images.unsplash.com",
      },
    ],
  },

  async rewrites() {
    return [
      // The slash-terminated rule comes first so the trailing slash survives; query strings are forwarded by Next.
      {
        source: "/backend/:path*/",
        destination: `${backendUrl}/:path*/`,
      },
    ];
  },
};

export default nextConfig;
