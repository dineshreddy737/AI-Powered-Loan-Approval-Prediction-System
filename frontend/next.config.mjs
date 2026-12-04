/** @type {import('next').NextConfig} */
const backend = (process.env.API_BACKEND_URL || "https://loanintel-ai-api.vercel.app").replace(/\/$/, "");
if (!/^https:\/\/[a-zA-Z0-9.-]+$/.test(backend)) {
  throw new Error("API_BACKEND_URL must be a valid HTTPS origin");
}
const nextConfig = {
  reactStrictMode: true,
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${backend}/api/:path*` }];
  },
};
export default nextConfig;
