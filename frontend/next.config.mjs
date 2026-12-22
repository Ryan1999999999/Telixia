/** @type {import('next').NextConfig} */
const nextConfig = {
  // Standalone build: `next build` writes a minimal server (.next/standalone/server.js) with only the
  // node_modules files it actually uses, which keeps the production Docker image small.
  output: "standalone",
};

export default nextConfig;
