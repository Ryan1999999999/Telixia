import type { Config } from "tailwindcss";

const config: Config = {
  // Tailwind only generates the classes it finds in these files. lib/ and hooks/ are included
  // because lib/format.ts holds the confidence colours (bg-emerald-500, bg-amber-100...).
  content: [
    "./pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./lib/**/*.{js,ts,jsx,tsx}",
    "./hooks/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {},
  },
  plugins: [],
};

export default config;
