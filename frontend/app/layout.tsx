import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Telixia · Copilote contrats Orange",
  description: "Assistant RAG gouverné : réponses sourcées sur les documents contractuels Orange.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="fr">
      <body className="font-sans text-slate-900 antialiased">{children}</body>
    </html>
  );
}
