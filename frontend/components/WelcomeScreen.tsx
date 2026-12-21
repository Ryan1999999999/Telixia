"use client";

import { ArrowUpRight, FileSearch, Receipt, Scale, Wifi } from "lucide-react";
import { TelixiaLogo } from "@/components/TelixiaLogo";

interface Props {
  onAsk: (question: string) => void;
  disabled?: boolean;
}

const SUGGESTIONS = [
  { q: "Quels sont les tarifs des offres Livebox Fibre ?", Icon: Receipt },
  { q: "Comparez les conditions de résiliation des offres Orange.", Icon: Scale },
  { q: "Quels sont les frais de résiliation ?", Icon: FileSearch },
  { q: "Quelles sont les différences entre les offres Internet Orange ?", Icon: Wifi },
];

/** Empty conversation: brand, what Telixia does, and suggested questions (sent on click). */
export function WelcomeScreen({ onAsk, disabled = false }: Props) {
  return (
    <div className="mx-auto flex w-full max-w-2xl flex-col items-center px-4 pb-8 pt-12 text-center sm:pt-20">
      <TelixiaLogo size={44} />
      <h2 className="mt-5 text-2xl font-semibold tracking-tight text-fg">Bonjour, je suis Telixia</h2>
      <p className="mt-2 max-w-md text-[15px] leading-relaxed text-muted">
        Posez vos questions sur les offres, tarifs et conditions contractuelles Orange. Chaque réponse est
        reliée aux documents d&apos;origine, citation par citation.
      </p>

      <div className="mt-8 grid w-full gap-2.5 sm:grid-cols-2">
        {SUGGESTIONS.map(({ q, Icon }) => (
          <button
            key={q}
            type="button"
            disabled={disabled}
            onClick={() => onAsk(q)}
            className="group flex items-start gap-3 rounded-xl border border-line bg-surface p-3.5 text-left text-sm text-fg shadow-soft transition-colors hover:border-accent/40 hover:bg-accent/[0.04] focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50 disabled:opacity-50"
          >
            <span className="mt-0.5 inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-accent/10 text-accent">
              <Icon className="h-4 w-4" aria-hidden />
            </span>
            <span className="flex-1 leading-snug">{q}</span>
            <ArrowUpRight
              className="mt-0.5 h-4 w-4 shrink-0 text-muted opacity-0 transition-opacity group-hover:opacity-100"
              aria-hidden
            />
          </button>
        ))}
      </div>
    </div>
  );
}
