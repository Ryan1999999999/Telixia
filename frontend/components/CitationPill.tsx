"use client";

import type { Citation } from "@/lib/types";
import { citationLabel, fmtPercent } from "@/lib/format";

interface Props {
  n: number;
  citation: Citation | undefined;   // undefined = the answer cites a source that does not exist
  onOpen: (citation: Citation) => void;
  /** "inline" inside the answer text; "list" in the sources row under the answer */
  variant?: "inline" | "list";
}

const BASE =
  "inline-flex h-[18px] min-w-[18px] items-center justify-center rounded-[5px] border px-1 text-[11px] font-semibold leading-none tabular-nums transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50";

/**
 * A source reference [n]. Green = a source the answer actually cites (the backend's citation
 * check marks it `cited`); neutral = retrieved but not cited; red struck = cites a source that
 * does not exist. Opens the source panel on click.
 */
export function CitationPill({ n, citation, onOpen, variant = "inline" }: Props) {
  const spacing = variant === "inline" ? "mx-0.5 -translate-y-[1px]" : "";

  if (!citation) {
    return (
      <span
        title="Citation invalide : cette source n'existe pas"
        className={`${BASE} ${spacing} border-danger/30 bg-danger/10 text-danger line-through`}
      >
        {n}
      </span>
    );
  }

  const cited = citation.cited || variant === "inline";
  const tone = cited
    ? "border-success/25 bg-success/10 text-success hover:bg-success/20"
    : "border-line bg-surface-2 text-muted hover:text-fg";

  return (
    <button
      type="button"
      onClick={() => onOpen(citation)}
      title={`${citationLabel(citation)} · confiance estimée ${fmtPercent(citation.confidence)}${
        citation.cited ? "" : " · non citée"
      }`}
      aria-label={`Source ${n} : ${citationLabel(citation)}`}
      className={`${BASE} ${spacing} ${tone}`}
    >
      {n}
    </button>
  );
}
