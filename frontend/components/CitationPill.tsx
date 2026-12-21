"use client";

import type { Citation } from "@/lib/types";
import { confidenceLevel, fmtPercent, LEVEL_STYLES, citationLabel } from "@/lib/format";

interface Props {
  n: number;
  citation: Citation | undefined;       // undefined = the answer cites a source that does not exist
  onOpen: (citation: Citation) => void;
}

/** The clickable [n] inside the answer. Its colour is the source's confidence level. */
export function CitationPill({ n, citation, onOpen }: Props) {
  if (!citation) {
    return (
      <span
        title="Citation invalide : cette source n'existe pas"
        className="mx-0.5 inline-flex items-center rounded border border-red-400 bg-red-50 px-1.5 text-xs font-semibold text-red-700 line-through"
      >
        {n}
      </span>
    );
  }
  const level = confidenceLevel(citation.confidence);
  return (
    <button
      type="button"
      onClick={() => onOpen(citation)}
      title={`${citationLabel(citation)} — confiance ${fmtPercent(citation.confidence)}`}
      className={`mx-0.5 inline-flex items-center rounded border px-1.5 text-xs font-semibold align-baseline hover:brightness-95 focus:outline-none focus:ring-2 focus:ring-orange-400 ${LEVEL_STYLES[level].pill}`}
    >
      {n}
    </button>
  );
}
