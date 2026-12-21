/**
 * Small display helpers shared by the components: confidence colours, durations,
 * KPI computations and the [n] -> clickable pill transformation.
 */

import type { Citation, DoneEvent, Reasoning } from "@/lib/types";

// Thresholds from the S5 slides: green > 0.85, amber 0.70..0.85, red < 0.70.
export const CONF_GREEN = 0.85;
export const CONF_AMBER = 0.7;

export type ConfidenceLevel = "high" | "medium" | "low" | "unknown";

export function confidenceLevel(c: number | null | undefined): ConfidenceLevel {
  if (c === null || c === undefined) return "unknown";
  if (c > CONF_GREEN) return "high";
  if (c >= CONF_AMBER) return "medium";
  return "low";
}

export const LEVEL_STYLES: Record<ConfidenceLevel, { pill: string; bar: string; text: string; dot: string; label: string }> = {
  high: {
    pill: "bg-success/10 text-success border-success/25",
    bar: "bg-success",
    text: "text-success",
    dot: "bg-success",
    label: "Élevée",
  },
  medium: {
    pill: "bg-warning/10 text-warning border-warning/30",
    bar: "bg-warning",
    text: "text-warning",
    dot: "bg-warning",
    label: "Moyenne",
  },
  low: {
    pill: "bg-danger/10 text-danger border-danger/25",
    bar: "bg-danger",
    text: "text-danger",
    dot: "bg-danger",
    label: "Faible",
  },
  unknown: {
    pill: "bg-surface-2 text-muted border-line",
    bar: "bg-muted",
    text: "text-muted",
    dot: "bg-muted",
    label: "Inconnue",
  },
};

/** 48218.3 -> "48.2 s", 324 -> "0.32 s", null -> "—" */
export function fmtSeconds(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return "—";
  const s = ms / 1000;
  return s < 10 ? `${s.toFixed(2)} s` : `${s.toFixed(1)} s`;
}

export function fmtPercent(x: number | null | undefined): string {
  return x === null || x === undefined ? "—" : `${Math.round(x * 100)} %`;
}

/** Mean confidence of the sources the answer cites (all sources if it cites none). */
export function meanConfidence(citations: Citation[]): number | null {
  const cited = citations.filter((c) => c.cited);
  const pool = (cited.length ? cited : citations).map((c) => c.confidence).filter((c): c is number => c !== null);
  return pool.length ? pool.reduce((a, b) => a + b, 0) / pool.length : null;
}

/**
 * Output tokens per second over the whole LLM call. completion_tokens includes the hidden
 * reasoning tokens, so it is divided by the full generation time, not only the visible part.
 */
export function tokensPerSecond(done: DoneEvent): number | null {
  const tokens = done.usage?.completion_tokens;
  const ms = done.timings.generation;
  if (!tokens || !ms) return null;
  return tokens / (ms / 1000);
}

/**
 * "... 9,99 € [1]." -> "... 9,99 € [1](#cite-1)." so react-markdown turns each citation into a
 * link that we render as a pill. Also handles "[1, 2]" and "[1][2]".
 */
export function linkifyCitations(markdown: string): string {
  return markdown.replace(/\[(\d+(?:\s*[,;]\s*\d+)*)\](?!\()/g, (_match, nums: string) =>
    nums
      .split(/\s*[,;]\s*/)
      .map((n) => `[${n}](#cite-${n})`)
      .join(" "),
  );
}

export function citationLabel(c: Citation): string {
  return [c.title, c.section, c.page ? `p. ${c.page}` : null].filter(Boolean).join(" · ");
}

export function fmtDate(iso: string | null | undefined, withTime = false): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return withTime ? d.toLocaleString("fr-FR") : d.toLocaleDateString("fr-FR");
}

/** Human label for the reasoning level chosen by the engine. */
export function reasoningLabel(r: Reasoning | null | undefined): { title: string; detail: string; deep: boolean } | null {
  if (!r) return null;
  const deep = r.level !== "none" && r.level !== "default" && r.level !== "";
  switch (r.reason) {
    case "fast":
      return { title: "Rapide", detail: "question factuelle, sans raisonnement caché", deep };
    case "question":
      return { title: "Approfondi", detail: "question de comparaison ou de synthèse", deep };
    case "escalated":
      return { title: "Approfondi", detail: "relancé après un refus en mode rapide", deep };
    default:
      return { title: deep ? "Approfondi" : "Rapide", detail: `niveau fixe (${r.level})`, deep };
  }
}
