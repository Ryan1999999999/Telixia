"use client";

import { Activity, AlertTriangle, Brain, Database, Gauge, Hourglass, Info, PanelRightClose, Timer, Zap } from "lucide-react";
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { ChatMessage, Timings } from "@/lib/types";
import {
  CONF_AMBER,
  confidenceLevel,
  fmtPercent,
  fmtSeconds,
  LEVEL_STYLES,
  meanConfidence,
  reasoningLabel,
  tokensPerSecond,
} from "@/lib/format";

interface Props {
  message: ChatMessage | null;   // last assistant message
  onClose?: () => void;
}

// Pipeline stages, in order. Colours are CSS variables, so the chart follows the theme.
const STAGES = [
  { key: "encode", label: "Encodage", color: "rgb(var(--chart-encode))" },
  { key: "search", label: "Recherche", color: "rgb(var(--chart-search))" },
  { key: "rerank", label: "Reranking", color: "rgb(var(--chart-rerank))" },
  { key: "wait", label: "Attente LLM", color: "rgb(var(--chart-wait))" },
  { key: "stream", label: "Génération", color: "rgb(var(--chart-generate))" },
] as const;

type StageKey = (typeof STAGES)[number]["key"];

function stageSeconds(t: Timings): Record<StageKey, number> {
  const ms = (v: number | null | undefined) => v ?? 0;
  const search = ms(t.dense) + ms(t.bm25) + ms(t.sparse) + ms(t.rrf);
  const generation = ms(t.generation);
  const ttft = ms(t.ttft);
  return {
    encode: ms(t.encode) / 1000,
    search: search / 1000,
    rerank: ms(t.rerank) / 1000,
    wait: ttft / 1000,
    stream: Math.max(generation - ttft, 0) / 1000,
  };
}

function Metric({ icon, label, value, sub, valueClass = "", accent }: {
  icon: React.ReactNode; label: string; value: string; sub?: string; valueClass?: string; accent: string;
}) {
  return (
    <div className="rounded-xl border border-line bg-surface p-3.5">
      <div className="flex items-center gap-2 text-xs text-muted">
        <span className={`inline-flex h-5 w-5 items-center justify-center rounded-md ${accent}`}>{icon}</span>
        {label}
      </div>
      <div className={`mt-2 text-[22px] font-semibold leading-none tracking-tight tabular-nums ${valueClass || "text-fg"}`}>
        {value}
      </div>
      {sub && <div className="mt-1.5 text-[11px] leading-snug text-muted">{sub}</div>}
    </div>
  );
}

/** Performance of the last answer: TTFT, latency, throughput, estimated confidence, stage breakdown. */
export function AnalyticsPanel({ message, onClose }: Props) {
  const done = message?.done;
  const streaming = message?.status === "streaming";
  const cached = done?.cached ?? false;
  const confidence = message ? meanConfidence(done?.sources ?? message.citations) : null;
  const level = confidenceLevel(confidence);
  // For a cached answer, usage and timings describe the original run: still shown, but labelled.
  const tps = done ? tokensPerSecond(done) : null;
  const stages = done && done.timings.total ? stageSeconds(done.timings) : null;
  const refusal = done?.check.status === "refusal";
  const reasoning = reasoningLabel(done?.reasoning);
  // Synthesis answer: built from several partial passages. The reranker scores each passage
  // against the WHOLE question, so the per-passage confidence is low by construction.
  const synthesis =
    (done?.reasoning?.reason === "question" || done?.reasoning?.reason === "escalated") &&
    done?.check.status === "ok";

  return (
    <div className="flex h-full flex-col">
      <div className="flex h-12 shrink-0 items-center justify-between border-b border-line px-4">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-fg">
          <Activity className="h-4 w-4 text-accent" aria-hidden /> Performances
        </h2>
        {onClose && (
          <button
            type="button"
            onClick={onClose}
            aria-label="Masquer les performances"
            className="rounded-md p-1 text-muted transition-colors hover:bg-surface-2 hover:text-fg focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
          >
            <PanelRightClose className="h-4 w-4" aria-hidden />
          </button>
        )}
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        {!message ? (
          <div className="rounded-xl border border-dashed border-line p-4 text-sm leading-relaxed text-muted">
            Les métriques de la dernière réponse (temps de réponse, débit, confiance, latence par étape)
            s&apos;afficheront ici.
          </div>
        ) : (
          <>
            <p className="text-xs font-medium uppercase tracking-wide text-muted">Dernière réponse</p>

            <div className="grid grid-cols-2 gap-2.5">
              <Metric
                icon={<Timer className="h-3 w-3" aria-hidden />}
                accent="bg-accent/10 text-accent"
                label="TTFT"
                value={fmtSeconds(message.clientTtftMs)}
                sub={done?.ttft_ms != null ? `serveur ${fmtSeconds(done.ttft_ms)}` : streaming ? "en attente..." : "navigateur"}
              />
              <Metric
                icon={<Hourglass className="h-3 w-3" aria-hidden />}
                accent="bg-accent/10 text-accent"
                label="Latence totale"
                value={streaming ? "..." : fmtSeconds(message.clientLatencyMs)}
                sub={done ? `serveur ${fmtSeconds(done.total_latency_ms)}` : undefined}
              />
              <Metric
                icon={<Zap className="h-3 w-3" aria-hidden />}
                accent="bg-sky-500/10 text-sky-500"
                label="Débit"
                value={tps ? `${tps.toFixed(1)}` : "—"}
                sub={
                  done?.usage?.completion_tokens
                    ? `tok/s · ${done.usage.completion_tokens} tokens, raisonnement inclus${cached ? " · exécution d'origine" : ""}`
                    : "tok/s"
                }
              />
              <Metric
                icon={<Gauge className="h-3 w-3" aria-hidden />}
                accent={`${LEVEL_STYLES[level].pill} border-0`}
                label="Confiance estimée"
                value={fmtPercent(confidence)}
                valueClass={synthesis ? "text-muted" : LEVEL_STYLES[level].text}
                sub={
                  synthesis
                    ? "peu représentatif pour une question de synthèse"
                    : `${LEVEL_STYLES[level].label} · moyenne des sources citées`
                }
              />
            </div>

            {reasoning && (
              <div className="flex items-start gap-2.5 rounded-xl border border-line bg-surface p-3">
                <span
                  className={`mt-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md ${
                    reasoning.deep ? "bg-violet-500/10 text-violet-500" : "bg-surface-2 text-muted"
                  }`}
                >
                  <Brain className="h-3 w-3" aria-hidden />
                </span>
                <div className="min-w-0 text-xs">
                  <div className="text-muted">
                    Raisonnement : <span className="font-semibold text-fg">{reasoning.title}</span>
                    <span className="text-muted"> ({done?.reasoning?.level})</span>
                  </div>
                  <div className="mt-0.5 text-[11px] leading-snug text-muted">{reasoning.detail}</div>
                </div>
              </div>
            )}

            {done && synthesis && confidence !== null && confidence < CONF_AMBER && (
              <div className="flex gap-2.5 rounded-xl border border-line bg-surface-2 p-3 text-xs leading-relaxed text-muted">
                <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
                <span>
                  Réponse construite à partir de plusieurs sources partielles : la confiance par passage est
                  naturellement basse. Vérifiez les sources citées.
                </span>
              </div>
            )}

            {done && !synthesis && confidence !== null && confidence < CONF_AMBER && (
              <div
                className={`flex gap-2.5 rounded-xl border p-3 text-xs leading-relaxed ${
                  refusal ? "border-line bg-surface-2 text-muted" : "border-danger/25 bg-danger/[0.06] text-danger"
                }`}
              >
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
                <span>
                  {refusal
                    ? "Aucune source assez pertinente : Telixia a refusé de répondre, comme prévu."
                    : "Peu de passages pertinents trouvés : vérifiez les sources avant d'utiliser cette réponse."}
                </span>
              </div>
            )}

            <section className="rounded-xl border border-line bg-surface p-3.5">
              <div className="flex items-baseline justify-between">
                <h3 className="text-xs font-medium text-fg">Latence par étape</h3>
                {cached && <span className="text-[11px] text-muted">exécution d&apos;origine</span>}
              </div>

              {cached && (
                <p className="mt-2 flex items-start gap-1.5 text-[11px] leading-relaxed text-muted">
                  <Database className="mt-0.5 h-3 w-3 shrink-0" aria-hidden />
                  Servie depuis le cache en {fmtSeconds(message.clientLatencyMs)} ; durées du calcul d&apos;origine.
                </p>
              )}
              {!done && <p className="mt-2 text-xs text-muted">{streaming ? "Disponible à la fin de la réponse." : "—"}</p>}

              {stages && (
                <>
                  <div className="mt-3">
                    <ResponsiveContainer width="100%" height={14}>
                      <BarChart data={[{ name: "total", ...stages }]} layout="vertical" margin={{ top: 0, right: 0, bottom: 0, left: 0 }}>
                        <XAxis type="number" hide domain={[0, "dataMax"]} />
                        <YAxis type="category" dataKey="name" hide />
                        <Tooltip
                          cursor={false}
                          wrapperStyle={{ outline: "none" }}
                          contentStyle={{
                            background: "rgb(var(--surface))",
                            border: "1px solid rgb(var(--line))",
                            borderRadius: 8,
                            fontSize: 12,
                            color: "rgb(var(--fg))",
                          }}
                          labelStyle={{ display: "none" }}
                          itemStyle={{ color: "rgb(var(--fg))", padding: 0 }}
                          formatter={(value: unknown) => (typeof value === "number" ? `${value.toFixed(2)} s` : String(value))}
                        />
                        {STAGES.map((s, i) => (
                          <Bar
                            key={s.key}
                            dataKey={s.key}
                            name={s.label}
                            stackId="t"
                            fill={s.color}
                            isAnimationActive={false}
                            radius={i === 0 ? [4, 0, 0, 4] : i === STAGES.length - 1 ? [0, 4, 4, 0] : 0}
                          />
                        ))}
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <ul className="mt-3 space-y-1.5 text-xs">
                    {STAGES.map((s) => (
                      <li key={s.key} className="flex items-center gap-2">
                        <span className="h-2 w-2 rounded-sm" style={{ backgroundColor: s.color }} />
                        <span className="flex-1 text-muted">{s.label}</span>
                        <span className="tabular-nums text-fg">{stages[s.key].toFixed(2)} s</span>
                      </li>
                    ))}
                    <li className="flex items-center gap-2 border-t border-line pt-1.5 font-medium">
                      <span className="h-2 w-2" />
                      <span className="flex-1 text-fg">Total serveur</span>
                      <span className="tabular-nums text-fg">{fmtSeconds(done?.timings.total)}</span>
                    </li>
                  </ul>
                </>
              )}
            </section>
          </>
        )}
      </div>
    </div>
  );
}
