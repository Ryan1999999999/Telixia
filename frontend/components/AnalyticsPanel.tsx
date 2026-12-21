"use client";

import { Activity, AlertTriangle, Database, Gauge, Timer, Zap } from "lucide-react";
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { ChatMessage, Timings } from "@/lib/types";
import {
  CONF_AMBER,
  confidenceLevel,
  fmtPercent,
  fmtSeconds,
  LEVEL_STYLES,
  meanConfidence,
  tokensPerSecond,
} from "@/lib/format";

interface Props {
  message: ChatMessage | null;   // last assistant message
}

// Pipeline stages, in order. Values in seconds for the chart.
const STAGES = [
  { key: "encode", label: "Encodage", color: "#94a3b8" },
  { key: "search", label: "Recherche", color: "#38bdf8" },
  { key: "rerank", label: "Reranking", color: "#818cf8" },
  { key: "wait", label: "Attente LLM", color: "#fb923c" },
  { key: "stream", label: "Génération", color: "#f97316" },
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

function Kpi({ icon, label, value, sub, valueClass = "" }: {
  icon: React.ReactNode; label: string; value: string; sub?: string; valueClass?: string;
}) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3">
      <div className="flex items-center gap-1.5 text-xs text-slate-500">
        {icon}
        {label}
      </div>
      <div className={`mt-1 text-xl font-semibold tabular-nums ${valueClass}`}>{value}</div>
      {sub && <div className="mt-0.5 text-xs text-slate-400">{sub}</div>}
    </div>
  );
}

/** Metrics of the last answer: TTFT, latency, tokens/s, confidence, latency by stage. */
export function AnalyticsPanel({ message }: Props) {
  if (!message) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-300 p-4 text-sm text-slate-400">
        Les métriques de la dernière réponse s&apos;afficheront ici.
      </div>
    );
  }

  const done = message.done;
  const streaming = message.status === "streaming";
  const confidence = meanConfidence(done?.sources ?? message.citations);
  const level = confidenceLevel(confidence);
  const cached = done?.cached ?? false;
  // For a cached answer, usage and timings describe the original run: still shown, but labelled.
  const tps = done ? tokensPerSecond(done) : null;
  const stages = done && done.timings.total ? stageSeconds(done.timings) : null;
  const refusal = done?.check.status === "refusal";

  return (
    <div className="space-y-3">
      <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-700">
        <Activity className="h-4 w-4" aria-hidden /> Dernière réponse
      </h2>

      <div className="grid grid-cols-2 gap-2">
        <Kpi
          icon={<Timer className="h-3.5 w-3.5" aria-hidden />}
          label="TTFT (navigateur)"
          value={fmtSeconds(message.clientTtftMs)}
          sub={done?.ttft_ms != null ? `serveur : ${fmtSeconds(done.ttft_ms)}` : streaming ? "en attente..." : undefined}
        />
        <Kpi
          icon={<Timer className="h-3.5 w-3.5" aria-hidden />}
          label="Latence totale"
          value={streaming ? "..." : fmtSeconds(message.clientLatencyMs)}
          sub={done ? `serveur : ${fmtSeconds(done.total_latency_ms)}` : undefined}
        />
        <Kpi
          icon={<Zap className="h-3.5 w-3.5" aria-hidden />}
          label="Débit"
          value={tps ? `${tps.toFixed(1)} tok/s` : "—"}
          sub={
            done?.usage?.completion_tokens
              ? `${done.usage.completion_tokens} tokens, raisonnement inclus${cached ? " · exécution d'origine" : ""}`
              : undefined
          }
        />
        <Kpi
          icon={<Gauge className="h-3.5 w-3.5" aria-hidden />}
          label="Confiance"
          value={fmtPercent(confidence)}
          valueClass={LEVEL_STYLES[level].text}
          sub={`${LEVEL_STYLES[level].label} · moyenne des sources citées`}
        />
      </div>

      {done && confidence !== null && confidence < CONF_AMBER && (
        <div
          className={`flex gap-2 rounded-xl border p-3 text-sm ${
            refusal ? "border-slate-300 bg-slate-50 text-slate-700" : "border-red-200 bg-red-50 text-red-700"
          }`}
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
          <span>
            {refusal
              ? "Aucune source assez pertinente : Telixia a refusé de répondre, comme prévu."
              : "Peu de passages pertinents trouvés : vérifiez les sources avant d'utiliser cette réponse."}
          </span>
        </div>
      )}

      <div className="rounded-xl border border-slate-200 bg-white p-3">
        <div className="mb-2 text-xs font-medium text-slate-500">
          Latence par étape{cached ? " · exécution d'origine" : ""}
        </div>
        {cached && (
          <p className="mb-2 flex items-start gap-1.5 text-xs text-sky-700">
            <Database className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
            Réponse servie depuis le cache en {fmtSeconds(message.clientLatencyMs)}. Les durées ci-dessous sont
            celles du calcul d&apos;origine.
          </p>
        )}
        {!done && <p className="text-sm text-slate-400">{streaming ? "Disponible à la fin de la réponse." : "—"}</p>}
        {stages && (
          <>
            <ResponsiveContainer width="100%" height={36}>
              <BarChart data={[{ name: "total", ...stages }]} layout="vertical" margin={{ top: 0, right: 0, bottom: 0, left: 0 }}>
                <XAxis type="number" hide domain={[0, "dataMax"]} />
                <YAxis type="category" dataKey="name" hide />
                <Tooltip
                  cursor={false}
                  formatter={(value: unknown) => (typeof value === "number" ? `${value.toFixed(2)} s` : String(value))}
                />
                {STAGES.map((s) => (
                  <Bar key={s.key} dataKey={s.key} name={s.label} stackId="t" fill={s.color} isAnimationActive={false} />
                ))}
              </BarChart>
            </ResponsiveContainer>
            <ul className="mt-2 space-y-1 text-xs">
              {STAGES.map((s) => (
                <li key={s.key} className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: s.color }} />
                  <span className="flex-1 text-slate-600">{s.label}</span>
                  <span className="tabular-nums text-slate-800">{stages[s.key].toFixed(2)} s</span>
                </li>
              ))}
              <li className="flex items-center gap-2 border-t border-slate-100 pt-1 font-medium">
                <span className="h-2.5 w-2.5" />
                <span className="flex-1 text-slate-600">Total serveur</span>
                <span className="tabular-nums text-slate-800">{fmtSeconds(done?.timings.total)}</span>
              </li>
            </ul>
          </>
        )}
      </div>
    </div>
  );
}
