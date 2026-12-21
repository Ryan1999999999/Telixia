"use client";

import { memo, useMemo } from "react";
import ReactMarkdown from "react-markdown";
import { AlertTriangle, Database, Loader2, RotateCcw, Square } from "lucide-react";
import type { ChatMessage, Citation } from "@/lib/types";
import { CitationPill } from "@/components/CitationPill";
import { linkifyCitations } from "@/lib/format";

interface Props {
  message: ChatMessage;
  onOpenCitation: (citation: Citation) => void;
  onRetry: () => void;
  canRetry: boolean;
}

const CHECK_LABELS: Record<string, { label: string; style: string }> = {
  ok: { label: "Citations vérifiées", style: "bg-emerald-50 text-emerald-700 border-emerald-200" },
  refusal: { label: "Refus (hors périmètre)", style: "bg-slate-100 text-slate-700 border-slate-300" },
  no_citation: { label: "Aucune citation", style: "bg-amber-50 text-amber-700 border-amber-200" },
  invalid_citation: { label: "Citation invalide", style: "bg-red-50 text-red-700 border-red-200" },
  truncated: { label: "Réponse tronquée", style: "bg-amber-50 text-amber-700 border-amber-200" },
};

/**
 * One message. Wrapped in React.memo: while a new answer streams, only the message being
 * written gets a new object, so the older messages are not re-rendered.
 */
function MessageBubbleImpl({ message, onOpenCitation, onRetry, canRetry }: Props) {
  const byN = useMemo(() => new Map(message.citations.map((c) => [c.n, c])), [message.citations]);

  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[80%] whitespace-pre-wrap rounded-2xl rounded-br-sm bg-orange-500 px-4 py-2 text-white shadow-sm">
          {message.content}
        </div>
      </div>
    );
  }

  const streaming = message.status === "streaming";
  const waiting = streaming && message.content.length === 0;
  const check = message.done ? CHECK_LABELS[message.done.check.status] : undefined;

  return (
    <div className="flex justify-start">
      <div className="max-w-[85%] rounded-2xl rounded-bl-sm border border-slate-200 bg-white px-4 py-3 shadow-sm">
        {waiting && (
          <div className="flex items-center gap-2 text-sm text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
            <span>{message.statusText ?? "En attente..."}</span>
            {message.citations.length > 0 && (
              <span className="text-slate-400">· {message.citations.length} sources trouvées</span>
            )}
          </div>
        )}

        {message.content.length > 0 && (
          <div className="markdown text-slate-800">
            <ReactMarkdown
              components={{
                a: ({ href, children }) => {
                  const m = href?.match(/^#cite-(\d+)$/);
                  if (m) {
                    const n = Number(m[1]);
                    return <CitationPill n={n} citation={byN.get(n)} onOpen={onOpenCitation} />;
                  }
                  return (
                    <a href={href} target="_blank" rel="noopener noreferrer" className="text-orange-700 underline">
                      {children}
                    </a>
                  );
                },
              }}
            >
              {linkifyCitations(message.content)}
            </ReactMarkdown>
            {streaming && <span className="cursor-blink ml-0.5 inline-block h-4 w-2 translate-y-0.5 bg-orange-500" aria-hidden />}
          </div>
        )}

        {message.status === "stopped" && (
          <div className="mt-2 flex items-center gap-2 text-xs text-slate-500">
            <Square className="h-3 w-3" aria-hidden /> Génération interrompue
            {canRetry && (
              <button type="button" onClick={onRetry} className="ml-2 inline-flex items-center gap-1 text-orange-700 hover:underline">
                <RotateCcw className="h-3 w-3" aria-hidden /> Relancer
              </button>
            )}
          </div>
        )}

        {message.status === "error" && (
          <div className="mt-2 flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-2 text-sm text-red-700">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
            <div className="flex-1">{message.error ?? "Erreur inconnue"}</div>
            {canRetry && (
              <button type="button" onClick={onRetry} className="inline-flex shrink-0 items-center gap-1 font-medium hover:underline">
                <RotateCcw className="h-3 w-3" aria-hidden /> Réessayer
              </button>
            )}
          </div>
        )}

        {message.status === "done" && (message.citations.length > 0 || check) && (
          <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-2 text-xs">
            {check && <span className={`rounded border px-1.5 py-0.5 ${check.style}`}>{check.label}</span>}
            {message.done?.cached && (
              <span className="inline-flex items-center gap-1 rounded border border-sky-200 bg-sky-50 px-1.5 py-0.5 text-sky-700">
                <Database className="h-3 w-3" aria-hidden /> Depuis le cache
              </span>
            )}
            {message.citations.length > 0 && <span className="text-slate-400">Sources :</span>}
            {message.citations.map((c) => (
              <span key={c.n} className={c.cited ? "" : "opacity-50"}>
                <CitationPill n={c.n} citation={c} onOpen={onOpenCitation} />
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export const MessageBubble = memo(MessageBubbleImpl);
