"use client";

import { memo, useMemo } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { AlertTriangle, Brain, CircleCheck, CircleDashed, Database, OctagonX, RotateCcw, ShieldAlert, Square } from "lucide-react";
import type { ChatMessage, Citation } from "@/lib/types";
import { CitationPill } from "@/components/CitationPill";
import { TelixiaLogo } from "@/components/TelixiaLogo";
import { citationLabel, confidenceLevel, fmtPercent, LEVEL_STYLES, linkifyCitations, reasoningLabel } from "@/lib/format";

interface Props {
  message: ChatMessage;
  onOpenCitation: (citation: Citation) => void;
  onRetry: () => void;
  canRetry: boolean;
}

// Labels of the backend's compliance check (values come from the API, nothing is invented here).
const CHECK_LABELS: Record<string, { label: string; tone: string; Icon: typeof CircleCheck }> = {
  ok: { label: "Citations vérifiées", tone: "text-success", Icon: CircleCheck },
  refusal: { label: "Hors périmètre", tone: "text-muted", Icon: CircleDashed },
  no_citation: { label: "Aucune citation", tone: "text-warning", Icon: ShieldAlert },
  invalid_citation: { label: "Citation invalide", tone: "text-danger", Icon: OctagonX },
  truncated: { label: "Réponse tronquée", tone: "text-warning", Icon: ShieldAlert },
};

function TypingIndicator({ label, sources }: { label?: string; sources: number }) {
  return (
    <div className="flex items-center gap-3 text-sm text-muted">
      <span className="flex gap-1" aria-hidden>
        {[0, 1, 2].map((i) => (
          <span
            key={i}
            className="h-1.5 w-1.5 animate-dot-pulse rounded-full bg-accent"
            style={{ animationDelay: `${i * 160}ms` }}
          />
        ))}
      </span>
      <span>{label ?? "Connexion..."}</span>
      {sources > 0 && <span className="text-muted/70">· {sources} sources trouvées</span>}
    </div>
  );
}

function RetryButton({ onRetry, label }: { onRetry: () => void; label: string }) {
  return (
    <button
      type="button"
      onClick={onRetry}
      className="inline-flex items-center gap-1 font-medium text-accent hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
    >
      <RotateCcw className="h-3.5 w-3.5" aria-hidden /> {label}
    </button>
  );
}

/**
 * One message. Wrapped in React.memo: while an answer streams, only the message being written
 * gets a new object (see useChatStream), so the older messages are not re-rendered.
 */
function MessageBubbleImpl({ message, onOpenCitation, onRetry, canRetry }: Props) {
  const byN = useMemo(() => new Map(message.citations.map((c) => [c.n, c])), [message.citations]);

  const components = useMemo<Components>(
    () => ({
      a: ({ href, children }) => {
        const m = href?.match(/^#cite-(\d+)$/);
        if (m) {
          const n = Number(m[1]);
          return <CitationPill n={n} citation={byN.get(n)} onOpen={onOpenCitation} />;
        }
        return (
          <a href={href} target="_blank" rel="noopener noreferrer" className="md-link">
            {children}
          </a>
        );
      },
      table: ({ children }) => (
        <div className="overflow-x-auto">
          <table>{children}</table>
        </div>
      ),
    }),
    [byN, onOpenCitation],
  );

  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-accent px-4 py-2.5 text-[15px] leading-relaxed text-white">
          {message.content}
        </div>
      </div>
    );
  }

  const streaming = message.status === "streaming";
  const waiting = streaming && message.content.length === 0;
  const emptyAnswer = message.status === "done" && message.content.trim().length === 0;
  const check = message.done ? CHECK_LABELS[message.done.check.status] : undefined;
  const cited = message.citations.filter((c) => c.cited);
  const reasoning = reasoningLabel(message.done?.reasoning);

  return (
    <div className="flex gap-3">
      <TelixiaLogo size={26} className="mt-1 hidden sm:block" />
      <div className="min-w-0 flex-1 rounded-2xl rounded-tl-md border border-line bg-surface px-4 py-3.5 shadow-soft sm:px-5">
        {waiting && <TypingIndicator label={message.statusText} sources={message.citations.length} />}

        {message.content.length > 0 && (
          <div className={`markdown text-fg ${streaming ? "is-streaming" : ""}`}>
            <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
              {linkifyCitations(message.content)}
            </ReactMarkdown>
            {streaming && (
              <span className="cursor-blink ml-0.5 inline-block h-[1.05em] w-[2px] translate-y-[3px] rounded-full bg-accent" aria-hidden />
            )}
          </div>
        )}

        {emptyAnswer && (
          <p className="text-sm text-muted">
            Aucune réponse générée. {canRetry && <RetryButton onRetry={onRetry} label="Réessayer" />}
          </p>
        )}

        {message.status === "stopped" && (
          <div className="mt-2 flex items-center gap-3 text-xs text-muted">
            <span className="inline-flex items-center gap-1.5">
              <Square className="h-3 w-3 fill-current" aria-hidden /> Génération interrompue
            </span>
            {canRetry && <RetryButton onRetry={onRetry} label="Relancer" />}
          </div>
        )}

        {message.status === "error" && (
          <div className="mt-1 flex items-start gap-2.5 rounded-lg border border-danger/25 bg-danger/[0.06] p-3 text-sm text-danger">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
            <div className="flex-1">{message.error ?? "Erreur inconnue"}</div>
            {canRetry && <RetryButton onRetry={onRetry} label="Réessayer" />}
          </div>
        )}

        {message.status === "done" && (check || message.citations.length > 0) && (
          <div className="mt-3.5 flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-line pt-3 text-xs">
            {check && (
              <span className={`inline-flex items-center gap-1.5 font-medium ${check.tone}`}>
                <check.Icon className="h-3.5 w-3.5" aria-hidden /> {check.label}
              </span>
            )}
            {reasoning?.deep && (
              <span className="inline-flex items-center gap-1.5 text-violet-500" title={`Raisonnement ${reasoning.title.toLowerCase()} : ${reasoning.detail}`}>
                <Brain className="h-3.5 w-3.5" aria-hidden /> Analyse approfondie
              </span>
            )}
            {message.done?.cached && (
              <span className="inline-flex items-center gap-1.5 text-muted" title="Réponse identique déjà vérifiée, servie sans rappeler le modèle">
                <Database className="h-3.5 w-3.5" aria-hidden /> Depuis le cache
              </span>
            )}
            {message.citations.length > 0 && (
              <span className="inline-flex flex-wrap items-center gap-1.5">
                <span className="text-muted">
                  Sources{cited.length ? ` (${cited.length} citée${cited.length > 1 ? "s" : ""})` : ""}
                </span>
                {message.citations.map((c) => (
                  <CitationPill key={c.n} n={c.n} citation={c} onOpen={onOpenCitation} variant="list" />
                ))}
              </span>
            )}
          </div>
        )}

        {message.status === "done" && cited.length > 0 && (
          <ul className="mt-2 space-y-1">
            {cited.map((c) => (
              <li key={c.n}>
                <button
                  type="button"
                  onClick={() => onOpenCitation(c)}
                  className="group flex w-full items-center gap-2 rounded-md px-1.5 py-1 text-left text-xs text-muted transition-colors hover:bg-surface-2 hover:text-fg"
                >
                  <span className="font-semibold text-success tabular-nums">[{c.n}]</span>
                  <span className="min-w-0 flex-1 truncate">{citationLabel(c)}</span>
                  <span
                    className="inline-flex shrink-0 items-center gap-1 tabular-nums"
                    title="Confiance estimée de cette source"
                  >
                    <span className={`h-1.5 w-1.5 rounded-full ${LEVEL_STYLES[confidenceLevel(c.confidence)].dot}`} />
                    {fmtPercent(c.confidence)}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

export const MessageBubble = memo(MessageBubbleImpl);
