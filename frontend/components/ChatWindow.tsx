"use client";

import { useEffect, useRef, useState, type ChangeEvent, type FormEvent, type KeyboardEvent } from "react";
import { Send, Square } from "lucide-react";
import type { ChatMessage, Citation } from "@/lib/types";
import { MessageBubble } from "@/components/MessageBubble";

interface Props {
  messages: ChatMessage[];
  isStreaming: boolean;
  onSend: (prompt: string) => void;
  onStop: () => void;
  onRetry: () => void;
  onOpenCitation: (citation: Citation) => void;
}

const MIN_CHARS = 3;
const MAX_CHARS = 2000;     // same limits as QueryRequest on the backend

const EXAMPLES = [
  "Le forfait 500 Go 5G+ est-il disponible sans engagement ?",
  "Quel est le prix de la Mobicarte Start 150Go ?",
  "Quelle est la durée d'engagement de la Livebox Fibre ?",
];

/** Message list + input. Presentational: all network logic lives in useChatStream. */
export function ChatWindow({ messages, isStreaming, onSend, onStop, onRetry, onOpenCitation }: Props) {
  const [draft, setDraft] = useState("");
  const endRef = useRef<HTMLDivElement>(null);

  const last = messages[messages.length - 1];
  const lastLength = last?.content.length ?? 0;
  const lastStatus = last?.status;

  // Follow the answer as it grows.
  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [messages.length, lastLength, lastStatus]);

  const trimmed = draft.trim();
  const valid = trimmed.length >= MIN_CHARS && draft.length <= MAX_CHARS;

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    if (!valid || isStreaming) return;
    onSend(trimmed);
    setDraft("");
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) submit(e);   // Enter sends, Shift+Enter = new line
  };

  return (
    <div className="flex h-full min-h-0 flex-col rounded-2xl border border-slate-200 bg-slate-50">
      <div className="flex-1 space-y-4 overflow-y-auto p-4" aria-live="polite">
        {messages.length === 0 && (
          <div className="mx-auto mt-10 max-w-lg text-center text-slate-500">
            <p className="mb-4">Posez une question sur les contrats et tarifs Orange. Chaque affirmation est reliée à sa source.</p>
            <div className="flex flex-col gap-2">
              {EXAMPLES.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => onSend(q)}
                  className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-left text-sm text-slate-700 hover:border-orange-300 hover:bg-orange-50"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((m, i) => (
          <MessageBubble
            key={m.id}
            message={m}
            onOpenCitation={onOpenCitation}
            onRetry={onRetry}
            canRetry={i === messages.length - 1 && !isStreaming}
          />
        ))}
        <div ref={endRef} />
      </div>

      <form onSubmit={submit} className="border-t border-slate-200 bg-white p-3">
        <div className="flex items-end gap-2">
          <textarea
            value={draft}
            onChange={(e: ChangeEvent<HTMLTextAreaElement>) => setDraft(e.target.value)}
            onKeyDown={onKeyDown}
            rows={2}
            maxLength={MAX_CHARS}
            placeholder="Votre question (FR ou EN)... Entrée pour envoyer, Maj+Entrée pour aller à la ligne"
            className="min-h-[44px] flex-1 resize-none rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-orange-400 focus:outline-none focus:ring-2 focus:ring-orange-200"
            aria-label="Question"
          />
          {isStreaming ? (
            <button
              type="button"
              onClick={onStop}
              className="inline-flex h-11 items-center gap-2 rounded-xl bg-slate-800 px-4 text-sm font-medium text-white hover:bg-slate-700"
            >
              <Square className="h-4 w-4" aria-hidden /> Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!valid}
              className="inline-flex h-11 items-center gap-2 rounded-xl bg-orange-500 px-4 text-sm font-medium text-white hover:bg-orange-600 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Send className="h-4 w-4" aria-hidden /> Envoyer
            </button>
          )}
        </div>
        <div className="mt-1 text-right text-xs text-slate-400">
          {draft.length}/{MAX_CHARS}
        </div>
      </form>
    </div>
  );
}
