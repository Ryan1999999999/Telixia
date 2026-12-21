"use client";

import { useEffect, useRef, useState, type ChangeEvent, type FormEvent, type KeyboardEvent } from "react";
import { ArrowUp, Square } from "lucide-react";

interface Props {
  isStreaming: boolean;
  onSend: (prompt: string) => void;
  onStop: () => void;
}

const MIN_CHARS = 3;
const MAX_CHARS = 2000;      // same limits as QueryRequest on the backend
const MAX_HEIGHT = 200;      // px, then the textarea scrolls

/** Input bar: auto-growing textarea, Enter to send, Shift+Enter for a new line, Stop while generating. */
export function ChatInput({ isStreaming, onSend, onStop }: Props) {
  const [draft, setDraft] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);

  // Grow with the content, up to MAX_HEIGHT.
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, MAX_HEIGHT)}px`;
  }, [draft]);

  // Focus back on the input when an answer ends.
  useEffect(() => {
    if (!isStreaming) ref.current?.focus();
  }, [isStreaming]);

  const trimmed = draft.trim();
  const valid = trimmed.length >= MIN_CHARS && draft.length <= MAX_CHARS;
  const nearLimit = draft.length > MAX_CHARS * 0.9;

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    if (!valid || isStreaming) return;
    onSend(trimmed);
    setDraft("");
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) submit(e);
  };

  return (
    <form onSubmit={submit} className="mx-auto w-full max-w-3xl px-4 pb-4 pt-2 sm:px-6">
      <div className="rounded-2xl border border-line bg-surface shadow-soft transition-colors focus-within:border-accent/50 focus-within:ring-4 focus-within:ring-accent/10">
        <textarea
          ref={ref}
          value={draft}
          onChange={(e: ChangeEvent<HTMLTextAreaElement>) => setDraft(e.target.value)}
          onKeyDown={onKeyDown}
          rows={1}
          maxLength={MAX_CHARS}
          placeholder="Posez une question sur les offres et contrats Orange..."
          aria-label="Votre question"
          className="block max-h-[200px] w-full resize-none bg-transparent px-4 pb-1 pt-3.5 text-[15px] leading-relaxed text-fg placeholder:text-muted/80 focus:outline-none"
        />
        <div className="flex items-center justify-between gap-3 px-3 pb-2.5 pt-1">
          <span className="truncate pl-1 text-xs text-muted">
            <kbd className="font-sans">Entrée</kbd> pour envoyer · <kbd className="font-sans">Maj+Entrée</kbd> nouvelle ligne
          </span>
          <div className="flex items-center gap-3">
            <span className={`text-xs tabular-nums ${nearLimit ? "text-warning" : "text-muted"}`}>
              {draft.length}/{MAX_CHARS}
            </span>
            {isStreaming ? (
              <button
                type="button"
                onClick={onStop}
                aria-label="Arrêter la génération"
                title="Arrêter la génération"
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface-2 px-3 text-sm font-medium text-fg transition-colors hover:bg-line/60 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
              >
                <Square className="h-3.5 w-3.5 fill-current" aria-hidden /> Stop
              </button>
            ) : (
              <button
                type="submit"
                disabled={!valid}
                aria-label="Envoyer"
                title="Envoyer"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-accent text-white transition-colors hover:bg-accent-hover focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50 disabled:cursor-not-allowed disabled:bg-muted/30 disabled:text-surface"
              >
                <ArrowUp className="h-4 w-4" aria-hidden />
              </button>
            )}
          </div>
        </div>
      </div>
      <p className="mt-2 text-center text-xs text-muted">Réponses basées sur les documents contractuels Orange.</p>
    </form>
  );
}
