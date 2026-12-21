"use client";

/**
 * useChatStream: all the network logic of the chat, in one custom hook.
 *
 *  - POST /api/v1/chat/stream with fetch-event-source (EventSource can only do GET, no JSON body);
 *  - token buffer: tokens go into a ref and are flushed to React state at most once per frame
 *    (requestAnimationFrame), instead of one setState (= one re-render) per token;
 *  - Stop: AbortController.abort() closes the connection, the backend sees the disconnect and
 *    stops the LLM at the next token;
 *  - no automatic retry: a retry would ask the free LLM again and spend quota;
 *  - TTFT and total latency measured in the browser (what the user really feels).
 *
 * Components only receive `messages` and call `send` / `stop` / `retry` / `reset`.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { EventStreamContentType, fetchEventSource } from "@microsoft/fetch-event-source";
import type { ApiError, ChatMessage, QueryFilters, QueryRequest, StreamEvent } from "@/lib/types";

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

/** Thrown from the callbacks to stop fetch-event-source (otherwise it retries). */
class FatalError extends Error {}

export interface SendOptions {
  topK?: number;
  filters?: QueryFilters | null;
}

/** Turns a non-SSE HTTP response (422, 500, 503...) into a readable message. */
async function readError(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as Partial<ApiError>;
    const first = body.details?.[0]?.msg;
    return `Erreur ${res.status} : ${first ?? body.message ?? res.statusText}`;
  } catch {
    return `Erreur ${res.status} : ${res.statusText || "réponse inattendue du serveur"}`;
  }
}

function newId(): string {
  return crypto.randomUUID();
}

export function useChatStream() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);

  const sessionIdRef = useRef<string | null>(null);      // one id per conversation
  const controllerRef = useRef<AbortController | null>(null);
  const activeIdRef = useRef<string | null>(null);        // assistant message being written
  const bufferRef = useRef("");                           // tokens not yet shown
  const rafRef = useRef<number | null>(null);
  const startRef = useRef(0);                             // performance.now() at send
  const ttftRef = useRef<number | null>(null);
  const lastRequestRef = useRef<{ prompt: string; opts: SendOptions } | null>(null);

  /** Updates only the assistant message being streamed (functional update: never stale). */
  const patchActive = useCallback((patch: (m: ChatMessage) => ChatMessage) => {
    const id = activeIdRef.current;
    if (!id) return;
    setMessages((prev) => prev.map((m) => (m.id === id ? patch(m) : m)));
  }, []);

  /** Moves the buffered tokens into state: one re-render for many tokens. */
  const flush = useCallback(() => {
    rafRef.current = null;
    const chunk = bufferRef.current;
    if (!chunk) return;
    bufferRef.current = "";
    patchActive((m) => ({ ...m, content: m.content + chunk }));
  }, [patchActive]);

  const scheduleFlush = useCallback(() => {
    if (rafRef.current === null) rafRef.current = requestAnimationFrame(flush);
  }, [flush]);

  const flushNow = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    flush();
  }, [flush]);

  const handleEvent = useCallback(
    (event: StreamEvent) => {
      switch (event.type) {
        case "status":
          patchActive((m) => ({ ...m, statusText: event.message, step: event.step }));
          break;
        case "sources":
          patchActive((m) => ({ ...m, citations: event.citations }));
          break;
        case "token":
          if (ttftRef.current === null) {
            const ttft = performance.now() - startRef.current;
            ttftRef.current = ttft;
            patchActive((m) => ({ ...m, clientTtftMs: ttft }));
          }
          bufferRef.current += event.content;
          scheduleFlush();
          break;
        case "done": {
          flushNow();
          const latency = performance.now() - startRef.current;
          patchActive((m) => ({
            ...m,
            content: event.answer,          // the final text is the reference
            citations: event.sources,       // now with `cited` filled in
            done: event,
            status: "done",
            statusText: undefined,
            clientLatencyMs: latency,
            clientTtftMs: m.clientTtftMs ?? ttftRef.current,
          }));
          break;
        }
        case "error":
          flushNow();
          patchActive((m) => ({ ...m, status: "error", statusText: undefined, error: event.message }));
          break;
        default: {
          const unhandled: never = event;   // compile error if a new event type is not handled
          console.warn("Unknown event", unhandled);
        }
      }
    },
    [patchActive, scheduleFlush, flushNow],
  );

  const send = useCallback(
    async (prompt: string, opts: SendOptions = {}) => {
      const text = prompt.trim();
      if (!text || controllerRef.current) return;          // one question at a time

      if (!sessionIdRef.current) sessionIdRef.current = newId();
      lastRequestRef.current = { prompt: text, opts };

      const userMsg: ChatMessage = { id: newId(), role: "user", content: text, status: "done", citations: [] };
      const botId = newId();
      const botMsg: ChatMessage = {
        id: botId, role: "assistant", content: "", status: "streaming",
        statusText: "Connexion au serveur...", citations: [],
      };
      activeIdRef.current = botId;
      bufferRef.current = "";
      ttftRef.current = null;
      setMessages((prev) => [...prev, userMsg, botMsg]);
      setIsStreaming(true);

      const controller = new AbortController();
      controllerRef.current = controller;
      startRef.current = performance.now();

      const body: QueryRequest = {
        session_id: sessionIdRef.current,
        prompt: text,
        top_k: opts.topK ?? 5,
        filters: opts.filters ?? null,
      };

      try {
        await fetchEventSource(`${API_URL}/api/v1/chat/stream`, {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: EventStreamContentType },
          body: JSON.stringify(body),
          signal: controller.signal,
          openWhenHidden: true,   // switching tabs must not close and re-send the question
          async onopen(res) {
            const type = res.headers.get("content-type") ?? "";
            if (res.ok && type.startsWith(EventStreamContentType)) return;
            throw new FatalError(await readError(res));      // 422, 503... : no retry
          },
          onmessage(msg) {
            if (!msg.data) return;                             // keep-alive pings carry no data
            handleEvent(JSON.parse(msg.data) as StreamEvent);
          },
          onerror(err) {
            throw err;                                         // rethrow = no automatic retry
          },
        });
      } catch (err) {
        if (!controller.signal.aborted) {
          flushNow();
          const message =
            err instanceof FatalError
              ? err.message
              : "Impossible de joindre l'API Telixia. Vérifiez qu'elle tourne sur " + API_URL + ".";
          patchActive((m) => ({ ...m, status: "error", statusText: undefined, error: message }));
        }
      } finally {
        flushNow();
        // Ended without "done" or "error": Stop button, or connection cut by the network.
        const stopped = controller.signal.aborted;
        patchActive((m) =>
          m.status === "streaming"
            ? {
                ...m,
                status: stopped ? "stopped" : "error",
                statusText: undefined,
                error: stopped ? undefined : "La connexion a été interrompue avant la fin de la réponse.",
              }
            : m,
        );
        controllerRef.current = null;
        setIsStreaming(false);
      }
    },
    [handleEvent, flushNow, patchActive],
  );

  /** Stop button: closes the connection; the backend stops the LLM at the next token. */
  const stop = useCallback(() => {
    controllerRef.current?.abort();
  }, []);

  /** Asks the last question again (after an error or a stop). */
  const retry = useCallback(() => {
    const last = lastRequestRef.current;
    if (last && !controllerRef.current) void send(last.prompt, last.opts);
  }, [send]);

  /** New conversation: new session id, empty history. */
  const reset = useCallback(() => {
    controllerRef.current?.abort();
    sessionIdRef.current = newId();
    lastRequestRef.current = null;
    setMessages([]);
  }, []);

  // Leaving the page while streaming: close the connection.
  useEffect(
    () => () => {
      controllerRef.current?.abort();
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    },
    [],
  );

  return { messages, isStreaming, send, stop, retry, reset };
}
