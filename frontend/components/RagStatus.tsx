"use client";

import { useEffect, useState } from "react";
import { API_URL } from "@/hooks/useChatStream";

type State = "checking" | "healthy" | "degraded" | "down";

const STYLES: Record<State, { dot: string; label: string }> = {
  checking: { dot: "bg-muted", label: "Vérification..." },
  healthy: { dot: "bg-success", label: "RAG opérationnel" },
  degraded: { dot: "bg-warning", label: "RAG dégradé" },
  down: { dot: "bg-danger", label: "API injoignable" },
};

interface Health {
  status?: string;
  services?: Record<string, boolean>;
}

/** Small status pill fed by the existing GET /health endpoint (polled every 30 s). */
export function RagStatus() {
  const [state, setState] = useState<State>("checking");
  const [detail, setDetail] = useState<string>("");

  useEffect(() => {
    let controller: AbortController | null = null;

    const check = async () => {
      controller?.abort();
      controller = new AbortController();
      try {
        const res = await fetch(`${API_URL}/health`, { signal: controller.signal, cache: "no-store" });
        const body = (await res.json()) as Health;
        setState(body.status === "healthy" ? "healthy" : "degraded");
        const services = body.services ?? {};
        setDetail(
          Object.entries(services)
            .map(([name, ok]) => `${name} : ${ok ? "ok" : "indisponible"}`)
            .join(" · "),
        );
      } catch {
        if (!controller.signal.aborted) {
          setState("down");
          setDetail(`Impossible de joindre ${API_URL}`);
        }
      }
    };

    void check();
    const timer = window.setInterval(check, 30_000);
    return () => {
      window.clearInterval(timer);
      controller?.abort();
    };
  }, []);

  const s = STYLES[state];
  return (
    <span
      title={detail || s.label}
      className="inline-flex items-center gap-1.5 rounded-full border border-line bg-surface px-2.5 py-1 text-xs text-muted"
    >
      <span className="relative flex h-2 w-2">
        {state === "healthy" && <span className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-40 ${s.dot}`} />}
        <span className={`relative inline-flex h-2 w-2 rounded-full ${s.dot}`} />
      </span>
      {s.label}
    </span>
  );
}
