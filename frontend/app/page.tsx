"use client";

import { useMemo, useState } from "react";
import { MessageSquarePlus } from "lucide-react";
import type { Citation } from "@/lib/types";
import { useChatStream } from "@/hooks/useChatStream";
import { ChatWindow } from "@/components/ChatWindow";
import { SourceDrawer } from "@/components/SourceDrawer";
import { AnalyticsPanel } from "@/components/AnalyticsPanel";

export default function Home() {
  const { messages, isStreaming, send, stop, retry, reset } = useChatStream();
  const [openCitation, setOpenCitation] = useState<Citation | null>(null);

  const lastAssistant = useMemo(
    () => [...messages].reverse().find((m) => m.role === "assistant") ?? null,
    [messages],
  );

  return (
    <div className="flex h-screen flex-col bg-slate-100">
      <header className="flex items-center justify-between border-b border-slate-200 bg-white px-6 py-3">
        <div>
          <h1 className="text-lg font-bold text-slate-900">
            Telixia <span className="text-orange-500">·</span>{" "}
            <span className="font-normal text-slate-500">copilote contrats Orange</span>
          </h1>
          <p className="text-xs text-slate-400">Réponses sourcées sur 147 documents contractuels · RAG gouverné</p>
        </div>
        <button
          type="button"
          onClick={() => {
            setOpenCitation(null);
            reset();
          }}
          disabled={isStreaming}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-300 px-3 py-1.5 text-sm text-slate-700 hover:bg-slate-50 disabled:opacity-40"
        >
          <MessageSquarePlus className="h-4 w-4" aria-hidden /> Nouvelle conversation
        </button>
      </header>

      <main className="flex min-h-0 flex-1 gap-4 p-4">
        <section className="min-w-0 flex-1">
          <ChatWindow
            messages={messages}
            isStreaming={isStreaming}
            onSend={(prompt) => void send(prompt)}
            onStop={stop}
            onRetry={retry}
            onOpenCitation={setOpenCitation}
          />
        </section>
        <aside className="hidden w-80 shrink-0 overflow-y-auto lg:block">
          <AnalyticsPanel message={lastAssistant} />
        </aside>
      </main>

      <SourceDrawer citation={openCitation} onClose={() => setOpenCitation(null)} />
    </div>
  );
}
