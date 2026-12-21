"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import type { Citation } from "@/lib/types";
import { useChatStream } from "@/hooks/useChatStream";
import { Header } from "@/components/Header";
import { ChatWindow } from "@/components/ChatWindow";
import { SourceDrawer } from "@/components/SourceDrawer";
import { AnalyticsPanel } from "@/components/AnalyticsPanel";

const SIDEBAR_KEY = "telixia-sidebar";
const DESKTOP = "(min-width: 1024px)";

export default function Home() {
  const { messages, isStreaming, send, stop, retry, reset } = useChatStream();
  const [openCitation, setOpenCitation] = useState<Citation | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);    // desktop: docked panel
  const [mobilePanel, setMobilePanel] = useState(false);   // small screens: slide-over panel

  useEffect(() => {
    try {
      if (localStorage.getItem(SIDEBAR_KEY) === "closed") setSidebarOpen(false);
    } catch {
      /* ignore */
    }
  }, []);

  const lastAssistant = useMemo(
    () => [...messages].reverse().find((m) => m.role === "assistant") ?? null,
    [messages],
  );

  const setDocked = useCallback((open: boolean) => {
    setSidebarOpen(open);
    try {
      localStorage.setItem(SIDEBAR_KEY, open ? "open" : "closed");
    } catch {
      /* ignore */
    }
  }, []);

  const toggleSidebar = useCallback(() => {
    if (window.matchMedia(DESKTOP).matches) setDocked(!sidebarOpen);
    else setMobilePanel((v) => !v);
  }, [sidebarOpen, setDocked]);

  const closeCitation = useCallback(() => setOpenCitation(null), []);
  const onSend = useCallback((prompt: string) => void send(prompt), [send]);

  return (
    <div className="flex h-[100dvh] flex-col bg-bg">
      <Header
        isStreaming={isStreaming}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={toggleSidebar}
        onNewConversation={() => {
          setOpenCitation(null);
          reset();
        }}
      />

      <main className="flex min-h-0 flex-1">
        <ChatWindow
          messages={messages}
          isStreaming={isStreaming}
          onSend={onSend}
          onStop={stop}
          onRetry={retry}
          onOpenCitation={setOpenCitation}
        />

        {sidebarOpen && (
          <aside className="hidden w-[340px] shrink-0 border-l border-line bg-surface/60 lg:block" aria-label="Performances">
            <AnalyticsPanel message={lastAssistant} onClose={() => setDocked(false)} />
          </aside>
        )}
      </main>

      {mobilePanel && (
        <div className="fixed inset-0 z-40 flex justify-end lg:hidden">
          <button
            type="button"
            aria-label="Fermer"
            tabIndex={-1}
            onClick={() => setMobilePanel(false)}
            className="absolute inset-0 animate-fade-in bg-slate-950/30 dark:bg-black/50"
          />
          <aside className="relative h-full w-full max-w-[360px] animate-slide-in border-l border-line bg-bg shadow-panel" aria-label="Performances">
            <AnalyticsPanel message={lastAssistant} onClose={() => setMobilePanel(false)} />
          </aside>
        </div>
      )}

      <SourceDrawer citation={openCitation} onClose={closeCitation} />
    </div>
  );
}
