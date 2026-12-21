"use client";

import { Library, PanelRightClose, PanelRightOpen, SquarePen } from "lucide-react";
import { TelixiaLogo } from "@/components/TelixiaLogo";
import { RagStatus } from "@/components/RagStatus";
import { ThemeToggle } from "@/components/ThemeToggle";

interface Props {
  isStreaming: boolean;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  onNewConversation: () => void;
}

export function Header({ isStreaming, sidebarOpen, onToggleSidebar, onNewConversation }: Props) {
  return (
    <header className="flex h-14 shrink-0 items-center gap-3 border-b border-line bg-surface/80 px-4 backdrop-blur sm:px-5">
      <div className="flex min-w-0 items-center gap-3">
        <TelixiaLogo withWordmark />
        <span className="hidden h-5 w-px bg-line sm:block" aria-hidden />
        <span className="hidden truncate text-sm text-muted sm:block">Telecom Intelligence Copilot</span>
      </div>

      <div className="ml-auto flex items-center gap-2">
        <span className="hidden items-center gap-1.5 text-xs text-muted xl:inline-flex">
          <Library className="h-3.5 w-3.5" aria-hidden />
          147 documents contractuels indexés
        </span>
        <span className="hidden md:inline-flex">
          <RagStatus />
        </span>
        <ThemeToggle />
        <button
          type="button"
          onClick={onToggleSidebar}
          aria-label={sidebarOpen ? "Masquer les performances" : "Afficher les performances"}
          title={sidebarOpen ? "Masquer les performances" : "Afficher les performances"}
          className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-line bg-surface text-muted transition-colors hover:text-fg focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
        >
          {sidebarOpen ? <PanelRightClose className="h-4 w-4" aria-hidden /> : <PanelRightOpen className="h-4 w-4" aria-hidden />}
        </button>
        <button
          type="button"
          onClick={onNewConversation}
          disabled={isStreaming}
          className="inline-flex h-8 items-center gap-2 rounded-lg bg-accent px-3 text-sm font-medium text-white transition-colors hover:bg-accent-hover focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <SquarePen className="h-4 w-4" aria-hidden />
          <span className="hidden sm:inline">Nouvelle conversation</span>
        </button>
      </div>
    </header>
  );
}
