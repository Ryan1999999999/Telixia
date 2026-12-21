"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowDown } from "lucide-react";
import type { ChatMessage, Citation } from "@/lib/types";
import { MessageBubble } from "@/components/MessageBubble";
import { ChatInput } from "@/components/ChatInput";
import { WelcomeScreen } from "@/components/WelcomeScreen";

interface Props {
  messages: ChatMessage[];
  isStreaming: boolean;
  onSend: (prompt: string) => void;
  onStop: () => void;
  onRetry: () => void;
  onOpenCitation: (citation: Citation) => void;
}

const STICK_THRESHOLD = 96; // px from the bottom that still counts as "at the bottom"

/**
 * Conversation column. Presentational: all network logic lives in useChatStream.
 * Auto-scroll follows the stream only while the user is at the bottom, so scrolling up to
 * re-read an older answer is never interrupted.
 */
export function ChatWindow({ messages, isStreaming, onSend, onStop, onRetry, onOpenCitation }: Props) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);
  const prevCountRef = useRef(messages.length);
  const [showJump, setShowJump] = useState(false);

  const last = messages[messages.length - 1];
  const lastLength = last?.content.length ?? 0;
  const lastStatus = last?.status;

  const onScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < STICK_THRESHOLD;
    stickRef.current = atBottom;
    setShowJump(!atBottom);
  }, []);

  const scrollToBottom = useCallback((smooth: boolean) => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior: smooth ? "smooth" : "auto" });
  }, []);

  useEffect(() => {
    // A new question always brings the view back down.
    if (messages.length > prevCountRef.current) stickRef.current = true;
    prevCountRef.current = messages.length;
    if (stickRef.current) scrollToBottom(false);
  }, [messages.length, lastLength, lastStatus, scrollToBottom]);

  return (
    <div className="relative flex h-full min-h-0 flex-1 flex-col">
      <div ref={scrollRef} onScroll={onScroll} className="flex-1 overflow-y-auto" aria-live="polite">
        {messages.length === 0 ? (
          <WelcomeScreen onAsk={onSend} disabled={isStreaming} />
        ) : (
          <div className="mx-auto w-full max-w-3xl space-y-6 px-4 py-6 sm:px-6">
            {messages.map((m, i) => (
              <MessageBubble
                key={m.id}
                message={m}
                onOpenCitation={onOpenCitation}
                onRetry={onRetry}
                canRetry={i === messages.length - 1 && !isStreaming}
              />
            ))}
          </div>
        )}
      </div>

      {showJump && messages.length > 0 && (
        <button
          type="button"
          onClick={() => {
            stickRef.current = true;
            scrollToBottom(true);
          }}
          aria-label="Aller en bas"
          className="absolute bottom-36 left-1/2 inline-flex h-8 w-8 -translate-x-1/2 animate-fade-in items-center justify-center rounded-full border border-line bg-surface text-muted shadow-panel hover:text-fg"
        >
          <ArrowDown className="h-4 w-4" aria-hidden />
        </button>
      )}

      <div className="shrink-0 bg-gradient-to-t from-bg via-bg to-bg/0">
        <ChatInput isStreaming={isStreaming} onSend={onSend} onStop={onStop} />
      </div>
    </div>
  );
}
