/**
 * Telixia API contract, mirrored from backend/app/schemas/chat.py (Pydantic DTOs).
 *
 * The SSE stream sends one JSON object per event. Every object has a `type` field, so
 * StreamEvent is a *discriminated union*: inside `switch (event.type)` TypeScript knows
 * exactly which fields exist in each branch.
 */

// ------------------------------------------------------------------ request
export type DocType = "RC" | "CGV" | "CGU" | "CGA" | "CG" | "CS" | "TARIFS" | "ANNEXE" | "AUTRE";

export interface QueryFilters {
  doc_type?: DocType | null;
  language?: "fr" | "en" | null;
}

export interface QueryRequest {
  session_id: string;          // letters, digits, - and _ (validated by the API)
  prompt: string;              // 3..2000 characters
  top_k?: number;              // 1..10, default 5
  filters?: QueryFilters | null;
}

// ------------------------------------------------------------------ pieces
export interface Citation {
  n: number;                   // number used in the answer: [n]
  cited: boolean;              // true if the answer cites [n]
  doc_id: string | null;
  parent_id: string | null;    // section the text comes from
  title: string | null;
  section: string | null;
  page: number | null;
  source_url: string | null;
  rerank_score: number | null; // raw cross-encoder logit (higher = better, ~0..11)
  confidence: number | null;   // 0..1, calibrated sigmoid of rerank_score
  chunk_ids: string[];
  snippet: string | null;      // first 300 characters
  text: string | null;         // full section text given to the LLM
}

export type CheckStatus = "ok" | "refusal" | "no_citation" | "invalid_citation" | "truncated";

export interface Check {
  status: CheckStatus;
  cited: number[];
  invalid: number[];
}

export interface Timings {
  encode?: number | null;
  dense?: number | null;
  bm25?: number | null;
  sparse?: number | null;
  rrf?: number | null;
  rerank?: number | null;
  ttft?: number | null;        // LLM call -> first token
  generation?: number | null;  // whole LLM call (includes ttft)
  total?: number | null;
}

export interface Reasoning {
  level: string;                                        // "none", "low"...
  reason: "fast" | "question" | "escalated" | "fixed";  // why the engine chose this level
}

export interface Usage {
  prompt_tokens: number | null;
  completion_tokens: number | null; // includes the model's hidden reasoning tokens
}

// ------------------------------------------------------------------ SSE events
export interface StatusEvent {
  type: "status";
  step: "retrieval" | "generation" | null;
  message: string;
}

export interface SourcesEvent {
  type: "sources";
  citations: Citation[];
}

export interface TokenEvent {
  type: "token";
  content: string;
}

export interface DoneEvent {
  type: "done";
  session_id: string;
  message_id: string | null;
  answer: string;
  sources: Citation[];
  check: Check;
  cached: boolean;
  latency_ms: number;
  total_latency_ms: number;
  usage: Usage | null;         // for a cached answer: usage of the ORIGINAL run
  reasoning?: Reasoning | null; // adaptive reasoning level (absent in old cached answers)
  ttft_ms: number | null;      // server: request -> first token
  timings: Timings;            // for a cached answer: timings of the ORIGINAL run
}

export interface ErrorEvent {
  type: "error";
  message: string;
}

export type StreamEvent = StatusEvent | SourcesEvent | TokenEvent | DoneEvent | ErrorEvent;

// ------------------------------------------------------------------ other endpoints
export interface DocumentInfo {
  doc_id: string;
  title: string;
  doc_type: string | null;
  source_url: string | null;
  publication_date: string | null; // ISO date
  n_pages: number | null;
  sha256: string | null;
  ingested_at: string | null;      // ISO datetime
}

export interface ApiError {
  error: string;
  message: string;
  details: Array<{ loc?: Array<string | number>; msg?: string }> | null;
  request_id: string | null;
}

// ------------------------------------------------------------------ frontend state
export type MessageStatus = "streaming" | "done" | "stopped" | "error";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  status: MessageStatus;
  statusText?: string;               // "Recherche dans les documents Orange..."
  step?: StatusEvent["step"];
  citations: Citation[];
  done?: DoneEvent;                  // full final event (check, usage, timings...)
  error?: string;
  clientTtftMs?: number | null;      // measured in the browser: click -> first token
  clientLatencyMs?: number | null;   // measured in the browser: click -> done
}
