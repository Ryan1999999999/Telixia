"use client";

import { useEffect, useRef, useState } from "react";
import { Check, Copy, ExternalLink, FileText, Fingerprint, X } from "lucide-react";
import type { Citation, DocumentInfo } from "@/lib/types";
import { API_URL } from "@/hooks/useChatStream";
import { citationLabel, confidenceLevel, fmtDate, fmtPercent, LEVEL_STYLES } from "@/lib/format";

interface Props {
  citation: Citation | null;   // null = closed
  onClose: () => void;
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <>
      <dt className="text-muted">{label}</dt>
      <dd className="text-fg">{children}</dd>
    </>
  );
}

/**
 * Source panel opened by a [n] badge: excerpt given to the model, estimated confidence and
 * provenance (GET /api/v1/documents/{doc_id}, fetched only when a source is opened).
 */
export function SourceDrawer({ citation, onClose }: Props) {
  const [info, setInfo] = useState<DocumentInfo | null>(null);
  const [infoError, setInfoError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const closeRef = useRef<HTMLButtonElement>(null);
  const docId = citation?.doc_id ?? null;

  useEffect(() => {
    setInfo(null);
    setInfoError(null);
    setCopied(false);
    if (!docId) return;
    const controller = new AbortController();
    fetch(`${API_URL}/api/v1/documents/${encodeURIComponent(docId)}`, { signal: controller.signal })
      .then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return (await res.json()) as DocumentInfo;
      })
      .then(setInfo)
      .catch((err: unknown) => {
        if (!controller.signal.aborted) setInfoError(err instanceof Error ? err.message : "erreur réseau");
      });
    return () => controller.abort();
  }, [docId]);

  // Escape closes; focus goes to the close button when the panel opens (keyboard users).
  useEffect(() => {
    if (!citation) return;
    closeRef.current?.focus();
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [citation, onClose]);

  if (!citation) return null;

  const level = confidenceLevel(citation.confidence);
  const styles = LEVEL_STYLES[level];
  const pdfUrl = citation.source_url ? `${citation.source_url}${citation.page ? `#page=${citation.page}` : ""}` : null;
  const body = citation.text ?? citation.snippet ?? "Texte non disponible.";

  const copyReference = async () => {
    try {
      await navigator.clipboard.writeText([citationLabel(citation), citation.source_url].filter(Boolean).join(" · "));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <button
        type="button"
        aria-label="Fermer"
        tabIndex={-1}
        onClick={onClose}
        className="absolute inset-0 animate-fade-in bg-slate-950/30 backdrop-blur-[1px] dark:bg-black/50"
      />

      <aside
        role="dialog"
        aria-modal="true"
        aria-label={`Source ${citation.n}`}
        className="relative flex h-full w-full max-w-[560px] animate-slide-in flex-col border-l border-line bg-surface shadow-panel"
      >
        <header className="flex items-start gap-3 border-b border-line px-5 py-4">
          <span
            className={`mt-0.5 inline-flex h-6 min-w-6 items-center justify-center rounded-md border px-1.5 text-xs font-semibold ${
              citation.cited ? "border-success/25 bg-success/10 text-success" : "border-line bg-surface-2 text-muted"
            }`}
          >
            {citation.n}
          </span>
          <div className="min-w-0 flex-1">
            <h2 className="text-[15px] font-semibold leading-snug text-fg">{citation.title ?? "Document sans titre"}</h2>
            <p className="mt-0.5 text-sm text-muted">
              {[citation.section, citation.page ? `page ${citation.page}` : null].filter(Boolean).join(" · ")}
              {citation.cited ? " · citée dans la réponse" : " · non citée dans la réponse"}
            </p>
          </div>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label="Fermer"
            className="rounded-md p-1 text-muted transition-colors hover:bg-surface-2 hover:text-fg focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
          >
            <X className="h-5 w-5" aria-hidden />
          </button>
        </header>

        <div className="flex-1 space-y-6 overflow-y-auto px-5 py-5">
          <section>
            <div className="flex items-baseline justify-between text-sm">
              <span className="font-medium text-fg">Confiance estimée</span>
              <span className={`font-semibold tabular-nums ${styles.text}`}>
                {fmtPercent(citation.confidence)} · {styles.label}
              </span>
            </div>
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-surface-2">
              <div
                className={`h-full rounded-full ${styles.bar} transition-[width] duration-300`}
                style={{ width: `${Math.round((citation.confidence ?? 0) * 100)}%` }}
              />
            </div>
            <p className="mt-2 text-xs leading-relaxed text-muted">
              Estimation dérivée du score du reranker ({citation.rerank_score?.toFixed(2) ?? "—"}), calibrée sur le jeu
              de test. Ce n&apos;est pas une probabilité garantie.
            </p>
          </section>

          <section>
            <h3 className="mb-2 text-sm font-medium text-fg">Extrait transmis au modèle</h3>
            <div className="max-h-[42vh] overflow-y-auto whitespace-pre-wrap rounded-xl border border-line bg-surface-2 p-4 text-sm leading-relaxed text-fg">
              {body}
            </div>
          </section>

          <section>
            <h3 className="mb-2 flex items-center gap-1.5 text-sm font-medium text-fg">
              <FileText className="h-4 w-4 text-muted" aria-hidden /> Provenance
            </h3>
            {infoError && <p className="text-sm text-danger">Provenance indisponible ({infoError}).</p>}
            {!info && !infoError && (
              <div className="space-y-2" aria-label="Chargement">
                {[0, 1, 2].map((i) => (
                  <div key={i} className="h-3.5 animate-pulse rounded bg-surface-2" style={{ width: `${70 - i * 15}%` }} />
                ))}
              </div>
            )}
            {info && (
              <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-2 text-sm">
                <Row label="Type">{info.doc_type ?? "—"}</Row>
                <Row label="Publication">{fmtDate(info.publication_date)}</Row>
                <Row label="Pages">{info.n_pages ?? "—"}</Row>
                <Row label="Ingéré le">{fmtDate(info.ingested_at, true)}</Row>
                <dt className="inline-flex items-center gap-1 text-muted">
                  <Fingerprint className="h-3.5 w-3.5" aria-hidden /> SHA-256
                </dt>
                <dd
                  className="break-all font-mono text-xs leading-relaxed text-muted"
                  title="Empreinte du fichier PDF : prouve la version exacte utilisée"
                >
                  {info.sha256 ?? "—"}
                </dd>
              </dl>
            )}
          </section>
        </div>

        <footer className="flex gap-2 border-t border-line px-5 py-4">
          {pdfUrl && (
            <a
              href={pdfUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex h-9 items-center gap-2 rounded-lg bg-accent px-3.5 text-sm font-medium text-white transition-colors hover:bg-accent-hover focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
            >
              <ExternalLink className="h-4 w-4" aria-hidden /> Ouvrir le PDF
            </a>
          )}
          <button
            type="button"
            onClick={copyReference}
            className="inline-flex h-9 items-center gap-2 rounded-lg border border-line px-3.5 text-sm text-fg transition-colors hover:bg-surface-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
          >
            {copied ? <Check className="h-4 w-4 text-success" aria-hidden /> : <Copy className="h-4 w-4 text-muted" aria-hidden />}
            {copied ? "Référence copiée" : "Copier la référence"}
          </button>
        </footer>
      </aside>
    </div>
  );
}
