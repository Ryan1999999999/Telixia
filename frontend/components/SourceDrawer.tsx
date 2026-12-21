"use client";

import { useEffect, useState } from "react";
import { Check, Copy, ExternalLink, FileText, X } from "lucide-react";
import type { Citation, DocumentInfo } from "@/lib/types";
import { API_URL } from "@/hooks/useChatStream";
import { citationLabel, confidenceLevel, fmtDate, fmtPercent, LEVEL_STYLES } from "@/lib/format";

interface Props {
  citation: Citation | null;   // null = closed
  onClose: () => void;
}

/**
 * Side panel opened by a [n] pill: the full source text, its confidence and its provenance
 * (document type, dates, SHA-256 of the PDF), loaded from GET /api/v1/documents/{doc_id}.
 */
export function SourceDrawer({ citation, onClose }: Props) {
  const [info, setInfo] = useState<DocumentInfo | null>(null);
  const [infoError, setInfoError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const docId = citation?.doc_id ?? null;

  // Provenance: fetched only when a source is opened (keeps the SSE stream light).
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
    return () => controller.abort();   // closing or switching source cancels the request
  }, [docId]);

  // Escape closes the drawer.
  useEffect(() => {
    if (!citation) return;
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
    const ref = [citationLabel(citation), citation.source_url].filter(Boolean).join(" · ");
    try {
      await navigator.clipboard.writeText(ref);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <button type="button" aria-label="Fermer" onClick={onClose} className="absolute inset-0 bg-slate-900/30" />

      <aside
        role="dialog"
        aria-modal="true"
        aria-label={`Source ${citation.n}`}
        className="relative flex h-full w-full max-w-xl flex-col bg-white shadow-2xl"
      >
        <header className="flex items-start gap-3 border-b border-slate-200 p-4">
          <span className={`mt-0.5 rounded border px-2 py-0.5 text-sm font-bold ${styles.pill}`}>{citation.n}</span>
          <div className="min-w-0 flex-1">
            <h2 className="font-semibold text-slate-900">{citation.title ?? "Document sans titre"}</h2>
            <p className="text-sm text-slate-500">
              {[citation.section, citation.page ? `page ${citation.page}` : null].filter(Boolean).join(" · ")}
              {citation.cited ? "" : " · non citée dans la réponse"}
            </p>
          </div>
          <button type="button" onClick={onClose} className="rounded p-1 text-slate-500 hover:bg-slate-100" aria-label="Fermer">
            <X className="h-5 w-5" />
          </button>
        </header>

        <div className="flex-1 space-y-5 overflow-y-auto p-4">
          <section>
            <div className="mb-1 flex items-baseline justify-between text-sm">
              <span className="font-medium text-slate-700">Pertinence</span>
              <span className={`font-semibold ${styles.text}`}>
                {fmtPercent(citation.confidence)} · {styles.label}
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
              <div className={`h-full ${styles.bar}`} style={{ width: `${Math.round((citation.confidence ?? 0) * 100)}%` }} />
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Score brut du reranker : {citation.rerank_score?.toFixed(2) ?? "—"} (logit, calibré en 0–1 par une sigmoïde)
            </p>
          </section>

          <section>
            <h3 className="mb-1 text-sm font-medium text-slate-700">Texte de la source (transmis au modèle)</h3>
            <div className="max-h-[45vh] overflow-y-auto whitespace-pre-wrap rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm leading-relaxed text-slate-800">
              {body}
            </div>
          </section>

          <section>
            <h3 className="mb-2 flex items-center gap-1 text-sm font-medium text-slate-700">
              <FileText className="h-4 w-4" aria-hidden /> Provenance
            </h3>
            {infoError && <p className="text-sm text-red-600">Impossible de charger la provenance ({infoError}).</p>}
            {!info && !infoError && <p className="text-sm text-slate-400">Chargement...</p>}
            {info && (
              <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
                <dt className="text-slate-500">Type</dt>
                <dd>{info.doc_type ?? "—"}</dd>
                <dt className="text-slate-500">Publication</dt>
                <dd>{fmtDate(info.publication_date)}</dd>
                <dt className="text-slate-500">Pages</dt>
                <dd>{info.n_pages ?? "—"}</dd>
                <dt className="text-slate-500">Ingéré le</dt>
                <dd>{fmtDate(info.ingested_at, true)}</dd>
                <dt className="text-slate-500">SHA-256</dt>
                <dd className="break-all font-mono text-xs text-slate-600" title="Empreinte du fichier PDF : prouve la version exacte utilisée">
                  {info.sha256 ?? "—"}
                </dd>
              </dl>
            )}
          </section>
        </div>

        <footer className="flex gap-2 border-t border-slate-200 p-4">
          {pdfUrl && (
            <a
              href={pdfUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-2 rounded-lg bg-orange-500 px-3 py-2 text-sm font-medium text-white hover:bg-orange-600"
            >
              <ExternalLink className="h-4 w-4" aria-hidden /> Ouvrir le PDF
            </a>
          )}
          <button
            type="button"
            onClick={copyReference}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-700 hover:bg-slate-50"
          >
            {copied ? <Check className="h-4 w-4 text-emerald-600" aria-hidden /> : <Copy className="h-4 w-4" aria-hidden />}
            {copied ? "Référence copiée" : "Copier la référence"}
          </button>
        </footer>
      </aside>
    </div>
  );
}
