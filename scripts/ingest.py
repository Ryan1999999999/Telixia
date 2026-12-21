"""Ingestion: chunks -> BGE-M3 (dense + sparse) -> Qdrant, documents & parents -> PostgreSQL.

Standalone: one command runs the whole pipeline.

    python scripts/ingest.py                 # full pipeline (steps below run only when needed)
    python scripts/ingest.py --recreate      # drop and rebuild the Qdrant collection
    python scripts/ingest.py --rebuild       # force the chunking step again
    python scripts/ingest.py --limit 200     # quick test on the first 200 chunks

Steps:
    0. no data/raw/docs/manifest.csv      -> scripts/download_orange_docs.py (PDFs + manifest)
    1. chunks missing or older than input -> scripts/build_chunks.py (PDFs -> data/processed/*.jsonl)
    2. BGE-M3 dense + sparse              -> Qdrant;  documents + parent chunks -> PostgreSQL

Idempotent: point ids are deterministic UUIDs (uuid5 of doc_id + chunk number), so
running it twice overwrites instead of duplicating.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pg8000.dbapi as pg  # noqa: E402
from qdrant_client import QdrantClient, models  # noqa: E402
from tqdm import tqdm  # noqa: E402

from telixia.core.config import get_settings  # noqa: E402
from telixia.core.embedding_cache import EmbeddingCache, seed_from_qdrant  # noqa: E402
from telixia.core.embeddings import Embedder  # noqa: E402

warnings.filterwarnings("ignore", message="Api key is used with an insecure connection")

PROCESSED = ROOT / "data" / "processed"
COLLECTION = "telixia_docs"
UPSERT_BATCH = 64  # points per Qdrant call (course recommendation: 64 or 128)
EMBED_BATCH = 8  # texts per forward pass of the model (CPU friendly)

KEYWORD_FIELDS = ["doc_id", "doc_type", "category", "offer_line", "chunk_type", "country", "language", "source"]
PAYLOAD_DROP = {"embed_text", "id"}  # not needed in Qdrant (embed_text = context + text)


def run_step(script: str) -> None:
    """Runs another pipeline script with the same Python (venv) and stops on failure."""
    print(f"\n>>> python scripts/{script}")
    subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=True)


def prepare_inputs(force_rebuild: bool) -> bool:
    """Makes sure the PDFs and the chunk files exist and are up to date."""
    manifest = ROOT / "data" / "raw" / "docs" / "manifest.csv"
    chunks = PROCESSED / "chunks.jsonl"
    parents = PROCESSED / "parents.jsonl"
    if not manifest.exists():
        print("No corpus found: downloading the Orange documents first.")
        run_step("download_orange_docs.py")
        if not manifest.exists():
            sys.exit("Download produced no manifest: check the network and data/raw/SOURCES.md")
    code = [ROOT / "scripts" / "build_chunks.py", *sorted((ROOT / "src" / "telixia" / "ingestion").glob("*.py"))]
    newest_input = max(p.stat().st_mtime for p in [manifest, *code])
    stale = not chunks.exists() or not parents.exists() or chunks.stat().st_mtime < newest_input
    if force_rebuild or stale:
        reason = "forced" if force_rebuild else "chunks missing or older than the corpus/chunking code"
        print(f"Building chunks ({reason}).")
        run_step("build_chunks.py")
        return True
    print("Chunks are up to date (use --rebuild to force).")
    return False


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------- Qdrant
def ensure_collection(client: QdrantClient, dim: int, recreate: bool) -> None:
    exists = client.collection_exists(COLLECTION)
    if exists and recreate:
        client.delete_collection(COLLECTION)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config={
                "dense": models.VectorParams(
                    size=dim,
                    distance=models.Distance.COSINE,
                    hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
                )
            },
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )
        print(f"Collection '{COLLECTION}' created (dense {dim}d Cosine HNSW m=16 ef=100 + sparse)")
    # payload indexes = fast filtering inside the HNSW search
    for field in KEYWORD_FIELDS:
        client.create_payload_index(COLLECTION, field, models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(COLLECTION, "publication_date", models.PayloadSchemaType.DATETIME)
    client.create_payload_index(COLLECTION, "page", models.PayloadSchemaType.INTEGER)
    client.create_payload_index(COLLECTION, "is_synthetic", models.PayloadSchemaType.BOOL)


def index_chunks(client: QdrantClient, settings, cache: EmbeddingCache, chunks: list[dict]) -> None:
    """Encodes only the chunks missing from the cache, then upserts every chunk."""
    start = time.time()
    missing = [c for c in chunks if cache.get(c["embed_text"]) is None]
    print(f"{len(chunks)} chunks: {len(chunks) - len(missing)} vectors from cache, {len(missing)} to encode")
    if missing:
        print(f"Loading {settings.embedding_model}...")
        embedder = Embedder(settings.embedding_model)
        print(f"Model on {embedder.device}")
        with tqdm(total=len(missing), desc="encode", unit="chunk") as bar:
            for i in range(0, len(missing), UPSERT_BATCH):
                batch = missing[i : i + UPSERT_BATCH]
                enc = embedder.encode([c["embed_text"] for c in batch], batch_size=EMBED_BATCH)
                cache.put_many(
                    [
                        (c["embed_text"], e.dense, e.sparse_indices, e.sparse_values)
                        for c, e in zip(batch, enc, strict=False)
                    ]
                )
                bar.update(len(batch))
    with tqdm(total=len(chunks), desc="upsert", unit="chunk") as bar:
        for i in range(0, len(chunks), UPSERT_BATCH):
            batch = chunks[i : i + UPSERT_BATCH]
            points = []
            for c in batch:
                dense, idx, val = cache.get(c["embed_text"])
                points.append(
                    models.PointStruct(
                        id=c["id"],
                        vector={"dense": dense, "sparse": models.SparseVector(indices=idx, values=val)},
                        payload={k: v for k, v in c.items() if k not in PAYLOAD_DROP},
                    )
                )
            client.upsert(COLLECTION, points=points, wait=True)
            bar.update(len(batch))
    elapsed = time.time() - start
    print(f"{len(chunks)} chunks indexed in {elapsed:.0f}s ({len(missing)} encoded)")


# ------------------------------------------------------------------------- PostgreSQL
def file_info(path: Path) -> tuple[str, int | None]:
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        import pymupdf

        with pymupdf.open(path) as d:
            return sha, d.page_count
    except Exception:
        return sha, None


def save_registry(settings, chunks: list[dict], parents: list[dict]) -> None:
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for c in chunks:
        by_doc[c["doc_id"]].append(c)

    conn = pg.connect(**settings.pg_params())
    cur = conn.cursor()
    for doc_id, cs in by_doc.items():
        c0 = cs[0]
        file_path = next((p for p in (ROOT / "data" / "raw" / "docs").rglob(c0["source"])), None)
        sha, n_pages = file_info(file_path) if file_path else (None, None)
        cur.execute(
            """
            INSERT INTO docs.documents (doc_id, title, source_url, file_path, category, doc_type,
                country, publication_date, language, is_synthetic, sha256, n_pages, n_chunks)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s::date,%s,%s,%s,%s,%s)
            ON CONFLICT (doc_id) DO UPDATE SET
                title = EXCLUDED.title, source_url = EXCLUDED.source_url,
                file_path = EXCLUDED.file_path, category = EXCLUDED.category,
                doc_type = EXCLUDED.doc_type, publication_date = EXCLUDED.publication_date,
                sha256 = EXCLUDED.sha256, n_pages = EXCLUDED.n_pages,
                n_chunks = EXCLUDED.n_chunks, ingested_at = now()
            """,
            (
                doc_id,
                c0["title"],
                c0["source_url"],
                file_path.relative_to(ROOT).as_posix() if file_path else c0["source"],
                c0["category"],
                c0["doc_type"],
                c0["country"],
                c0["publication_date"],
                c0["language"],
                c0["is_synthetic"],
                sha,
                n_pages,
                len(cs),
            ),
        )
    docs_kept = set(by_doc)
    rows = [
        (p["parent_id"], p["doc_id"], p["section"], p["page_start"], p["page_end"], p["text"])
        for p in parents
        if p["doc_id"] in docs_kept
    ]
    cur.executemany(
        """
        INSERT INTO docs.parent_chunks (parent_id, doc_id, section, page_start, page_end, content)
        VALUES (%s,%s,%s,%s,%s,%s)
        ON CONFLICT (parent_id) DO UPDATE SET
            section = EXCLUDED.section, page_start = EXCLUDED.page_start,
            page_end = EXCLUDED.page_end, content = EXCLUDED.content
        """,
        rows,
    )
    conn.commit()
    conn.close()
    print(f"PostgreSQL: {len(by_doc)} documents, {len(rows)} parent chunks upserted")


# ------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    ap.add_argument("--limit", type=int, default=0, help="only the first N chunks (test)")
    ap.add_argument("--rebuild", action="store_true", help="force the chunking step")
    args = ap.parse_args()

    rebuilt = prepare_inputs(args.rebuild)
    settings = get_settings()
    chunks = load_jsonl(PROCESSED / "chunks.jsonl")
    parents = load_jsonl(PROCESSED / "parents.jsonl")
    if args.limit:
        chunks = chunks[: args.limit]
    print(f"{len(chunks)} chunks, {len(parents)} parents loaded")

    save_registry(settings, chunks, parents)  # parents first: the LLM context store

    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key.get_secret_value(), timeout=120)
    cache = EmbeddingCache(PROCESSED / "embedding_cache.sqlite")
    synced = seed_from_qdrant(client, cache, COLLECTION)  # before a recreate deletes them
    print(f"Embedding cache: {cache.size()} vectors ({synced} synced from '{COLLECTION}')")
    recreate = args.recreate or (rebuilt and not args.limit)
    if recreate and not args.recreate:
        print("Chunks were rebuilt: recreating the collection so no stale point remains.")
    ensure_collection(client, settings.embedding_dim, recreate)
    index_chunks(client, settings, cache, chunks)

    info = client.get_collection(COLLECTION)
    print(f"\nCollection '{COLLECTION}': {info.points_count} points, status {info.status}")
    print(f"Dashboard: {settings.qdrant_url}/dashboard#/collections/{COLLECTION}")


if __name__ == "__main__":
    main()
