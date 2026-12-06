import argparse
import hashlib
import json
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.providers import build_models
from app.storage import build_vector_store, collection_name, write_index

EMBED_BATCH_SIZE = 64
MANIFEST_NAME = "MANIFEST"


def parse_markdown(path: Path) -> Document:
    text = path.read_text(encoding="utf-8-sig")
    match = re.match(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)(.*)\Z", text, re.DOTALL)
    if not match:
        raise ValueError(f"Missing YAML frontmatter: {path}")
    header, body = match.groups()
    metadata = {}
    for raw_line in header.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Malformed frontmatter line in {path}: {line!r}")
        key, value = line.split(":", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty frontmatter key in {path}")
        if key in metadata:
            raise ValueError(f"Duplicate frontmatter field {key!r} in {path}")
        metadata[key] = value.strip().strip("'\"")
    required = {"ticker", "filing_type", "period", "section"}
    if not all(metadata.get(field) for field in required):
        raise ValueError(f"Missing or empty frontmatter fields in {path}")
    metadata["ticker"] = metadata["ticker"].upper()
    metadata["document_id"] = path.stem
    body = body.strip()
    if not body:
        raise ValueError(f"Empty filing body: {path}")
    return Document(page_content=body, metadata=metadata)


def load_manifest(path: Path) -> set[str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read the --reset manifest at {path}") from exc
    return {line.strip() for line in lines if line.strip() and not line.strip().startswith("#")}


def make_chunk_id(col_name: str, document_id: str, index: int, content: str) -> str:
    return hashlib.sha256(f"{col_name}:{document_id}:{index}:{content}".encode()).hexdigest()


def index_documents(prune: bool = False, manifest: Path | None = None) -> dict[str, int]:
    settings = get_settings()
    paths = sorted(settings.documents_dir.glob("*.md"))
    if not paths:
        raise ValueError(f"No Markdown filings found in {settings.documents_dir}")
    if prune:
        # Global pruning assumes this run is the complete corpus; make that explicit.
        expected = load_manifest(manifest or settings.documents_dir / MANIFEST_NAME)
        found = {path.name for path in paths}
        if found != expected:
            raise ValueError(
                "Manifest mismatch for --reset: "
                f"missing={sorted(expected - found)} unexpected={sorted(found - expected)}"
            )
    _, embeddings = build_models(settings)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    docs = [parse_markdown(path) for path in paths]
    chunks = splitter.split_documents(docs)
    if not chunks:
        # An empty body yields no chunks, and an empty write would fail in PostgreSQL.
        raise ValueError("No chunks produced; check for empty filing bodies")
    collection = collection_name(settings)
    # Index per document, so adding an earlier-sorting filing does not renumber other filings' chunks.
    counters: dict[str, int] = {}
    for chunk in chunks:
        document_id = chunk.metadata["document_id"]
        index = counters.get(document_id, 0)
        counters[document_id] = index + 1
        chunk.metadata["chunk_id"] = make_chunk_id(
            collection,
            document_id,
            index,
            chunk.page_content,
        )
    ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    ids_by_document: dict[str, list[str]] = {}
    for chunk in chunks:
        ids_by_document.setdefault(chunk.metadata["document_id"], []).append(chunk.metadata["chunk_id"])
    texts = [chunk.page_content for chunk in chunks]
    # Embed first: a failed embedding call must not touch the existing index.
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        vectors.extend(embeddings.embed_documents(texts[start : start + EMBED_BATCH_SIZE]))
    # Ensure the extension, tables and collection exist before the atomic write.
    build_vector_store(settings, embeddings)
    pruned = write_index(
        settings,
        texts=texts,
        vectors=vectors,
        metadatas=[chunk.metadata for chunk in chunks],
        ids=ids,
        ids_by_document=ids_by_document,
        prune=prune,
    )
    return {"documents": len(docs), "chunks_indexed": len(chunks), "chunks_pruned": pruned}


def main() -> None:
    parser = argparse.ArgumentParser(description="Index SEC filing Markdown documents")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Also delete chunks of filings not listed in the documents manifest",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help=f"Corpus manifest used to verify --reset (default: DOCUMENTS_DIR/{MANIFEST_NAME})",
    )
    args = parser.parse_args()
    result = index_documents(prune=args.reset, manifest=args.manifest)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
