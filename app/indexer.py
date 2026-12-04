import argparse
import hashlib
import json
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.providers import build_models
from app.storage import build_vector_store, collection_name, delete_stale_chunks

EMBED_BATCH_SIZE = 64


def parse_markdown(path: Path) -> Document:
    text = path.read_text(encoding="utf-8-sig")
    match = re.match(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)(.*)\Z", text, re.DOTALL)
    if not match:
        raise ValueError(f"Missing YAML frontmatter: {path}")
    header, body = match.groups()
    metadata = dict(line.split(":", 1) for line in header.splitlines() if ":" in line)
    metadata = {key.strip(): value.strip().strip("'\"") for key, value in metadata.items()}
    required = {"ticker", "filing_type", "period", "section"}
    if not all(metadata.get(field) for field in required):
        raise ValueError(f"Missing or empty frontmatter fields in {path}")
    metadata["ticker"] = metadata["ticker"].upper()
    metadata["document_id"] = path.stem
    return Document(page_content=body.strip(), metadata=metadata)


def make_chunk_id(col_name: str, document_id: str, index: int, content: str) -> str:
    return hashlib.sha256(f"{col_name}:{document_id}:{index}:{content}".encode()).hexdigest()


def index_documents(reset: bool = False) -> dict[str, int]:
    settings = get_settings()
    _, embeddings = build_models(settings)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    docs = [parse_markdown(path) for path in sorted(settings.documents_dir.glob("*.md"))]
    if not docs:
        raise ValueError(f"No Markdown filings found in {settings.documents_dir}")
    chunks = splitter.split_documents(docs)
    collection = collection_name(settings)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = make_chunk_id(
            collection,
            chunk.metadata["document_id"],
            index,
            chunk.page_content,
        )
    ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    texts = [chunk.page_content for chunk in chunks]
    # Embed first: a failed embedding call must not leave an existing index deleted.
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        vectors.extend(embeddings.embed_documents(texts[start : start + EMBED_BATCH_SIZE]))
    store = build_vector_store(settings, embeddings, pre_delete_collection=reset)
    store.add_embeddings(
        texts=texts,
        embeddings=vectors,
        metadatas=[chunk.metadata for chunk in chunks],
        ids=ids,
    )
    if not reset:
        delete_stale_chunks(settings, ids)
    return {"documents": len(docs), "chunks_indexed": len(chunks)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Index SEC filing Markdown documents")
    parser.add_argument("--reset", action="store_true", help="Replace the provider/model collection first")
    args = parser.parse_args()
    result = index_documents(reset=args.reset)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
