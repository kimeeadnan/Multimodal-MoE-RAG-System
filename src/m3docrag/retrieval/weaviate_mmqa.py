"""Weaviate helpers for the MMQA wiki-passage text/keyword index.

Collection ``MmqTextChunk``: one object per text chunk with properties
``doc_id, chunk_id, title, url, text`` and a manually supplied BGE-small vector.
BM25 is built by Weaviate over ``text``.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterator, List

DEFAULT_COLLECTION = "MmqTextChunk"
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# BGE recommends this instruction prefix for queries (not for passages).
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

RETURN_PROPS = ["doc_id", "chunk_id", "title", "url", "text"]


def connect_weaviate():
    import weaviate

    host = os.getenv("WEAVIATE_HTTP_HOST", "localhost")
    port = int(os.getenv("WEAVIATE_HTTP_PORT", "8090"))
    grpc_port = int(os.getenv("WEAVIATE_GRPC_PORT", "50052"))
    client = weaviate.connect_to_local(host=host, port=port, grpc_port=grpc_port)
    if not client.is_ready():
        client.close()
        raise ConnectionError(f"Weaviate not ready at {host}:{port}")
    return client


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> List[str]:
    """Split on whitespace into ~max_chars chunks with a small overlap."""
    text = " ".join((text or "").split())
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            cut = text.rfind(" ", start, end)
            if cut > start + max_chars // 2:
                end = cut
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def ensure_collection(client, name: str = DEFAULT_COLLECTION, recreate: bool = False):
    from weaviate.classes.config import Configure, DataType, Property

    if recreate and client.collections.exists(name):
        client.collections.delete(name)
    if not client.collections.exists(name):
        client.collections.create(
            name=name,
            vectorizer_config=Configure.Vectorizer.none(),
            properties=[
                Property(name="doc_id", data_type=DataType.TEXT, skip_vectorization=True),
                Property(name="chunk_id", data_type=DataType.INT),
                Property(name="title", data_type=DataType.TEXT),
                Property(name="url", data_type=DataType.TEXT, skip_vectorization=True),
                Property(name="text", data_type=DataType.TEXT),
            ],
        )
    return client.collections.get(name)


def _to_hits(objects) -> List[Dict[str, Any]]:
    hits = []
    for o in objects:
        props = dict(o.properties)
        meta = getattr(o, "metadata", None)
        props["score"] = getattr(meta, "score", None) if meta else None
        props["distance"] = getattr(meta, "distance", None) if meta else None
        hits.append(props)
    return hits


def search_bm25(client, query: str, limit: int = 60, collection: str = DEFAULT_COLLECTION):
    from weaviate.classes.query import MetadataQuery

    coll = client.collections.get(collection)
    res = coll.query.bm25(
        query=query,
        limit=limit,
        return_properties=RETURN_PROPS,
        return_metadata=MetadataQuery(score=True),
    )
    return _to_hits(res.objects)


def search_dense(client, embed_model, query: str, limit: int = 60, collection: str = DEFAULT_COLLECTION):
    from weaviate.classes.query import MetadataQuery

    vec = embed_model.encode(BGE_QUERY_INSTRUCTION + query, normalize_embeddings=True).tolist()
    coll = client.collections.get(collection)
    res = coll.query.near_vector(
        near_vector=vec,
        limit=limit,
        return_properties=RETURN_PROPS,
        return_metadata=MetadataQuery(distance=True),
    )
    return _to_hits(res.objects)


def iter_mmqa_texts(path: str, max_docs: int | None = None) -> Iterator[Dict[str, Any]]:
    import jsonlines

    with jsonlines.open(path) as reader:
        for i, obj in enumerate(reader):
            if max_docs is not None and i >= max_docs:
                break
            yield obj
