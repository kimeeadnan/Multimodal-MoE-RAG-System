"""Index MMQA wiki passages into Weaviate (BGE-small vectors + BM25).

Example:
    python examples/run_weaviate_index_mmqa.py \
        --texts_path $LOCAL_DATA_DIR/m3-docvqa/multimodalqa/MMQA_texts.jsonl \
        --max_docs 50 --recreate
"""

from __future__ import annotations

import argparse

from loguru import logger
from tqdm import tqdm

from m3docrag.retrieval.weaviate_mmqa import (
    DEFAULT_COLLECTION,
    DEFAULT_EMBED_MODEL,
    chunk_text,
    connect_weaviate,
    ensure_collection,
    iter_mmqa_texts,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--texts_path", required=True)
    p.add_argument("--collection", default=DEFAULT_COLLECTION)
    p.add_argument("--embed_model", default=DEFAULT_EMBED_MODEL)
    p.add_argument("--max_docs", type=int, default=None)
    p.add_argument("--chunk_chars", type=int, default=1200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--recreate", action="store_true")
    args = p.parse_args()

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.embed_model)
    client = connect_weaviate()
    try:
        coll = ensure_collection(client, args.collection, recreate=args.recreate)

        buf = []

        def flush():
            if not buf:
                return
            vecs = model.encode(
                [b["text"] for b in buf], batch_size=args.batch_size, normalize_embeddings=True
            )
            with coll.batch.dynamic() as batch:
                for props, v in zip(buf, vecs):
                    batch.add_object(properties=props, vector=v.tolist())
            buf.clear()

        n_docs = n_chunks = 0
        for doc in tqdm(iter_mmqa_texts(args.texts_path, args.max_docs), desc="docs"):
            n_docs += 1
            for i, ch in enumerate(chunk_text(doc.get("text", ""), max_chars=args.chunk_chars)):
                buf.append(
                    {
                        "doc_id": str(doc["id"]),
                        "chunk_id": i,
                        "title": doc.get("title", ""),
                        "url": doc.get("url", ""),
                        "text": ch,
                    }
                )
                n_chunks += 1
                if len(buf) >= args.batch_size * 8:
                    flush()
        flush()
        failed = coll.batch.failed_objects
        if failed:
            logger.warning(f"{len(failed)} objects failed to insert; first: {failed[0]}")
        logger.info(f"Indexed {n_docs} docs / {n_chunks} chunks into {args.collection}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
