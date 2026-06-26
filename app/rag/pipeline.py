"""
pipeline.py
───────────
RAG over a SINGLE consolidated Chroma store, with hybrid retrieval + reranking.

Retrieval flow (per query):

    embed query ONCE (bge-base)
        │
        ├── DENSE  : Chroma vector search        → top RAG_FETCH_K
        └── SPARSE : BM25 keyword search          → top RAG_FETCH_K
                          │
                    merge + dedupe (candidate pool)
                          │
              CROSS-ENCODER rerank (query+chunk read together)
                          │
                    top RAG_TOP_K  →  LLM condense  →  agent

Why each piece:
  • One store, one comparable similarity space, query embedded once.
  • BM25 catches exact-term matches embeddings miss (herb/asana/drug names,
    Sanskrit terms) — crucial for this Ayurveda/Yoga corpus.
  • The cross-encoder re-scores query+chunk *together* (far more precise than
    bi-encoder distance) and also gives one absolute relevance scale across the
    merged dense+sparse pool.

Everything heavy (store, BM25 index, cross-encoder) is built once and cached at
module level.

Scale note: the BM25 index is held in memory (rank_bm25). That's fine for the
current book corpus; at very large scale this is the piece to move to a backend
with native sparse search (e.g. Qdrant) — the `category` metadata already makes
that migration a drop-in.
"""

from __future__ import annotations

import os
import shutil

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker
from rank_bm25 import BM25Okapi

from app.config import settings
from app.services.llm import get_rag_llm

# ── Embeddings + semantic chunker (shared) ──
# bge-base recommends L2-normalized embeddings for retrieval. Use GPU if present.
try:
    import torch

    _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:  # noqa: BLE001 — torch is in deps, but stay defensive
    _DEVICE = "cpu"

embeddings = HuggingFaceEmbeddings(
    model_name=settings.EMBEDDING_MODEL,
    model_kwargs={"device": _DEVICE},
    encode_kwargs={"normalize_embeddings": True},
)
text_splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile")

# Absolute path for the single consolidated store.
_PERSIST_DIR = os.path.join(os.getcwd(), settings.RAG_PERSIST_DIR)

# Module-level caches (built once on first use).
_STORE: dict = {"vector_store": None}
_BM25: dict = {"index": None, "corpus": None}   # BM25Okapi + the Documents it indexes
_RERANKER: dict = {"model": None}


# ─────────────────────────────────────────────────────────────────────────────
# STORE BUILD / LOAD
# ─────────────────────────────────────────────────────────────────────────────

def _build_documents() -> list[Document]:
    """Read every category's .txt files, semantically chunk, and tag with category."""
    docs: list[Document] = []
    for category in settings.RAG_CATEGORIES:
        dir_path = os.path.join(settings.RAG_BASE_DIRECTORY, category)
        if not os.path.exists(dir_path):
            print(f"Category directory not found, skipping: {dir_path}")
            continue

        for filename in os.listdir(dir_path):
            if not filename.endswith(".txt"):
                continue
            file_path = os.path.join(dir_path, filename)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    text = f.read()
                chunks = text_splitter.split_text(text)
                for chunk in chunks:
                    if chunk.strip():
                        docs.append(Document(
                            page_content=chunk.strip(),
                            metadata={"source": filename, "category": category},
                        ))
            except Exception as e:  # noqa: BLE001
                print(f"Error processing {file_path}: {e}")
    return docs


def initialize_rag() -> Chroma:
    """Load the single consolidated Chroma store, or build it from all categories."""
    # Load existing consolidated store if present.
    if os.path.exists(_PERSIST_DIR):
        print(f"Found existing unified vector store at {_PERSIST_DIR}. Loading...")
        try:
            return Chroma(
                collection_name=settings.RAG_COLLECTION_NAME,
                persist_directory=_PERSIST_DIR,
                embedding_function=embeddings,
            )
        except Exception as e:  # noqa: BLE001
            print(f"Error loading {_PERSIST_DIR}: {e}. Will delete and rebuild.")
            shutil.rmtree(_PERSIST_DIR, ignore_errors=True)

    # Build a fresh consolidated store from all categories.
    print("No valid unified vector store found. Building from all categories...")
    docs = _build_documents()
    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=settings.RAG_COLLECTION_NAME,
        persist_directory=_PERSIST_DIR,
    )
    by_category: dict[str, int] = {}
    for d in docs:
        cat = d.metadata.get("category", "unknown")
        by_category[cat] = by_category.get(cat, 0) + 1
    print(f"Created unified vector store with {len(docs)} chunks: {by_category}")
    return vector_store


def get_store(force: bool = False) -> Chroma:
    """Lazily initialize and cache the single consolidated vector store."""
    if force or _STORE["vector_store"] is None:
        _STORE["vector_store"] = initialize_rag()
        # The BM25 index is derived from the store; invalidate it on (re)build.
        _BM25["index"] = None
        _BM25["corpus"] = None
    return _STORE["vector_store"]


# ─────────────────────────────────────────────────────────────────────────────
# HYBRID RETRIEVAL (dense Chroma + sparse BM25)
# ─────────────────────────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _get_corpus(store: Chroma) -> list[Document]:
    """All chunks currently in the store, as Documents (page_content + metadata).

    Works whether the store was just built or loaded from disk, since it reads
    straight from Chroma.
    """
    raw = store.get(include=["documents", "metadatas"])
    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []
    corpus: list[Document] = []
    for text, meta in zip(documents, metadatas):
        if text and text.strip():
            corpus.append(Document(page_content=text, metadata=meta or {}))
    return corpus


def _get_bm25(store: Chroma):
    """Build (once) and return (BM25Okapi index, corpus Documents)."""
    if _BM25["index"] is None:
        corpus = _get_corpus(store)
        tokenized = [_tokenize(d.page_content) for d in corpus]
        # Guard against an empty corpus (BM25Okapi requires a non-empty corpus).
        _BM25["index"] = BM25Okapi(tokenized) if tokenized else None
        _BM25["corpus"] = corpus
        print(f"Built BM25 keyword index over {len(corpus)} chunks.")
    return _BM25["index"], _BM25["corpus"]


def _dense_search(store: Chroma, query_vector: list[float], k: int) -> list[Document]:
    """Chroma vector search using the already-computed query embedding."""
    return store.similarity_search_by_vector(embedding=query_vector, k=k)


def _sparse_search(store: Chroma, question: str, k: int) -> list[Document]:
    """BM25 keyword search over the full corpus."""
    bm25, corpus = _get_bm25(store)
    if bm25 is None or not corpus:
        return []
    scores = bm25.get_scores(_tokenize(question))
    ranked = sorted(zip(corpus, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked[:k]]


def _hybrid_retrieve(store: Chroma, question: str, query_vector: list[float], fetch_k: int) -> list[Document]:
    """Union of dense + sparse candidates, deduplicated."""
    dense = _dense_search(store, query_vector, fetch_k)
    sparse = _sparse_search(store, question, fetch_k)

    seen: set = set()
    merged: list[Document] = []
    for doc in dense + sparse:
        key = (doc.metadata.get("source"), hash(doc.page_content))
        if key not in seen:
            seen.add(key)
            merged.append(doc)
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-ENCODER RERANKING
# ─────────────────────────────────────────────────────────────────────────────

# Minimum cross-encoder score for a chunk to be kept. Chunks below this are
# dropped; if NOTHING clears the bar, RAG returns "NULL" (honest "no relevant
# context") instead of forcing weak chunks into the answer. ms-marco-MiniLM emits
# unbounded logits (~ -11..+11); this lenient default removes clearly off-topic
# chunks. Tune using the rerank-score logs printed in _rerank().
RERANK_SCORE_THRESHOLD = -6.0


def _get_reranker():
    """Lazily load and cache the cross-encoder reranker."""
    if _RERANKER["model"] is None:
        from sentence_transformers import CrossEncoder

        _RERANKER["model"] = CrossEncoder(settings.RERANK_MODEL, device=_DEVICE)
        print(f"Loaded cross-encoder reranker: {settings.RERANK_MODEL}")
    return _RERANKER["model"]


def _rerank(question: str, candidates: list[Document], top_k: int) -> list[Document]:
    """Rerank candidates by query+chunk relevance, drop anything below
    RERANK_SCORE_THRESHOLD, and return up to top_k.

    Returns [] when nothing clears the bar (caller treats that as "no context").
    Falls back to the original order on any failure (never blocks the answer).
    """
    if not candidates:
        return []
    try:
        reranker = _get_reranker()
        pairs = [(question, d.page_content) for d in candidates]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)

        kept = [(doc, float(s)) for doc, s in ranked if float(s) >= RERANK_SCORE_THRESHOLD][:top_k]
        if kept:
            print(f"Rerank kept {len(kept)}/{len(candidates)} "
                  f"(scores: {[round(s, 2) for _, s in kept]})")
            return [doc for doc, _ in kept]

        top_score = float(ranked[0][1])
        print(f"Rerank: nothing cleared threshold {RERANK_SCORE_THRESHOLD} "
              f"(best score {top_score:.2f}); returning no context.")
        return []
    except Exception as e:  # noqa: BLE001
        print(f"Reranking failed, using dense+sparse order: {e}")
        return candidates[:top_k]


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────

def get_rag_response(question: str, top_k: int | None = None) -> str:
    """Hybrid-retrieve + rerank the top chunks and return them as context for the
    main agent.

    The extra LLM "condense" hop is currently DISABLED (see below): now that we
    rerank + score-floor the chunks, the top_k are clean enough to hand straight
    to the agent, which saves a full big-model call on every RAG query. Re-enable
    by uncommenting the condense block at the end.

    Returns "NULL" when nothing relevant is found (the retrieve node treats that
    as "no RAG context").
    """
    store = get_store()
    # llm = get_rag_llm()  # only needed for the (disabled) condense step below
    top_k = top_k or settings.RAG_TOP_K

    # Embed the query a single time; reuse for the dense search.
    query_vector = embeddings.embed_query(question)

    # Dense + sparse → merged candidate pool → cross-encoder rerank → top_k.
    candidates = _hybrid_retrieve(store, question, query_vector, settings.RAG_FETCH_K)
    if not candidates:
        return "NULL"
    top_docs = _rerank(question, candidates, top_k)
    if not top_docs:
        return "NULL"  # nothing relevant cleared the rerank threshold

    combined_context = ""
    for doc in top_docs:
        category = doc.metadata.get("category", "unknown")
        combined_context += f"--- Source: {category} ---\n{doc.page_content}\n\n"

    # Return the reranked chunks directly (condense step disabled for now).
    return combined_context

    # ── (DISABLED) LLM CONDENSE STEP ─────────────────────────────────────────
    # Extra "key extractor" pass that summarises the reranked chunks before they
    # reach the agent. Cut for speed (one fewer big-model call per RAG query)
    # since rerank + score-floor already yield clean context. To re-enable,
    # uncomment this block, delete the `return combined_context` above, and
    # restore `llm = get_rag_llm()` near the top of this function:
    #
    # final_answer = llm.invoke(
    #     f"""You are a wellness expert. You are being used as a key extractor from a set of documents that are being returned from rag (cosine similarity).
    #     Now based on the user input question, and the context (that is basically returned from the rag search), you need to further extract all those statements that properly answer the user query
    #     There's a much bigger LLM in the architecture after you that'll provide the final answer to the user.
    #     So your reponse must be such that when given to the bigger LLM, it can easily incorporate the response into the final answer and the answer looks to the point, crisp but at the same time detailed enough.
    #     You've extract, summarise and condense it well.
    #     Context:{combined_context}
    #     Input Question: {question}
    # """
    # )
    # return final_answer.content
