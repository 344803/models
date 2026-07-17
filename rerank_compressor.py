"""
Cross-Encoder 重排模块。
"""
from typing import List, Sequence
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from config import RERANKER_MODEL_NAME, TOP_K_RERANK

_reranker = None


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        print(f"加载重排模型: {RERANKER_MODEL_NAME}")
        _reranker = CrossEncoder(RERANKER_MODEL_NAME)
    return _reranker


def rerank_docs(
    query: str,
    documents: Sequence[Document],
    top_k: int = TOP_K_RERANK,
) -> List[Document]:
    if not documents:
        return []
    reranker = _get_reranker()
    pairs = [[query, d.page_content] for d in documents]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
    result = []
    for doc, score in ranked[:top_k]:
        doc.metadata["rerank_score"] = round(float(score), 4)
        result.append(doc)
    return result
