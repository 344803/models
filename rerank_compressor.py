"""
Cross-Encoder 重排模块。

把 BGE-reranker-base 的重排逻辑封装成一个简单函数 rerank_docs，
直接对 LangChain Document 列表做精排，不依赖 ContextualCompressionRetriever。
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
    """
    对 Document 列表做 Cross-Encoder 精排，返回 top_k 个最相关的。
    """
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
