"""
混合检索器（LangChain BaseRetriever 接口）。

向量检索（FAISS）+ BM25 关键词检索，用 RRF 算法融合两路排名。
"""
import pickle
from collections import defaultdict
from typing import List

from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_community.vectorstores import FAISS

from lc_embeddings import LocalEmbeddings
import bm25_store
from config import FAISS_INDEX_DIR, TOP_K_RETRIEVE

RRF_K = 60

_vectorstore = None
_chunks_for_bm25 = None


def _load_vectorstore() -> FAISS:
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = FAISS.load_local(
            str(FAISS_INDEX_DIR),
            LocalEmbeddings(),
            allow_dangerous_deserialization=True,
        )
    return _vectorstore


def _load_chunks() -> List[Document]:
    global _chunks_for_bm25
    if _chunks_for_bm25 is None:
        path = FAISS_INDEX_DIR / "chunks_for_bm25.pkl"
        with open(path, "rb") as f:
            _chunks_for_bm25 = pickle.load(f)
    return _chunks_for_bm25


class HybridRetriever(BaseRetriever):
    queries: List[str] = []
    top_k: int = TOP_K_RETRIEVE

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun = None,
    ) -> List[Document]:
        queries = self.queries if self.queries else [query]
        vs = _load_vectorstore()
        chunks = _load_chunks()

        # key -> RRF分数
        rrf_scores: dict = defaultdict(float)
        # key -> Document对象（用独立dict存，不挂在defaultdict上）
        doc_map: dict = {}

        for q in queries:
            # 向量检索
            vec_results = vs.similarity_search_with_score(q, k=self.top_k)
            for rank, (doc, _) in enumerate(vec_results):
                key = doc.page_content[:80]
                rrf_scores[key] += 1.0 / (RRF_K + rank + 1)
                if key not in doc_map:
                    doc_map[key] = doc

            # BM25 检索
            bm25_results = bm25_store.search(q, top_k=self.top_k)
            for rank, (idx, score) in enumerate(bm25_results):
                if idx < len(chunks):
                    doc = chunks[idx]
                    key = doc.page_content[:80]
                    rrf_scores[key] += 1.0 / (RRF_K + rank + 1)
                    if key not in doc_map:
                        doc_map[key] = doc

        # 按RRF分数降序排列，返回top_k个Document
        top_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)[:self.top_k]
        return [doc_map[k] for k in top_keys if k in doc_map]
