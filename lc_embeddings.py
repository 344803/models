"""
LangChain Embeddings 包装类，把本地 embedding 接入 LangChain 生态。
"""
from typing import List
from langchain_core.embeddings import Embeddings
import local_embedder


class LocalEmbeddings(Embeddings):

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        try:
            return local_embedder.embed_texts(texts).tolist()
        except TypeError:
            return self._one_by_one(texts)

    def _one_by_one(self, texts: List[str]) -> List[List[float]]:
        results, dim, bad = [], None, 0
        for t in texts:
            try:
                v = local_embedder.embed_query(t)
                dim = len(v)
                results.append(v.tolist())
            except Exception:
                bad += 1
                results.append(None)
        dim = dim or 512
        return [r if r is not None else [0.0] * dim for r in results]

    def embed_query(self, text: str) -> List[float]:
        return local_embedder.embed_query(text).tolist()
