"""
LangChain Embeddings 包装类。

把 local_embedder.py 包装成 LangChain 的 Embeddings 接口，
这样 LangChain 的 FAISS.from_documents / FAISS.load_local 就能直接用本地模型。

同时带容错逻辑：批量编码失败时自动降级为逐条处理，用零向量占位保持索引对齐，
避免个别脏chunk让整个建索引流程崩溃。
"""
from typing import List
import numpy as np
from langchain_core.embeddings import Embeddings

import local_embedder
from config import LOCAL_EMBEDDING_MODEL


class LocalEmbeddings(Embeddings):

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        try:
            return local_embedder.embed_texts(texts).tolist()
        except TypeError:
            print("[警告] 批量编码失败，降级为逐条处理...")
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
        results = [r if r is not None else [0.0] * dim for r in results]
        if bad:
            print(f"  降级完成：跳过 {bad} 条坏chunk，用零向量占位")
        return results

    def embed_query(self, text: str) -> List[float]:
        return local_embedder.embed_query(text).tolist()
