"""
BM25 关键词索引模块。
jieba 分词 + BM25Okapi，弥补向量检索对专业术语缩写（TDOA/FDOA/CRLB等）召回不足的问题。
"""
import pickle
from typing import List, Tuple
import jieba
from rank_bm25 import BM25Okapi

from config import BM25_INDEX_PATH

_bm25 = None


def _tokenize(text: str) -> List[str]:
    return [t.strip() for t in jieba.lcut(text) if t.strip()]


def build_and_save(texts: List[str]):
    bm25 = BM25Okapi([_tokenize(t) for t in texts])
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25, f)
    print(f"BM25 索引已保存: {BM25_INDEX_PATH}")


def load() -> BM25Okapi:
    global _bm25
    if _bm25 is None:
        if not BM25_INDEX_PATH.exists():
            raise FileNotFoundError("BM25 索引不存在，请先运行 build_index.py")
        with open(BM25_INDEX_PATH, "rb") as f:
            _bm25 = pickle.load(f)
    return _bm25


def search(query: str, top_k: int) -> List[Tuple[int, float]]:
    bm25 = load()
    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [(idx, float(score)) for idx, score in ranked if score > 0]
