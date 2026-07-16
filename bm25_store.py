"""
BM25 关键词索引模块（只读，复用已有索引文件）。
"""
import pickle
from typing import List, Tuple
import jieba
from rank_bm25 import BM25Okapi
from config import BM25_INDEX_PATH

_bm25 = None


def _tokenize(text: str) -> List[str]:
    return [t.strip() for t in jieba.lcut(text) if t.strip()]


def load() -> BM25Okapi:
    global _bm25
    if _bm25 is None:
        if not BM25_INDEX_PATH.exists():
            raise FileNotFoundError(f"BM25 索引不存在: {BM25_INDEX_PATH}")
        with open(BM25_INDEX_PATH, "rb") as f:
            _bm25 = pickle.load(f)
    return _bm25


def search(query: str, top_k: int) -> List[Tuple[int, float]]:
    bm25 = load()
    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [(idx, float(score)) for idx, score in ranked if score > 0]
