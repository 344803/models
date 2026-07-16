"""
本地 Embedding 模块（复用旧版代码，含深度文本清洗）。
"""
import re
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from config import LOCAL_EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE

_model = None


def _sanitize(text: str) -> str:
    if not isinstance(text, str):
        return " "
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[\ue000-\uf8ff]", "", text)
    return text.strip() or " "


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"加载本地 Embedding 模型: {LOCAL_EMBEDDING_MODEL}")
        _model = SentenceTransformer(LOCAL_EMBEDDING_MODEL)
    return _model


def embed_texts(texts: List[str]) -> np.ndarray:
    model = _get_model()
    texts = [_sanitize(t) for t in texts]
    return model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype("float32")


def embed_query(query: str) -> np.ndarray:
    return embed_texts([query])[0]
