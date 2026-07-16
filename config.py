"""
全局配置文件。
注意：索引文件复用 D:/DIP/1demo/data/index/ 里已经建好的，不需要重新建。
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── 路径配置 ──
PDF_SOURCE_DIR  = Path(r"C:\Users\86134\Desktop\无源定位")
PROJECT_ROOT    = Path(r"D:\DIP\1demo\11demo")

# 复用已有索引，不重新建
INDEX_DIR       = Path(r"D:\DIP\1demo\data\index")
FAISS_INDEX_DIR = INDEX_DIR / "faiss_store"
BM25_INDEX_PATH = INDEX_DIR / "bm25.pkl"
EVAL_QA_PATH    = Path(r"D:\DIP\1demo\data\eval\qa_pairs.jsonl")

# ── 智谱 API ──
ZHIPUAI_API_KEY  = os.getenv("ZHIPUAI_API_KEY", "")
ZHIPU_CHAT_MODEL = os.getenv("ZHIPU_CHAT_MODEL", "glm-4.7")

# ── 本地模型 ──
LOCAL_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
RERANKER_MODEL_NAME   = "BAAI/bge-reranker-base"

# ── 检索参数 ──
TOP_K_RETRIEVE   = 20
TOP_K_RERANK     = 5
EMBEDDING_BATCH_SIZE = 32
