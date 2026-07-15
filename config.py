"""
全局配置文件。
所有模块的路径、模型名称、分块/检索参数都从这里读取。
这是以LangChain为主线的版本，只有一套索引，不再区分"手写版"和"LangChain版"。
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─────────────────── 路径配置 ───────────────────
PDF_SOURCE_DIR  = Path(r"C:\Users\86134\Desktop\无源定位")
PROJECT_ROOT    = Path(r"D:\DIP\1demo")
INDEX_DIR       = PROJECT_ROOT / "data" / "index"
FAISS_INDEX_DIR = INDEX_DIR / "faiss_store"   # LangChain FAISS 存储目录
BM25_INDEX_PATH = INDEX_DIR / "bm25.pkl"      # BM25 索引文件
EVAL_QA_PATH    = PROJECT_ROOT / "data" / "eval" / "qa_pairs.jsonl"

# ─────────────────── 智谱 API ───────────────────
ZHIPUAI_API_KEY  = os.getenv("ZHIPUAI_API_KEY", "")
ZHIPU_CHAT_MODEL = os.getenv("ZHIPU_CHAT_MODEL", "glm-4-flash")   # 免费，用于生成/改写/自评

# ─────────────────── 本地 Embedding 模型 ───────────────────
# bge-small-zh-v1.5：约95MB，中英混合语料，下载快，CPU推理速度可接受
# 如果想换回 bge-m3（效果更好但2GB+，推理慢），直接改这一行即可
LOCAL_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"

# ─────────────────── 重排模型 ───────────────────
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

# ─────────────────── 分块参数 ───────────────────
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 80

# ─────────────────── 检索参数 ───────────────────
TOP_K_RETRIEVE = 20    # 粗筛候选数
TOP_K_RERANK   = 5     # 精排保留数

# ─────────────────── Embedding 批处理 ───────────────────
EMBEDDING_BATCH_SIZE = 32

# 确保目录存在
INDEX_DIR.mkdir(parents=True, exist_ok=True)
FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
EVAL_QA_PATH.parent.mkdir(parents=True, exist_ok=True)
