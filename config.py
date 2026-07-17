"""
全局配置文件。

设计原则：
- 所有路径默认走项目内相对路径（PROJECT_ROOT/data/...），零配置可跑
- 所有敏感项（API key）与个人化路径通过 .env / 环境变量覆盖
- 不再包含任何硬编码的绝对路径或密钥
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── 项目根路径（自动定位，无需修改）──
PROJECT_ROOT = Path(__file__).resolve().parent


def _env_path(var_name: str, default: Path) -> Path:
    """从环境变量读路径，为空则用默认。支持 ~ 展开。"""
    v = os.getenv(var_name)
    return Path(v).expanduser() if v else default


# ── 数据路径（可通过 .env 覆盖）──
PDF_SOURCE_DIR  = _env_path("PDF_SOURCE_DIR",  PROJECT_ROOT / "data" / "pdfs")
INDEX_DIR       = _env_path("INDEX_DIR",       PROJECT_ROOT / "data" / "index")
FAISS_INDEX_DIR = INDEX_DIR / "faiss_store"
BM25_INDEX_PATH = INDEX_DIR / "bm25.pkl"
EVAL_QA_PATH    = _env_path("EVAL_QA_PATH",    PROJECT_ROOT / "data" / "eval" / "qa_pairs.jsonl")

# ── 智谱 API ──
ZHIPUAI_API_KEY  = os.getenv("ZHIPUAI_API_KEY", "")
ZHIPU_CHAT_MODEL = os.getenv("ZHIPU_CHAT_MODEL", "glm-4.7")

# ── 本地模型 ──
LOCAL_EMBEDDING_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
RERANKER_MODEL_NAME   = os.getenv("RERANKER_MODEL_NAME",   "BAAI/bge-reranker-base")

# ── 检索参数 ──
TOP_K_RETRIEVE       = int(os.getenv("TOP_K_RETRIEVE",       "20"))
TOP_K_RERANK         = int(os.getenv("TOP_K_RERANK",         "5"))
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

# ── Agent 图控制参数 ──
RERANK_SCORE_THRESHOLD = float(os.getenv("RERANK_SCORE_THRESHOLD", "0.3"))
MAX_AGENT_ITERATIONS   = int(os.getenv("MAX_AGENT_ITERATIONS",     "2"))
