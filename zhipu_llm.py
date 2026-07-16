"""
智谱 API 适配器（OpenAI兼容协议，免费模型）。
"""
from langchain_openai import ChatOpenAI
from config import ZHIPUAI_API_KEY, ZHIPU_CHAT_MODEL

ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"


def get_llm(temperature: float = 0.1) -> ChatOpenAI:
    if not ZHIPUAI_API_KEY:
        raise ValueError("未配置 ZHIPUAI_API_KEY，请检查 .env 文件。")
    return ChatOpenAI(
        model=ZHIPU_CHAT_MODEL,
        temperature=temperature,
        openai_api_key=ZHIPUAI_API_KEY,
        openai_api_base=ZHIPU_BASE_URL,
    )
