"""
智谱 API 适配器。

LLM 部分：智谱 API 兼容 OpenAI 协议，直接用 ChatOpenAI 换 base_url 即可，
不需要自己实现鉴权，也不会触发 cryptography/pyjwt 的 DLL 问题。

用的是免费模型 glm-4-flash，聊天生成/查询改写/Agent自评都不产生费用。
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
