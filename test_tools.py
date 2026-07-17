"""
开发调试脚本：测试智谱不同模型的 bind_tools 支持情况。
非核心模块，不参与 Agent 主流程，保留用于排查模型兼容性问题。
"""
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from dotenv import load_dotenv
import os

load_dotenv()  # 自动从项目根目录查找 .env，无需写死路径


@tool
def search(query: str) -> str:
    """检索知识库"""
    return "找到了TDOA相关内容"


for model in ["glm-4.7", "glm-4.7-flash", "glm-4-flash"]:
    try:
        llm = ChatOpenAI(
            model=model,
            openai_api_key=os.getenv("ZHIPUAI_API_KEY"),
            openai_api_base="https://open.bigmodel.cn/api/paas/v4/",
        )
        llm_with_tools = llm.bind_tools([search])
        resp = llm_with_tools.invoke("请检索TDOA定位")
        print(f"模型 {model}: tool_calls={resp.tool_calls}")
    except Exception as e:
        print(f"模型 {model}: 报错 {str(e)[:80]}")
