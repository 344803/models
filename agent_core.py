"""
Agent 核心模块（适配 langchain 1.3.x）。

langchain 1.3.x 重构后不再有 create_openai_tools_agent 和 AgentExecutor，
改用 llm.bind_tools() + LCEL 手动实现工具调用循环。

流程：
  用户输入 → LLM决定调用哪些工具 → 执行工具 → 把结果喂回LLM → 生成最终答案
"""
import json
from typing import Dict, List, Any

from langchain_core.messages import (
    HumanMessage, AIMessage, ToolMessage, SystemMessage, BaseMessage
)
from langchain_core.chat_history import InMemoryChatMessageHistory, BaseChatMessageHistory
from langchain_core.tools import BaseTool

from zhipu_llm import get_llm
from tools import ALL_TOOLS

# 对话历史存储
_sessions: Dict[str, BaseChatMessageHistory] = {}

# 系统提示词
SYSTEM_PROMPT = """你是一名专注于辐射源定位领域的智能科研助理。

【可用工具】
1. search_knowledge_base：检索本地专业论文知识库
2. search_latest_papers：联网搜索最新研究进展  
3. calculate_tdoa_crlb：精确计算TDOA定位理论精度下界

【工作原则】
- 优先使用知识库，不够新时再联网搜索
- 涉及精度计算必须调用计算工具，不要自己估算
- 所有结论必须有来源，不能凭空编造
- 找不到答案时明确说"根据现有资料无法确定"

【回答格式】
- 分点回答，层次清晰
- 每个结论后标注来源 [来源:文件名-第X页]"""


def get_session(session_id: str) -> BaseChatMessageHistory:
    if session_id not in _sessions:
        _sessions[session_id] = InMemoryChatMessageHistory()
    return _sessions[session_id]


def clear_session(session_id: str):
    if session_id in _sessions:
        _sessions[session_id].clear()


# 把工具列表转成字典，方便按名字查找
_tool_map: Dict[str, BaseTool] = {t.name: t for t in ALL_TOOLS}


def run_agent(user_input: str, session_id: str = "default") -> Dict[str, Any]:
    """
    运行Agent，返回最终答案和中间步骤。

    返回格式：
    {
        "answer": "最终回答文字",
        "steps": [{"tool": "工具名", "input": "输入", "output": "输出"}, ...]
    }
    """
    llm = get_llm()

    # 把工具绑定到LLM，让LLM知道可以调用哪些工具
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    # 构建消息列表：系统提示 + 历史对话 + 当前输入
    history = get_session(session_id)
    messages: List[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)]
    messages.extend(history.messages)
    messages.append(HumanMessage(content=user_input))

    steps = []
    max_iterations = 5  # 最多循环5次，防止无限循环

    for i in range(max_iterations):
        # 调用LLM（带工具绑定）
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # 检查LLM是否要调用工具
        tool_calls = getattr(response, "tool_calls", []) or []

        if not tool_calls:
            # 没有工具调用，说明LLM认为可以直接回答了，结束循环
            break

        # 执行LLM要求的所有工具调用
        for tc in tool_calls:
            tool_name  = tc.get("name", "")
            tool_input = tc.get("args", {})
            tool_id    = tc.get("id", f"call_{i}")

            tool_func = _tool_map.get(tool_name)
            if tool_func is None:
                tool_output = f"错误：工具 {tool_name} 不存在"
            else:
                try:
                    # 执行工具
                    tool_output = tool_func.invoke(tool_input)
                except Exception as e:
                    tool_output = f"工具执行失败: {e}"

            # 记录步骤（用于前端展示思考过程）
            steps.append({
                "tool": tool_name,
                "input": json.dumps(tool_input, ensure_ascii=False),
                "output": str(tool_output)[:500] + "..." if len(str(tool_output)) > 500 else str(tool_output),
            })

            # 把工具结果作为 ToolMessage 加入消息列表，让LLM看到结果
            messages.append(ToolMessage(
                content=str(tool_output),
                tool_call_id=tool_id,
            ))

    # 提取最终答案（最后一条 AIMessage 的内容）
    final_answer = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            final_answer = msg.content
            break

    if not final_answer:
        final_answer = "抱歉，未能生成有效回答，请重试。"

    # 更新对话历史（只存用户输入和最终回答，不存中间工具调用消息）
    history.add_user_message(user_input)
    history.add_ai_message(final_answer)

    return {"answer": final_answer, "steps": steps}