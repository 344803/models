"""Agent 入口：把请求转发到 LangGraph 状态机。老接口保留。"""
import json
from typing import Dict, List, Any
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.chat_history import InMemoryChatMessageHistory, BaseChatMessageHistory

from agent_graph import get_app

_sessions: Dict[str, BaseChatMessageHistory] = {}


def get_session(session_id: str) -> BaseChatMessageHistory:
    if session_id not in _sessions:
        _sessions[session_id] = InMemoryChatMessageHistory()
    return _sessions[session_id]


def clear_session(session_id: str):
    if session_id in _sessions:
        _sessions[session_id].clear()


def run_agent(user_input: str, session_id: str = "default") -> Dict[str, Any]:
    """兼容旧接口：{"answer": str, "steps": List[{"tool","input","output"}]}"""
    history = get_session(session_id)
    chat_history: List[BaseMessage] = list(history.messages)

    app = get_app()
    initial_state = {
        "question": user_input,
        "chat_history": chat_history,
        "trace": [],
        "iteration": 0,
    }
    final_state = app.invoke(initial_state)

    answer = final_state.get("answer", "抱歉，未生成有效回答。")

    steps: List[Dict[str, str]] = []

    # ── 1) 真实证据 steps ──
    # 供 evaluate.py 按工具名匹配（工具选择准确率），
    # 也供忠实性 judge 看到真实的检索/计算结果（而不是节点元信息）。
    if final_state.get("kb_context"):
        steps.append({
            "tool": "search_knowledge_base",
            "input": user_input,
            "output": final_state["kb_context"][:2000],
        })
    if final_state.get("web_context"):
        steps.append({
            "tool": "search_latest_papers",
            "input": user_input,
            "output": final_state["web_context"][:2000],
        })
    if final_state.get("compute_context"):
        steps.append({
            "tool": "calculate_tdoa_crlb",
            "input": user_input,
            "output": final_state["compute_context"][:2000],
        })

    # ── 2) 节点级 trace ──
    # 供前端"Agent 思考过程"面板展示。每个节点填充有意义的 input/output，
    # 而不是空字符串，否则前端框架渲染出来是空的。
    for t in final_state.get("trace", []):
        node = t.get("node", "")
        out = t.get("output", "")

        if node == "planner":
            steps.append({
                "tool": "[node]planner",
                "input": user_input,
                "output": json.dumps(out, ensure_ascii=False)[:400],
            })
        elif node == "execute":
            steps.append({
                "tool": "[node]execute",
                "input": "运行 KB 检索 / CRLB 计算工具",
                "output": str(out)[:400],
            })
        elif node == "web_expand":
            steps.append({
                "tool": "[node]web_expand",
                "input": "KB 检索分数不足，触发联网兜底",
                "output": (final_state.get("web_context") or "")[:400],
            })
        elif node == "reflect":
            steps.append({
                "tool": "[node]reflect",
                "input": "自检答案是否充分覆盖问题",
                "output": str(out)[:400],
            })

    history.add_user_message(user_input)
    history.add_ai_message(answer)
    return {"answer": answer, "steps": steps}
