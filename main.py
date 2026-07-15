"""
LangChain 完整功能问答系统（main.py）。

功能链路：
  查询改写 + 意图路由（single/multi）
  → Agent 检索循环（ReAct：混合检索 + 自评 + 重试）
  → Cross-Encoder 重排
  → 带溯源 Prompt → 智谱 GLM 生成
  → 多轮对话（RunnableWithMessageHistory）

运行方式：
    python main.py

对话命令：
    输入 clear  → 清空对话历史
    输入 exit   → 退出
"""
import json
from typing import List, Dict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory, BaseChatMessageHistory
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from zhipu_llm import get_llm
from agent_loop import agentic_retrieve
from config import TOP_K_RETRIEVE, TOP_K_RERANK, ZHIPUAI_API_KEY

MULTI_TOP_K_RETRIEVE = TOP_K_RETRIEVE * 2
MULTI_TOP_K_RERANK   = TOP_K_RERANK   * 2
SINGLE_MAX_ITER      = 2
MULTI_MAX_ITER       = 3

# ─────────────────── 查询改写 + 意图路由 ───────────────────

ROUTER_PROMPT = ChatPromptTemplate.from_template("""你是检索意图分析器。
判断问题类型并生成改写query。

问题类型：
  "single"：只需单篇论文即可回答的细节题
  "multi"：需综合多篇论文对比才能回答的问题

只输出如下 JSON，不要加其他内容，不要用```包裹：
{{"query_type": "single或multi", "rewritten_queries": ["改写query1", "改写query2"]}}

问题：{question}""")


def analyze_query(question: str) -> dict:
    llm = get_llm(temperature=0.0)
    chain = ROUTER_PROMPT | llm | StrOutputParser()
    try:
        raw = chain.invoke({"question": question}).strip()
        if raw.startswith("```"):
            raw = raw.strip("`").lstrip("json").strip()
        result = json.loads(raw)
        if result.get("query_type") not in ("single", "multi"):
            result["query_type"] = "single"
        return result
    except Exception:
        return {"query_type": "single", "rewritten_queries": [question]}


# ─────────────────── 多轮指代消解 ───────────────────

CONDENSE_PROMPT = ChatPromptTemplate.from_template(
    "请把【最新追问】改写成不依赖上下文、信息完整独立的问题。"
    "只输出改写后的问题。\n\n"
    "【对话历史】\n{history}\n\n【最新追问】\n{question}"
)


def condense(question: str, history_msgs) -> str:
    if not history_msgs:
        return question
    llm = get_llm(temperature=0.0)
    chain = CONDENSE_PROMPT | llm | StrOutputParser()
    history_text = "\n".join(
        f"{'用户' if isinstance(m, HumanMessage) else '助手'}: {m.content}"
        for m in history_msgs[-4:]
    )
    try:
        return chain.invoke({"history": history_text, "question": question}).strip() or question
    except Exception:
        return question


# ─────────────────── Prompt 模板 ───────────────────

SYSTEM_PROMPT = (
    "你是一名专注于无源定位/辐射源定位领域的科研助理，回答严谨、准确。\n\n"
    "【限制】必须且只能基于下方【参考资料】回答问题，严禁使用参考资料之外的知识自由发挥。"
    "如果参考资料不足以回答问题，必须明确说明'根据现有资料无法确定'，不要编造。\n\n"
    "【参考资料】\n{context}\n\n"
    "【回答要求】\n"
    "1. 分点回答，逻辑清晰；\n"
    "2. 每个关键结论后用 [来源: 文件名-第X页] 格式标注引用来源；\n"
    "3. 如不同资料间有冲突，需指出。"
)

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])


def format_docs(docs: List[Document]) -> str:
    if not docs:
        return "（未检索到相关资料）"
    parts = []
    for i, doc in enumerate(docs, 1):
        src  = doc.metadata.get("source", "未知来源")
        page = doc.metadata.get("page", "?")
        parts.append(f"[资料{i}] (来源:{src} 第{page}页)\n{doc.page_content}")
    return "\n\n".join(parts)


# ─────────────────── 对话历史管理 ───────────────────

_sessions: Dict[str, BaseChatMessageHistory] = {}


def get_session(session_id: str) -> BaseChatMessageHistory:
    if session_id not in _sessions:
        _sessions[session_id] = InMemoryChatMessageHistory()
    return _sessions[session_id]


# ─────────────────── 完整检索函数 ───────────────────

def full_retrieve(inputs: dict) -> str:
    question = inputs["question"]

    # 1. 查询改写 + 路由
    analysis = analyze_query(question)
    qtype     = analysis.get("query_type", "single")
    rewritten = analysis.get("rewritten_queries", [question])
    all_queries = list(dict.fromkeys([question] + rewritten))

    retrieve_k = MULTI_TOP_K_RETRIEVE if qtype == "multi" else TOP_K_RETRIEVE
    rerank_k   = MULTI_TOP_K_RERANK   if qtype == "multi" else TOP_K_RERANK
    max_iter   = MULTI_MAX_ITER        if qtype == "multi" else SINGLE_MAX_ITER

    print(f"  [路由] {qtype} | [改写] {rewritten}")

    # 2. Agent 检索循环
    docs, trace = agentic_retrieve(
        question=question,
        initial_queries=all_queries,
        retrieve_k=retrieve_k,
        rerank_k=rerank_k,
        max_iterations=max_iter,
        verbose=True,
    )
    return format_docs(docs)


# ─────────────────── 构建 LCEL 链 ───────────────────

def build_chain(session_id: str = "default"):
    llm = get_llm()

    chain = (
        RunnablePassthrough.assign(context=RunnableLambda(full_retrieve))
        | PROMPT
        | llm
        | StrOutputParser()
    )

    return RunnableWithMessageHistory(
        chain,
        get_session,
        input_messages_key="question",
        history_messages_key="history",
    )


# ─────────────────── 命令行入口 ───────────────────

def main():
    if not ZHIPUAI_API_KEY:
        raise ValueError("未配置 ZHIPUAI_API_KEY，请检查 .env 文件。")

    SESSION = "default"
    chain   = build_chain(session_id=SESSION)

    print("=" * 60)
    print("辐射源定位文献智能问答系统（LangChain 完整版）")
    print("功能：查询改写 + 意图路由 + 混合检索 + Agent循环 + 重排 + 多轮对话")
    print("clear=清空历史  exit=退出")
    print("=" * 60 + "\n")

    while True:
        q = input("你: ").strip()
        if not q:
            continue
        if q.lower() in ("exit", "quit", "退出"):
            break
        if q.lower() in ("clear", "清空"):
            get_session(SESSION).clear()
            print("[对话历史已清空]\n")
            continue

        # 多轮指代消解
        history = get_session(SESSION).messages
        standalone = condense(q, history)
        if standalone != q:
            print(f"  [多轮改写] {q} → {standalone}")

        try:
            answer = chain.invoke(
                {"question": standalone},
                config={"configurable": {"session_id": SESSION}},
            )
            print(f"\n回答:\n{answer}\n")
        except Exception as e:
            print(f"[错误] {e}\n")


if __name__ == "__main__":
    main()
