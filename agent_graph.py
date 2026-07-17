"""
LangGraph 多节点 Agent（v3 核心）。

节点：planner → execute → (conditional: web_expand or generate) → generate → reflect → (conditional: END or planner)

设计要点：
1. planner 把复杂问题拆成 {tool, args} 列表，一次搞定多工具题
2. execute 按 plan 并行调用 KB / 计算工具，拿到 rerank 分数
3. 条件边：KB top1 分数 < 阈值 → 触发联网兜底（等价 fallback 策略）
4. reflect 用 LLM 自检答案对关键信息的覆盖度，不通过 → 重回 planner（最多 MAX_ITERATIONS 轮）
"""
import json
from typing import TypedDict, List, Dict, Any

from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from zhipu_llm import get_llm
from tools import kb_retrieve_with_score, search_latest_papers, calculate_tdoa_crlb
from config import RERANK_SCORE_THRESHOLD, MAX_AGENT_ITERATIONS


# ─────────────────────────────────────────────
# 状态定义
# ─────────────────────────────────────────────
class AgentState(TypedDict, total=False):
    question: str
    chat_history: List[BaseMessage]
    plan: List[Dict[str, Any]]
    kb_context: str
    kb_max_score: float
    web_context: str
    compute_context: str
    answer: str
    reflection_pass: bool
    iteration: int
    trace: List[Dict[str, Any]]


# ─────────────────────────────────────────────
# 节点 1：Planner —— 任务规划
# ─────────────────────────────────────────────
PLANNER_PROMPT = """你是任务规划器。根据用户问题，输出一个 JSON 数组，每个元素是一个子任务。

可用工具：
- "search_kb"：检索本地论文库。字段：{{"tool":"search_kb","query":"检索关键词"}}
- "search_web"：联网搜索最新进展。字段：{{"tool":"search_web","query":"检索关键词"}}
- "compute_crlb"：TDOA 精度理论下界。字段：{{"tool":"compute_crlb","snr_db":10,"bandwidth_hz":1000000,"baseline_m":10000}}

规则：
1. 简单概念题只用 search_kb
2. 复合问题拆多个子任务（例如"计算精度并解释原理"→ compute_crlb + search_kb）
3. 出现"最新/近期/进展/2024/2025"任一字样，plan 必须包含 search_web
   示例：问题="深度学习相比传统TDOA的优势？有没有2024年以后的进展？"
   输出=[{{"tool":"search_kb","query":"深度学习 TDOA 对比 优势"}},
        {{"tool":"search_web","query":"深度学习 TDOA 2024 最新"}}]
4. compute_crlb 参数从问题里抽取；抽不到就用默认值 10 / 1e6 / 10000
5. 只输出 JSON 数组，不要 markdown 代码块

问题：{question}
"""


def _strip_code_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
    return t.strip()


def planner_node(state: AgentState) -> Dict[str, Any]:
    llm = get_llm(temperature=0.0)
    raw = llm.invoke(PLANNER_PROMPT.format(question=state["question"])).content
    try:
        plan = json.loads(_strip_code_fence(raw))
        assert isinstance(plan, list) and len(plan) > 0
    except Exception:
        plan = [{"tool": "search_kb", "query": state["question"]}]

    trace = state.get("trace", []) + [{"node": "planner", "output": plan}]
    return {
        "plan": plan,
        "iteration": state.get("iteration", 0) + 1,
        "trace": trace,
        # 每轮 planner 触发时清空上一轮的证据，避免污染
        "kb_context": "",
        "web_context": "",
        "compute_context": "",
        "kb_max_score": 0.0,
    }


# ─────────────────────────────────────────────
# 节点 2：Execute —— 按 plan 跑 KB + 计算工具
# （联网搜索留到条件边后的 web_expand 节点，方便实现"分数低才联网"）
# ─────────────────────────────────────────────
def execute_node(state: AgentState) -> Dict[str, Any]:
    plan = state.get("plan", [])
    kb_queries = [p["query"] for p in plan if p.get("tool") == "search_kb"]
    compute_tasks = [p for p in plan if p.get("tool") == "compute_crlb"]

    kb_ctx, kb_score = "", 0.0
    if kb_queries:
        kb_ctx, kb_score, _ = kb_retrieve_with_score(kb_queries)

    compute_ctx = ""
    if compute_tasks:
        outs = []
        for t in compute_tasks:
            args = {k: t.get(k) for k in ("snr_db", "bandwidth_hz", "baseline_m")}
            args = {k: v for k, v in args.items() if v is not None}
            try:
                outs.append(calculate_tdoa_crlb.invoke(args))
            except Exception as e:
                outs.append(f"计算失败: {e}")
        compute_ctx = "\n\n".join(outs)

    trace = state["trace"] + [{
        "node": "execute",
        "output": f"kb_hits={bool(kb_ctx)}, kb_max_score={kb_score:.3f}, compute={bool(compute_ctx)}",
    }]
    return {"kb_context": kb_ctx, "kb_max_score": kb_score,
            "compute_context": compute_ctx, "trace": trace}


# ─────────────────────────────────────────────
# 条件边：是否需要联网兜底
# ─────────────────────────────────────────────
def route_after_execute(state: AgentState) -> str:
    plan = state.get("plan", [])
    web_planned = any(p.get("tool") == "search_web" for p in plan)
    kb_weak = state.get("kb_max_score", 0.0) < RERANK_SCORE_THRESHOLD and any(
        p.get("tool") == "search_kb" for p in plan
    )
    if web_planned or kb_weak:
        return "web_expand"
    return "generate"


# ─────────────────────────────────────────────
# 节点 3：Web Expand —— 联网兜底
# ─────────────────────────────────────────────
def web_expand_node(state: AgentState) -> Dict[str, Any]:
    plan = state.get("plan", [])
    web_queries = [p["query"] for p in plan if p.get("tool") == "search_web"]
    # 如果是"KB 分数不够"触发的兜底，plan 里没写 web，用原问题兜底
    if not web_queries:
        web_queries = [state["question"]]

    outs = []
    for q in web_queries:
        try:
            outs.append(search_latest_papers.invoke({"query": q}))
        except Exception as e:
            outs.append(f"联网失败: {e}")
    web_ctx = "\n\n".join(outs)

    reason = "plan要求" if any(p.get("tool") == "search_web" for p in plan) else "KB分数低于阈值"
    trace = state["trace"] + [{"node": "web_expand", "output": f"触发原因:{reason}"}]
    return {"web_context": web_ctx, "trace": trace}


# ─────────────────────────────────────────────
# 节点 4：Generate —— 汇总证据出答案
# ─────────────────────────────────────────────
GENERATE_SYSTEM = """你是辐射源定位领域的科研助理。基于给定的证据回答用户问题。
要求：
1. 分点回答，层次清晰
2. 结论后标注来源，格式 [来源:文件名-第X页]，联网证据标 [来源:联网]
3. 证据不足时明确说"根据现有资料无法确定"，不要编造
4. 计算题必须引用给出的数值结果
5. 严禁引入证据中未出现的具体数字、年份、人名、机构名、算法名。如果证据没提到，就不要说
6. 严禁使用"通常""一般来说""据研究表明"这类无出处的泛化表达来包装观点"""


def generate_node(state: AgentState) -> Dict[str, Any]:
    llm = get_llm(temperature=0.2)
    evidence_parts = []
    if state.get("kb_context"):
        evidence_parts.append("【知识库证据】\n" + state["kb_context"])
    if state.get("web_context"):
        evidence_parts.append("【联网证据】\n" + state["web_context"])
    if state.get("compute_context"):
        evidence_parts.append("【计算结果】\n" + state["compute_context"])
    evidence = "\n\n".join(evidence_parts) or "（无外部证据）"

    messages: List[BaseMessage] = [SystemMessage(content=GENERATE_SYSTEM)]
    messages.extend(state.get("chat_history", []))
    messages.append(HumanMessage(
        content=f"用户问题：{state['question']}\n\n{evidence}"
    ))
    resp = llm.invoke(messages)
    answer = resp.content

    trace = state["trace"] + [{"node": "generate", "output": f"answer_len={len(answer)}"}]
    return {"answer": answer, "trace": trace}


# ─────────────────────────────────────────────
# 节点 5：Reflect —— 自检
# ─────────────────────────────────────────────
REFLECT_PROMPT = """你是严格的答案评审员。判断【回答】是否充分解答了【用户问题】。

判断标准：
- 用户问题的所有分句是否都被回答？
- 是否有明显信息缺口？
- 是否存在明显超出证据范围的编造？

只输出一行：PASS 或 RETRY，后面可以附一句简短原因。

【用户问题】
{question}

【可用证据摘要】
{evidence_short}

【回答】
{answer}
"""


def reflect_node(state: AgentState) -> Dict[str, Any]:
    # 硬上限保险
    if state.get("iteration", 0) >= MAX_AGENT_ITERATIONS:
        trace = state["trace"] + [{"node": "reflect", "output": "达到最大轮次，强制通过"}]
        return {"reflection_pass": True, "trace": trace}

    llm = get_llm(temperature=0.0)
    evidence_short = "\n".join(filter(None, [
        (state.get("kb_context") or "")[:400],
        (state.get("web_context") or "")[:400],
        state.get("compute_context") or "",
    ])) or "无"

    verdict = llm.invoke(REFLECT_PROMPT.format(
        question=state["question"],
        evidence_short=evidence_short,
        answer=state.get("answer", ""),
    )).content.strip()

    passed = verdict.upper().startswith("PASS")
    trace = state["trace"] + [{"node": "reflect", "output": verdict[:120]}]
    return {"reflection_pass": passed, "trace": trace}


def route_after_reflect(state: AgentState) -> str:
    if state.get("reflection_pass"):
        return END
    if state.get("iteration", 0) >= MAX_AGENT_ITERATIONS:
        return END
    return "planner"


# ─────────────────────────────────────────────
# 组图 + 编译
# ─────────────────────────────────────────────
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("planner", planner_node)
    g.add_node("execute", execute_node)
    g.add_node("web_expand", web_expand_node)
    g.add_node("generate", generate_node)
    g.add_node("reflect", reflect_node)

    g.set_entry_point("planner")
    g.add_edge("planner", "execute")
    g.add_conditional_edges("execute", route_after_execute, {
        "web_expand": "web_expand",
        "generate": "generate",
    })
    g.add_edge("web_expand", "generate")
    g.add_edge("generate", "reflect")
    g.add_conditional_edges("reflect", route_after_reflect, {
        "planner": "planner",
        END: END,
    })
    return g.compile()


_APP = None


def get_app():
    global _APP
    if _APP is None:
        _APP = build_graph()
    return _APP
