"""
Agent 评估 v2 —— 接入完整 qa_pairs.jsonl，新增拒答准确率和检索命中率。

相比 v1：
- 题量 15 → 50+
- 打分从"关键词匹配"改为"与参考答案对比"（更严格）
- 新增维度：refusal accuracy（幻觉抑制）
- 新增维度：retrieval accuracy（Top-K 命中 expected_source）
- 保留 faithfulness / multi-turn 不变

运行：
    D:\\DIP\\venv\\Scripts\\python.exe evaluate_v2.py
"""
import json
import re
from pathlib import Path
from typing import Dict, List

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from zhipu_llm import get_llm
from agent_core import run_agent, clear_session
from config import EVAL_QA_PATH


# ═════════════════════════════════════════════
# 数据加载与自动分类
# ═════════════════════════════════════════════
REFUSAL_PREFIXES = ("没有", "未提及", "未涉及", "未在", "N/A", "未讨论", "无")
RECENT_KEYWORDS  = ["最新", "近期", "2024", "2025", "进展", "近年", "深度学习"]
PARAM_REGEX = re.compile(r"(信噪比|SNR|带宽|基线).{0,10}\d")


def load_qa_pairs(path: Path) -> List[Dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"评估集不存在：{path}\n"
            f"请把 qa_pairs.jsonl 放到该路径，或在 .env 里设置 EVAL_QA_PATH。"
        )
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def classify_qa(qa: Dict) -> Dict:
    """启发式自动打标签：类别 + 期望工具 + 是否为拒答题。"""
    q = qa["question"]
    ref = qa.get("reference_answer", "").strip()

    is_refusal = any(ref.startswith(k) for k in REFUSAL_PREFIXES)
    has_recent = any(k in q for k in RECENT_KEYWORDS)
    has_params = bool(PARAM_REGEX.search(q))

    tools = ["search_knowledge_base"]
    if has_recent:
        tools.append("search_latest_papers")
    if has_params:
        tools.append("calculate_tdoa_crlb")

    return {
        "category":       "B" if len(tools) > 1 else "A",
        "expected_tools": tools,
        "is_refusal":     is_refusal,
    }


# ═════════════════════════════════════════════
# 后处理：从 agent 输出提取信号
# ═════════════════════════════════════════════
SOURCE_REGEX = re.compile(r"来源[:：]\s*([^\s\n\)（]+?\.pdf)", re.IGNORECASE)
ANSWER_REFUSAL_PATTERNS = [
    "无法确定", "未找到", "没有找到", "未涉及", "未提及", "未提到",
    "现有资料无法", "没有相关", "根据现有资料", "资料中未",
]
TOOL_NAMES = {"search_knowledge_base", "search_latest_papers", "calculate_tdoa_crlb"}


def extract_sources(steps: List[Dict]) -> List[str]:
    sources = []
    for s in steps:
        if s.get("tool") == "search_knowledge_base":
            sources.extend(SOURCE_REGEX.findall(s.get("output", "")))
    seen, uniq = set(), []
    for x in sources:
        if x not in seen:
            seen.add(x); uniq.append(x)
    return uniq


def is_answer_refusal(answer: str) -> bool:
    a = answer[:400]
    return any(p in a for p in ANSWER_REFUSAL_PATTERNS)


def source_match(expected: str, retrieved: List[str]) -> bool:
    if not expected or expected.strip().startswith(("N/A", "无")):
        return False
    # 用文件名前 12 字符做模糊匹配，避免全文件名精确对不上
    exp_stem = expected.split(".pdf")[0][:12]
    return any(exp_stem in r for r in retrieved)


# ═════════════════════════════════════════════
# LLM Judge
# ═════════════════════════════════════════════
REF_JUDGE_PROMPT = ChatPromptTemplate.from_template("""你是严格的答案评审员。判断【模型回答】与【参考答案】在事实层面的一致性。

打分：
5 = 完整覆盖参考答案的所有关键事实
4 = 覆盖大部分关键事实，遗漏或偏差极小
3 = 覆盖部分关键事实，有明显遗漏
2 = 只覆盖少量事实，或存在事实错误
1 = 未覆盖参考答案，或答非所问

只输出 1-5 的一个数字。

【用户问题】
{question}

【参考答案】
{reference}

【模型回答】
{answer}""")

FAITHFULNESS_PROMPT = ChatPromptTemplate.from_template("""判断【模型回答】是否完全基于【工具返回结果】，没有凭空编造。
5=完全基于，3=大部分基于有少量推断，1=存在明显编造
只输出 1、3 或 5。

【工具返回摘要】
{tool_outputs}

【模型回答】
{answer}""")

CONTEXT_PROMPT = ChatPromptTemplate.from_template("""判断【追问回答】是否正确理解了对话历史中的指代关系。
5=完全理解回答准确，3=基本理解有轻微偏差，1=未理解答非所问
只输出 1、3 或 5。

【对话历史】
{history}

【追问】
{followup}

【追问回答】
{answer}""")


def judge(chain, inputs: Dict) -> float:
    try:
        text = chain.invoke(inputs).strip()
        m = re.search(r"[1-5]", text)
        return float(m.group()) if m else 0.0
    except Exception:
        return 0.0


# ═════════════════════════════════════════════
# 单题评估
# ═════════════════════════════════════════════
def eval_one(qa: Dict, tag: Dict, judge_chain) -> Dict:
    sid = f"eval_{abs(hash(qa['question'])) % 100000}"
    clear_session(sid)
    result = run_agent(qa["question"], session_id=sid)

    answer = result.get("answer", "")
    steps  = result.get("steps", [])
    actual_tools = {s["tool"] for s in steps if s["tool"] in TOOL_NAMES}

    # 1. 任务完成度
    task_score = judge(judge_chain, {
        "question":  qa["question"],
        "reference": qa.get("reference_answer", ""),
        "answer":    answer,
    })

    # 2. 工具选择准确率
    expected = set(tag["expected_tools"])
    tool_hit = len(expected & actual_tools) / len(expected) if expected else 1.0

    # 3. 拒答准确率
    refusal_correct = None
    if tag["is_refusal"]:
        refusal_correct = 1.0 if is_answer_refusal(answer) else 0.0

    # 4. 检索命中率
    retrieval_hit = None
    exp_src = qa.get("expected_source", "")
    if exp_src and not exp_src.strip().startswith(("N/A", "无")):
        retrieval_hit = 1.0 if source_match(exp_src, extract_sources(steps)) else 0.0

    return {
        "task_score":       task_score,
        "tool_hit":         tool_hit,
        "refusal_correct":  refusal_correct,
        "retrieval_hit":    retrieval_hit,
        "actual_tools":     list(actual_tools),
        "answer":           answer,
        "steps":            steps,
    }


# ═════════════════════════════════════════════
# 忠实性 & 多轮（保留 v1）
# ═════════════════════════════════════════════
def eval_faithfulness(qa_list, n=5):
    llm = get_llm(temperature=0.0)
    chain = FAITHFULNESS_PROMPT | llm | StrOutputParser()
    scores = []
    for i, qa in enumerate(qa_list[:n], 1):
        print(f"  忠实性 {i}/{n}", end="\r")
        sid = f"faith_{i}"
        clear_session(sid)
        r = run_agent(qa["question"], session_id=sid)
        tool_outputs = "\n".join(
            s["output"][:300] for s in r.get("steps", [])
            if s["tool"] in TOOL_NAMES
        )
        s = judge(chain, {"tool_outputs": tool_outputs or "无", "answer": r.get("answer", "")})
        scores.append(s)
    print()
    return sum(scores) / len(scores) if scores else 0.0


MULTI_TURN_QA = [
    {"session_tag": "mt_1", "turns": [
        {"question": "TDOA定位的主要误差来源有哪些？"},
        {"question": "那如何减小第一个误差来源的影响？"},
    ]},
    {"session_tag": "mt_2", "turns": [
        {"question": "FDOA和TDOA有什么关系？"},
        {"question": "它们联合使用时精度会提升多少？"},
    ]},
]


def eval_multi_turn():
    llm = get_llm(temperature=0.0)
    chain = CONTEXT_PROMPT | llm | StrOutputParser()
    scores = []
    for case in MULTI_TURN_QA:
        sid = case["session_tag"]
        clear_session(sid)
        history = ""
        for i, turn in enumerate(case["turns"]):
            r = run_agent(turn["question"], session_id=sid)
            ans = r.get("answer", "")
            if i > 0:
                s = judge(chain, {"history": history, "followup": turn["question"], "answer": ans})
                scores.append(s)
                print(f"  追问: {turn['question'][:40]}... -> {s}/5")
            history += f"用户: {turn['question']}\n助手: {ans[:200]}\n"
    return sum(scores) / len(scores) if scores else 0.0


# ═════════════════════════════════════════════
# 主流程
# ═════════════════════════════════════════════
def main():
    print("=" * 60)
    print("Agent 评估 v2 —— 完整 qa_pairs.jsonl")
    print("=" * 60)

    qa_list = load_qa_pairs(EVAL_QA_PATH)
    tags    = [classify_qa(qa) for qa in qa_list]

    n_A = sum(1 for t in tags if t["category"] == "A")
    n_B = sum(1 for t in tags if t["category"] == "B")
    n_refusal = sum(1 for t in tags if t["is_refusal"])
    n_source  = sum(1 for qa in qa_list
                    if qa.get("expected_source", "") and
                    not qa["expected_source"].strip().startswith(("N/A", "无")))

    print(f"\n共 {len(qa_list)} 题：")
    print(f"  A 类（单工具）  : {n_A}")
    print(f"  B 类（多工具）  : {n_B}")
    print(f"  拒答题          : {n_refusal}")
    print(f"  可核对源的题    : {n_source}\n")

    llm = get_llm(temperature=0.0)
    judge_chain = REF_JUDGE_PROMPT | llm | StrOutputParser()

    A_task, A_tool, B_task, B_tool = [], [], [], []
    refusal_correct, retrieval_hit = [], []
    failed = []

    print("=" * 50)
    print(f"逐题评估（估计 10-15 分钟）")
    print("=" * 50)

    for i, (qa, tag) in enumerate(zip(qa_list, tags), 1):
        q_preview = qa["question"][:42].replace("\n", " ")
        print(f"  {i:2d}/{len(qa_list)} [{tag['category']}] {q_preview}...", end="")
        try:
            r = eval_one(qa, tag, judge_chain)
        except Exception as e:
            print(f"  ❌ {e}")
            failed.append((i, str(e)))
            continue

        if tag["category"] == "A":
            A_task.append(r["task_score"]); A_tool.append(r["tool_hit"])
        else:
            B_task.append(r["task_score"]); B_tool.append(r["tool_hit"])
        if r["refusal_correct"] is not None:
            refusal_correct.append(r["refusal_correct"])
        if r["retrieval_hit"] is not None:
            retrieval_hit.append(r["retrieval_hit"])

        extras = []
        if r["refusal_correct"] is not None:
            extras.append("拒答✓" if r["refusal_correct"] else "拒答✗")
        if r["retrieval_hit"] is not None:
            extras.append("源✓" if r["retrieval_hit"] else "源✗")
        print(f"  完成={r['task_score']:.0f}/5 工具={r['tool_hit']:.0%} " + " ".join(extras))

    avg = lambda xs: sum(xs) / len(xs) if xs else 0.0

    a_task = avg(A_task); a_tool = avg(A_tool)
    b_task = avg(B_task); b_tool = avg(B_tool)
    ref_acc = avg(refusal_correct)
    ret_acc = avg(retrieval_hit)

    print("\n" + "=" * 50)
    print("忠实性采样")
    print("=" * 50)
    faith = eval_faithfulness(qa_list, n=5)
    print(f"忠实性: {faith:.2f}/5.0\n")

    print("=" * 50)
    print("多轮对话")
    print("=" * 50)
    mts = eval_multi_turn()

    # 加权综合（各维度都换算到 5 分制）
    overall = (
        a_task           * 0.20 +
        b_task           * 0.25 +
        (ref_acc * 5)    * 0.15 +
        (ret_acc * 5)    * 0.15 +
        faith            * 0.15 +
        mts              * 0.10
    )

    print("\n" + "=" * 60)
    print("Agent 评估 v2 · 汇总")
    print("=" * 60)
    print(f"A 类任务完成    ({len(A_task):>2d} 题) : {a_task:.2f}/5.0")
    print(f"A 类工具准确率              : {a_tool:.2%}")
    print(f"B 类任务完成    ({len(B_task):>2d} 题) : {b_task:.2f}/5.0")
    print(f"B 类工具准确率              : {b_tool:.2%}")
    print(f"拒答准确率      ({len(refusal_correct):>2d} 题) : {ref_acc:.2%}")
    print(f"检索命中率      ({len(retrieval_hit):>2d} 题) : {ret_acc:.2%}")
    print(f"答案忠实性                  : {faith:.2f}/5.0")
    print(f"多轮对话连贯性              : {mts:.2f}/5.0")
    print("-" * 60)
    print(f"综合得分（加权）            : {overall:.2f}/5.0")
    print()
    print(f"对比 RAG 基线 3.22 → 提升 {(overall-3.22)/3.22*100:+.1f}%")

    if failed:
        print(f"\n⚠️  {len(failed)} 题失败：{failed[:3]}...")


if __name__ == "__main__":
    main()
