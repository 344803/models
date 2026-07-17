"""
Agent 专项评估脚本。

不同于RAG评估（检索命中率、拒答准确率），
这套评估专门针对Agent系统的核心能力设计：

  1. 任务完成率     -- 问题有没有被真正解答（LLM-as-judge）
  2. 工具选择准确率 -- 该用哪个工具用了没有
  3. 答案忠实性     -- 答案有没有超出工具返回的内容（是否幻觉）
  4. 多轮对话连贯性 -- 追问时有没有理解上下文

评估集覆盖三类场景：
  A. 单工具题：只需调用知识库检索
  B. 多工具题：需要组合调用（检索+计算，或检索+联网）
  C. 多轮对话题：主问题+追问，测试上下文理解

运行方式：
    D:/DIP/venv/Scripts/python.exe evaluate.py
"""
import json
from typing import List, Dict, Tuple

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from zhipu_llm import get_llm
from agent_core import run_agent, clear_session

# ─────────────────────────────────────────────────────
# 评估数据集（专为Agent设计）
# ─────────────────────────────────────────────────────

SINGLE_TOOL_QA = [
    {
        "question": "TDOA定位的基本原理是什么？",
        "expected_tools": ["search_knowledge_base"],
        "key_points": ["时间差", "双曲线", "多站"],
    },
    {
        "question": "MUSIC算法在DOA估计中的作用是什么？",
        "expected_tools": ["search_knowledge_base"],
        "key_points": ["超分辨率", "特征分解", "噪声子空间"],
    },
    {
        "question": "无源定位和有源定位的区别是什么？",
        "expected_tools": ["search_knowledge_base"],
        "key_points": ["不主动发射", "隐蔽性", "被动接收"],
    },
    {
        "question": "AOA定位方法有什么局限性？",
        "expected_tools": ["search_knowledge_base"],
        "key_points": ["多径", "精度", "几何"],
    },
    {
        "question": "FDOA是什么，它在定位中起什么作用？",
        "expected_tools": ["search_knowledge_base"],
        "key_points": ["频率差", "多普勒", "运动"],
    },
]

MULTI_TOOL_QA = [
    {
        "question": "信噪比15dB、带宽500kHz、基线20km的条件下，TDOA定位理论精度是多少？请同时说明TDOA的基本原理。",
        "expected_tools": ["search_knowledge_base", "calculate_tdoa_crlb"],
        "key_points": ["CRLB", "原理", "数值结果"],
    },
    {
        "question": "深度学习方法相比传统TDOA在辐射源定位上有什么优势？有没有2024年以后的最新进展？",
        "expected_tools": ["search_knowledge_base", "search_latest_papers"],
        "key_points": ["深度学习", "传统方法", "最新"],
    },
    {
        "question": "计算信噪比5dB、带宽200kHz、基线5km时的TDOA定位误差，并解释为什么低信噪比会影响定位精度。",
        "expected_tools": ["calculate_tdoa_crlb", "search_knowledge_base"],
        "key_points": ["计算结果", "信噪比影响", "原理解释"],
    },
]

MULTI_TURN_QA = [
    {
        "turns": [
            {
                "question": "TDOA定位的主要误差来源有哪些？",
                "expected_tools": ["search_knowledge_base"],
                "key_points": ["时钟同步", "多径", "信噪比"],
            },
            {
                "question": "那如何减小第一个误差来源的影响？",
                "expected_tools": ["search_knowledge_base"],
                "key_points": ["时钟同步", "GPS", "原子钟"],
            },
        ],
        "session_tag": "multi_turn_1",
    },
    {
        "turns": [
            {
                "question": "FDOA和TDOA有什么关系？",
                "expected_tools": ["search_knowledge_base"],
                "key_points": ["时间差", "频率差", "联合"],
            },
            {
                "question": "它们联合使用时精度会提升多少？",
                "expected_tools": ["search_knowledge_base"],
                "key_points": ["联合定位", "精度提升", "互补"],
            },
        ],
        "session_tag": "multi_turn_2",
    },
]

# ─────────────────────────────────────────────────────
# LLM评判器
# ─────────────────────────────────────────────────────

TASK_COMPLETE_PROMPT = ChatPromptTemplate.from_template("""你是一个严格的答案评审员。
判断【模型回答】是否真正解答了【用户问题】，并包含关键点中的大部分。

打分：5=完全解答关键点覆盖完整，4=基本解答，3=部分解答，2=解答不足，1=未解答或答非所问
只输出一个1-5的数字。

【用户问题】{question}
【关键点】{key_points}
【模型回答】{answer}""")

FAITHFULNESS_PROMPT = ChatPromptTemplate.from_template("""判断【模型回答】是否完全基于【工具返回结果】，没有凭空编造。
5=完全基于工具结果无编造，3=大部分基于工具结果有少量推断，1=存在明显编造
只输出1、3或5。

【工具返回结果摘要】{tool_outputs}
【模型回答】{answer}""")

CONTEXT_PROMPT = ChatPromptTemplate.from_template("""判断【追问回答】是否正确理解了对话历史中的指代关系。
5=完全理解指代回答准确，3=基本理解有轻微偏差，1=未理解指代答非所问
只输出1、3或5。

【对话历史】{history}
【追问】{followup}
【追问回答】{answer}""")


def _judge(chain, inputs: dict) -> float:
    try:
        text = chain.invoke(inputs).strip()
        return float(text[0])
    except Exception:
        return 0.0


# ─────────────────────────────────────────────────────
# 评估函数
# ─────────────────────────────────────────────────────

def eval_task_and_tool(qa_list: List[Dict], label: str) -> Tuple[float, float]:
    """任务完成率 + 工具选择准确率。"""
    llm = get_llm(temperature=0.0)
    chain = TASK_COMPLETE_PROMPT | llm | StrOutputParser()
    complete_scores, tool_hits = [], []

    for i, qa in enumerate(qa_list, 1):
        print(f"  [{label}] {i}/{len(qa_list)}", end="\r")
        clear_session("eval_task")
        result = run_agent(qa["question"], session_id="eval_task")
        answer = result.get("answer", "")
        actual_tools = [s["tool"] for s in result.get("steps", [])]

        score = _judge(chain, {
            "question":   qa["question"],
            "key_points": ", ".join(qa.get("key_points", [])),
            "answer":     answer,
        })
        complete_scores.append(score)

        expected = set(qa.get("expected_tools", []))
        actual   = set(actual_tools)
        hit = len(expected & actual) / len(expected) if expected else 1.0
        tool_hits.append(hit)

        print(f"\n  Q: {qa['question'][:45]}...")
        print(f"     调用: {actual_tools} | 期望: {list(expected)}")
        print(f"     任务完成: {score}/5 | 工具准确: {hit:.0%}")

    avg_c = sum(complete_scores) / len(complete_scores) if complete_scores else 0
    avg_t = sum(tool_hits) / len(tool_hits) if tool_hits else 0
    return avg_c, avg_t


def eval_faithfulness(qa_list: List[Dict]) -> float:
    """答案忠实性（前5题采样）。"""
    llm = get_llm(temperature=0.0)
    chain = FAITHFULNESS_PROMPT | llm | StrOutputParser()
    scores = []

    for i, qa in enumerate(qa_list[:5], 1):
        print(f"  忠实性 {i}/5", end="\r")
        clear_session("eval_faith")
        result = run_agent(qa["question"], session_id="eval_faith")
        steps  = result.get("steps", [])
        tool_outputs = "\n".join([s["output"][:200] for s in steps]) or "无工具调用"
        score = _judge(chain, {
            "tool_outputs": tool_outputs,
            "answer": result.get("answer", ""),
        })
        scores.append(score)

    print()
    return sum(scores) / len(scores) if scores else 0.0


def eval_multi_turn(cases: List[Dict]) -> float:
    """多轮对话连贯性。"""
    llm = get_llm(temperature=0.0)
    chain = CONTEXT_PROMPT | llm | StrOutputParser()
    scores = []

    for case in cases:
        session_id = case["session_tag"]
        clear_session(session_id)
        history_text = ""

        for t_idx, turn in enumerate(case["turns"]):
            result = run_agent(turn["question"], session_id=session_id)
            answer = result.get("answer", "")

            if t_idx > 0:
                score = _judge(chain, {
                    "history":  history_text,
                    "followup": turn["question"],
                    "answer":   answer,
                })
                scores.append(score)
                print(f"  追问: {turn['question'][:40]}... -> {score}/5")

            history_text += f"用户: {turn['question']}\n助手: {answer[:200]}\n"

    return sum(scores) / len(scores) if scores else 0.0


# ─────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Agent 专项评估")
    print("=" * 60 + "\n")

    print("=" * 50)
    print("1. A类单工具题（5题）")
    print("=" * 50)
    sc, st = eval_task_and_tool(SINGLE_TOOL_QA, "A类")
    print(f"\nA类任务完成分: {sc:.2f}/5.0 | 工具准确率: {st:.2%}\n")

    print("=" * 50)
    print("2. B类多工具题（3题）")
    print("=" * 50)
    mc, mt = eval_task_and_tool(MULTI_TOOL_QA, "B类")
    print(f"\nB类任务完成分: {mc:.2f}/5.0 | 工具准确率: {mt:.2%}\n")

    print("=" * 50)
    print("3. 答案忠实性（前5题采样）")
    print("=" * 50)
    faith = eval_faithfulness(SINGLE_TOOL_QA)
    print(f"答案忠实性: {faith:.2f}/5.0\n")

    print("=" * 50)
    print("4. 多轮对话连贯性（2组追问）")
    print("=" * 50)
    mts = eval_multi_turn(MULTI_TURN_QA)
    print(f"多轮对话连贯性: {mts:.2f}/5.0\n")

    overall = sc * 0.30 + mc * 0.30 + faith * 0.20 + mts * 0.20

    print("=" * 60)
    print("Agent 评估汇总")
    print("=" * 60)
    print(f"A类单工具任务完成:  {sc:.2f}/5.0")
    print(f"A类工具选择准确率:  {st:.2%}")
    print(f"B类多工具任务完成:  {mc:.2f}/5.0")
    print(f"B类工具选择准确率:  {mt:.2%}")
    print(f"答案忠实性:         {faith:.2f}/5.0")
    print(f"多轮对话连贯性:     {mts:.2f}/5.0")
    print(f"综合得分（加权）:    {overall:.2f}/5.0")
    print()
    print("对比参考：RAG基础版生成质量分 3.22/5.0")
    if overall > 3.22:
        print(f"Agent版综合得分比RAG基础版提升 {(overall-3.22)/3.22*100:.1f}%")
    else:
        print("Agent版综合得分与RAG基础版持平或略低")


if __name__ == "__main__":
    main()
