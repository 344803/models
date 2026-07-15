"""
评估脚本（evaluate.py）。

三维评估体系，与之前手写版 evaluate.py 逻辑完全一致，
但底层全部走 LangChain 组件（HybridRetriever + ReRankCompressor + Agent循环 + LCEL生成链）。

三个指标：
  1. 检索命中率   —— 单篇来源题，重排后 Top-K 里是否命中标准来源论文
  2. 拒答准确率   —— 应拒答题，系统是否老实说"查不到"而不是编造
  3. 生成质量分   —— 全部问答对，LLM-as-judge 打分（1-5分）

运行方式：
    python evaluate.py
"""
import json
from typing import List, Dict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import EVAL_QA_PATH, TOP_K_RETRIEVE, TOP_K_RERANK
from zhipu_llm import get_llm
from agent_loop import agentic_retrieve
from main import build_chain, get_session

REFUSAL_KEYWORDS = [
    "无法确定", "未提及", "没有提到", "未检索到", "无法回答",
    "没有相关", "未涉及", "无法从", "资料不足", "未查询到", "没有找到",
]

JUDGE_PROMPT = ChatPromptTemplate.from_template("""你是一个严格的答案评审员。
对比【标准答案】和【模型生成答案】，打分1-5分（5=完全正确且完整，1=错误或不相关）。
只输出一个数字，不要输出其他任何内容。

【标准答案】
{reference}

【模型生成答案】
{generated}""")


def load_qa_pairs() -> List[Dict]:
    if not EVAL_QA_PATH.exists():
        raise FileNotFoundError(f"评估数据集不存在: {EVAL_QA_PATH}")
    pairs = []
    with open(EVAL_QA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


def categorize(pairs: List[Dict]) -> Dict[str, List[Dict]]:
    single, multi, none_list = [], [], []
    for qa in pairs:
        src = qa["expected_source"]
        if src == "MULTI":
            multi.append(qa)
        elif src == "NONE":
            none_list.append(qa)
        else:
            single.append(qa)
    return {"single": single, "multi": multi, "none": none_list}


def eval_hit_rate(single_qa: List[Dict]) -> float:
    """检索命中率：Agent检索循环后，Top-K 里是否命中标准来源。"""
    if not single_qa:
        return 0.0
    hit = 0
    for i, qa in enumerate(single_qa, 1):
        print(f"  检索命中率进度: {i}/{len(single_qa)}", end="\r")
        docs, _ = agentic_retrieve(
            question=qa["question"],
            initial_queries=[qa["question"]],
            retrieve_k=TOP_K_RETRIEVE,
            rerank_k=TOP_K_RERANK,
            max_iterations=2,
            verbose=False,
        )
        sources = [d.metadata.get("source", "") for d in docs]
        if qa["expected_source"] in sources:
            hit += 1
    print()
    return hit / len(single_qa)


def _generate(question: str) -> str:
    """用完整 LangChain 链生成答案（每次清空历史，保证各题独立）。"""
    get_session("eval_tmp").clear()
    chain = build_chain(session_id="eval_tmp")
    try:
        return chain.invoke(
            {"question": question},
            config={"configurable": {"session_id": "eval_tmp"}},
        )
    except Exception as e:
        print(f"  [生成失败] {e}")
        return ""


def eval_abstention(none_qa: List[Dict]) -> float:
    """拒答准确率：应拒答题时系统是否老实说查不到。"""
    if not none_qa:
        return 0.0
    correct = 0
    for qa in none_qa:
        answer = _generate(qa["question"])
        if any(kw in answer for kw in REFUSAL_KEYWORDS):
            correct += 1
        else:
            print(f"  [疑似编造] {qa['question'][:40]}...")
    return correct / len(none_qa)


def eval_quality(pairs: List[Dict]) -> float:
    """生成质量分（LLM-as-judge，1-5分）。"""
    if not pairs:
        return 0.0
    llm = get_llm(temperature=0.0)
    judge_chain = JUDGE_PROMPT | llm | StrOutputParser()
    scores = []
    for i, qa in enumerate(pairs, 1):
        print(f"  生成质量进度: {i}/{len(pairs)}", end="\r")
        generated = _generate(qa["question"])
        try:
            score_text = judge_chain.invoke({
                "reference": qa["reference_answer"],
                "generated": generated,
            }).strip()
            scores.append(float(score_text[0]))
        except Exception:
            scores.append(0.0)
    print()
    return sum(scores) / len(scores)


def main():
    pairs   = load_qa_pairs()
    grouped = categorize(pairs)

    print(f"评估集: {len(pairs)} 条（单篇:{len(grouped['single'])} "
          f"跨文档:{len(grouped['multi'])} 拒答:{len(grouped['none'])})\n")

    print("=" * 50)
    print("1. 检索命中率（单篇来源题）")
    print("=" * 50)
    hit_rate = eval_hit_rate(grouped["single"])
    print(f"检索命中率 @ Top{TOP_K_RERANK}: {hit_rate:.2%}\n")

    print("=" * 50)
    print("2. 拒答准确率（应拒答题）")
    print("=" * 50)
    abstention = eval_abstention(grouped["none"])
    print(f"拒答准确率: {abstention:.2%}\n")

    print("=" * 50)
    print("3. 生成质量分（全部问答对，LLM-as-judge）")
    print("=" * 50)
    quality = eval_quality(pairs)
    print(f"平均生成质量分: {quality:.2f} / 5.0\n")

    print("=" * 50)
    print("评估汇总")
    print("=" * 50)
    print(f"检索命中率:   {hit_rate:.2%}")
    print(f"拒答准确率:   {abstention:.2%}")
    print(f"生成质量分:   {quality:.2f} / 5.0")


if __name__ == "__main__":
    main()
