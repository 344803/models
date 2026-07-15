"""
Agent 式检索循环（ReAct 范式，不依赖 LangGraph 和 ContextualCompressionRetriever）。

检索 → 模型自评"资料够不够" → 不够则自主生成新检索方向 → 再检索 → ...
直到模型判定"够了"或达到最大轮数。
"""
import json
from typing import List, Tuple, Dict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from hybrid_retriever import HybridRetriever
from rerank_compressor import rerank_docs
from zhipu_llm import get_llm
from config import TOP_K_RETRIEVE, TOP_K_RERANK

MULTI_TOP_K_RETRIEVE = TOP_K_RETRIEVE * 2
MULTI_TOP_K_RERANK   = TOP_K_RERANK   * 2

ASSESS_PROMPT = ChatPromptTemplate.from_template("""你是一个检索质量评估器。
判断【已检索资料】是否足以回答【用户问题】。
如果不够，提出2-3个新检索query（换角度、补充专业术语缩写等）。

只输出如下 JSON，不要加任何其他内容，不要用```包裹：
{{"sufficient": true/false, "reason": "简短理由", "refined_queries": ["新query1", "新query2"]}}

【用户问题】{question}

【已检索资料摘要】{context}""")


def _brief(docs: List[Document], max_chars: int = 150) -> str:
    parts = [f"[{i+1}] {d.page_content[:max_chars]}..." for i, d in enumerate(docs[:8])]
    return "\n".join(parts)


def agentic_retrieve(
    question: str,
    initial_queries: List[str],
    retrieve_k: int = TOP_K_RETRIEVE,
    rerank_k: int = TOP_K_RERANK,
    max_iterations: int = 2,
    verbose: bool = False,
) -> Tuple[List[Document], List[Dict]]:
    """
    Agent 检索循环主函数。
    返回: (累积去重后的 Document 列表, 每轮决策记录 trace)
    """
    llm = get_llm(temperature=0.0)
    assess_chain = ASSESS_PROMPT | llm | StrOutputParser()

    accumulated: Dict[str, Document] = {}
    all_queries = list(initial_queries)
    trace = []

    for iteration in range(1, max_iterations + 1):
        # 混合检索粗筛
        retriever = HybridRetriever(queries=all_queries, top_k=retrieve_k)
        raw_docs = retriever._get_relevant_documents(question, run_manager=None)

        # Cross-Encoder精排
        docs = rerank_docs(question, raw_docs, top_k=rerank_k)

        for doc in docs:
            key = doc.page_content[:50]
            accumulated[key] = doc

        current = list(accumulated.values())

        # 自评
        try:
            raw = assess_chain.invoke({
                "question": question,
                "context": _brief(current),
            }).strip()
            if raw.startswith("```"):
                raw = raw.strip("`").lstrip("json").strip()
            assessment = json.loads(raw)
        except Exception as e:
            if verbose:
                print(f"[Agent] 自评解析失败，默认放行: {e}")
            assessment = {"sufficient": True, "reason": "解析失败，兜底", "refined_queries": []}

        trace.append({
            "iteration": iteration,
            "queries": list(all_queries),
            "num_docs": len(current),
            "sufficient": assessment.get("sufficient", True),
            "reason": assessment.get("reason", ""),
        })

        if verbose:
            print(
                f"[Agent] 第{iteration}轮 | 累积{len(current)}条 | "
                f"自评={assessment.get('sufficient')} | {assessment.get('reason','')}"
            )

        if assessment.get("sufficient", True) or iteration >= max_iterations:
            break
        all_queries = assessment.get("refined_queries") or [question]

    return list(accumulated.values()), trace
