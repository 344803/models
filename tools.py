"""
Agent 工具箱。
三个 @tool 工具：知识库检索、联网搜索、CRLB计算（v2 起沿用至今，供 evaluate.py 与旧接口调用）。
外加一个 v3 图节点专用的 kb_retrieve_with_score（返回分数，供条件边路由判断）。
"""
import math
from langchain_core.tools import tool
from hybrid_retriever import HybridRetriever
from rerank_compressor import rerank_docs


@tool
def search_knowledge_base(query: str) -> str:
    """
    从辐射源定位领域的专业论文知识库中检索相关内容。
    适用：查询TDOA、FDOA、AOA、DOA、无源定位、测向等专业知识和算法。
    输入：检索关键词或问题。
    输出：最相关的论文片段，附带来源和页码。
    """
    retriever = HybridRetriever(queries=[query], top_k=20)
    raw_docs = retriever._get_relevant_documents(query, run_manager=None)
    top_docs = rerank_docs(query, raw_docs, top_k=5)

    if not top_docs:
        return "知识库中未找到相关内容。"

    parts = []
    for i, doc in enumerate(top_docs, 1):
        src = doc.metadata.get("source", "未知")
        page = doc.metadata.get("page", "?")
        parts.append(f"[资料{i}] 来源:{src} 第{page}页\n{doc.page_content}")
    return "\n\n".join(parts)


@tool
def search_latest_papers(query: str) -> str:
    """
    在互联网上搜索辐射源定位领域的最新论文和研究进展。
    适用：知识库内容不够新、需要了解2024年以后最新方法时使用。
    输入：搜索关键词，建议加年份，如"TDOA定位 2024"。
    输出：搜索到的相关网页摘要。
    """
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        search = DuckDuckGoSearchRun()
        result = search.run(query)
        return f"联网搜索结果：\n{result}"
    except Exception as e:
        return f"联网搜索失败: {e}"


@tool
def calculate_tdoa_crlb(snr_db: float, bandwidth_hz: float, baseline_m: float) -> str:
    """
    计算TDOA定位方法的理论精度下界（CRLB，克拉美-罗下界）。
    适用：用户询问TDOA定位精度、误差下界时使用。
    输入参数：
        snr_db: 信噪比（dB），如10表示10dB
        bandwidth_hz: 信号带宽（Hz），如1000000表示1MHz
        baseline_m: 基线长度（米），如10000表示10km
    输出：时间估计精度和对应的定位误差下界。
    """
    snr_linear = 10 ** (snr_db / 10)
    sigma_t = 1.0 / (2 * math.pi * bandwidth_hz * math.sqrt(snr_linear))
    c = 3e8
    sigma_d = sigma_t * c
    position_error = sigma_d * math.sqrt(2) / 2

    return (
        f"TDOA定位精度计算结果：\n"
        f"  输入：SNR={snr_db}dB，带宽={bandwidth_hz/1e6:.1f}MHz，基线={baseline_m/1000:.1f}km\n"
        f"  时间估计精度（CRLB）：{sigma_t*1e9:.4f} ns\n"
        f"  距离误差：{sigma_d:.4f} 米\n"
        f"  定位误差下界：约 {position_error:.2f} 米\n"
        f"  注：实际误差受目标位置和站点几何影响，此为理论最优值。"
    )


def kb_retrieve_with_score(queries, top_k_rerank=5):
    """
    v3 图节点专用：返回 (拼接后的上下文文本, top1 rerank 分数, 命中文档数)。
    与 @tool 版本相比多返回分数，供 route_after_execute 条件边判断是否需要联网兜底。
    """
    if isinstance(queries, str):
        queries = [queries]
    retriever = HybridRetriever(queries=queries, top_k=20)
    raw_docs = retriever._get_relevant_documents(queries[0], run_manager=None)
    top_docs = rerank_docs(queries[0], raw_docs, top_k=top_k_rerank)

    if not top_docs:
        return "知识库中未找到相关内容。", 0.0, 0

    max_score = 0.0
    parts = []
    for i, doc in enumerate(top_docs, 1):
        s = float(doc.metadata.get("rerank_score", 0.0))
        max_score = max(max_score, s)
        src = doc.metadata.get("source", "未知")
        page = doc.metadata.get("page", "?")
        parts.append(f"[资料{i}] 来源:{src} 第{page}页 (rerank={s:.3f})\n{doc.page_content}")
    return "\n\n".join(parts), max_score, len(top_docs)


# 所有 @tool 工具列表，兼容旧接口 / evaluate.py 使用
ALL_TOOLS = [
    search_knowledge_base,
    search_latest_papers,
    calculate_tdoa_crlb,
]
