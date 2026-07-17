# 无源定位领域 · 智能科研助理

> 面向辐射源定位（TDOA / FDOA / AOA / DOA）领域的检索增强问答系统，从**基础 RAG** 演进到**手写工具调用 Agent**，再到**基于 LangGraph 的多节点状态机 Agent**。本 README 记录三代架构的设计动机、实现方式与效果对比。

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-blue">
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-0.6-orange">
  <img alt="LangChain" src="https://img.shields.io/badge/LangChain-1.3-green">
  <img alt="LLM" src="https://img.shields.io/badge/LLM-GLM--4.7-purple">
  <img alt="Version" src="https://img.shields.io/badge/version-v3.0-red">
</p>

---

## TL;DR

- **v1 RAG 基础版**：FAISS + BM25 混合检索 + Cross-Encoder 重排，生成质量分 **3.22 / 5.0**。
- **v2 Agent 版**：`llm.bind_tools()` + 手写 for-loop 工具调用循环，引入知识库检索 / 联网搜索 / CRLB 精度计算三个工具。
- **v3 Agent 版（当前）**：迁移到 **LangGraph** 5 节点状态机（Planner / Executor / Web-Fallback / Generator / Reflector），新增任务规划、答案自检、检索质量兜底三项能力。综合分 **4.18 / 5.0**，相比 v1 提升 **+29.8%**。

---

## 版本演进

系统经历了三次架构迭代，每一版都是对上一版某个具体缺陷的回应，而不是推倒重来。

```mermaid
flowchart LR
    V1[v1 · RAG 基础版<br/>混合检索 + 生成<br/>分数: 3.22/5.0] -->|"缺少工具调用能力<br/>无法算精度、查最新论文"| V2[v2 · Agent 基础版<br/>bind_tools + for-loop<br/>3 工具循环调用]
    V2 -->|"复合问题工具调用不全<br/>无质量控制、无失败恢复"| V3[v3 · LangGraph Agent<br/>5 节点状态机<br/>分数: 4.18/5.0 · +29.8%]

    style V1 fill:#f8f9fa,stroke:#6c757d
    style V2 fill:#fff3cd,stroke:#856404
    style V3 fill:#d4edda,stroke:#155724
```

### v1 → v2：为什么加 Agent 能力

v1 是标准 RAG：检索 → 拼 prompt → 生成。局限很直接——用户问"信噪比 15dB、带宽 500kHz 下 TDOA 精度是多少"，纯 RAG 只能从文档里"找"答案，找不到就编或者拒答，**没有能力真正计算**。同理，问"2024 年最新进展"，本地知识库覆盖不到，也没有联网能力。

v2 给 LLM 绑定三个工具（`search_knowledge_base` / `search_latest_papers` / `calculate_tdoa_crlb`），用 `llm.bind_tools()` + 手写 for-loop 实现"LLM 决定调用 → 执行 → 结果喂回 → 再决定"的循环，最多 5 轮。

### v2 → v3：为什么迁移到 LangGraph

v2 跑起来之后暴露两个问题：

1. **复合问题工具调用不全**：问"计算精度 + 解释原理"这种需要两个工具的问题，LLM 经常调用一个工具就认为任务完成，循环提前退出。
2. **没有质量控制**：知识库检索不到相关内容时，系统照样会基于弱相关甚至不相关的片段生成答案，没有兜底机制；生成的答案质量参差不齐，没有自检环节。

LangChain 1.3 之后官方也不再维护 `AgentExecutor`，推荐用 LangGraph 的图结构处理这类需要显式状态和条件分支的场景。v3 把 for-loop 换成 **5 节点状态机**：

- **Planner** 节点先把问题一次性拆解成子任务列表，解决"复合问题漏调工具"
- **Reflect** 节点对生成的答案做自检，不通过则重新规划（最多 2 轮），解决"没有质量控制"
- **条件边**在检索质量（rerank 分数）不足时自动触发联网兜底，解决"弱相关也硬答"

三项能力上线后，B 类多工具题的工具调用准确率从 v2 实测的 0-67%（详见下方评估记录）提升到 **100%**。

---

## 当前架构（v3）

### Agent 状态机

```mermaid
flowchart TD
    U([User Query]) --> P[Planner<br/>任务拆解 → JSON 子任务列表]
    P --> E[Execute<br/>KB 检索 + CRLB 计算]
    E -->|rerank_score ≥ 0.3<br/>且未规划 web| G[Generate<br/>汇总证据 + 标注来源]
    E -->|rerank_score &lt; 0.3<br/>或 plan 中含 web| W[Web Fallback<br/>DuckDuckGo 搜索]
    W --> G
    G --> R{Reflect<br/>PASS / RETRY?}
    R -->|PASS| END([Answer])
    R -->|RETRY & iter &lt; 2| P
    R -->|iter ≥ 2 强制通过| END

    style P fill:#fff3cd,stroke:#856404
    style R fill:#f8d7da,stroke:#721c24
    style W fill:#d1ecf1,stroke:#0c5460
```

**为什么不用 `AgentExecutor` 或 for-loop？** for-loop 缺失显式状态和条件分支，"检索分数低就联网兜底"这类逻辑塞不进去。LangGraph 的 `add_conditional_edges` 天然承载这类路由。

### 检索管线（v1 至今未变，是三代共用的底座）

```mermaid
flowchart LR
    Q([Query]) --> F[FAISS<br/>向量召回<br/>top-20]
    Q --> B[BM25<br/>关键词召回<br/>top-20]
    F --> RRF[RRF Fusion<br/>k=60]
    B --> RRF
    RRF --> CE[BGE Cross-Encoder<br/>重排]
    CE --> R[Top-5 Docs<br/>+ rerank_score]
    R --> S{score ≥ 阈值?}

    style RRF fill:#e2e3e5,stroke:#383d41
    style CE fill:#fff3cd,stroke:#856404
```

**为什么用 RRF 而不是加权融合**：BM25 是词频分数，FAISS 是余弦相似度，量纲不同，加权前得先归一化。RRF 只看排名，`1/(k+rank)`，天然对齐两种检索器。

**Cross-Encoder 重排的价值**：向量相似度是双塔近似度量，Cross-Encoder 同时看 query 和 doc，相关性判断更准。重排后的 top1 分数被用作"检索质量指示器"，驱动 v3 的条件边。

---

## 界面演示

![agent-demo](docs/demo.png)

*左侧对话展示多工具协作的完整回答：Planner 拆解出"检索原理 + 计算精度"两个子任务，Execute 并行调用知识库检索与 CRLB 计算工具，Generate 汇总两路证据并标注来源，Reflect 自检通过后输出。右侧"Agent 思考过程"面板实时展示每个节点的输入输出。*

---

## 技术栈

| 层次 | 选型 | 备注 |
|---|---|---|
| Agent 编排 | **LangGraph 0.6** | 5 节点状态机 + 2 条件边 |
| LLM 框架 | LangChain 1.3 (core / community / openai) | |
| 大语言模型 | **智谱 GLM-4.7** | 通过 OpenAI 兼容协议接入 |
| 向量存储 | FAISS | CPU 版，本地持久化 |
| 关键词检索 | rank_bm25 + jieba | 中文分词 |
| 检索融合 | Reciprocal Rank Fusion (k=60) | 排名级融合 |
| 文本 Embedding | **BAAI/bge-small-zh-v1.5** | 512 维，本地推理 |
| 重排模型 | **BAAI/bge-reranker-base** | Cross-Encoder |
| 联网搜索 | DuckDuckGoSearchRun | Web fallback |
| 评估方法 | LLM-as-judge | 多维度加权打分 |

---

## 项目结构

```
.
├── agent_graph.py           # ★ v3 核心：LangGraph 状态机（5 节点 + 2 条件边）
├── agent_core.py             # 兼容层 run_agent(question, session_id)
├── tools.py                  # 3 个工具 + kb_retrieve_with_score
├── hybrid_retriever.py       # FAISS + BM25 + RRF（v1 起复用至今）
├── rerank_compressor.py      # BGE Cross-Encoder 重排
├── bm25_store.py              # BM25 索引封装
├── lc_embeddings.py          # LangChain Embeddings 适配
├── local_embedder.py         # sentence-transformers 封装（含深度文本清洗）
├── zhipu_llm.py               # 智谱 API 适配（OpenAI 兼容）
├── config.py                  # 全局配置，全部走 .env / 环境变量
├── evaluate.py                 # 4 维 Agent 专项评估（v2 起）
├── evaluate_v2.py             # 6 维扩展评估：接入完整 QA 集，新增拒答/检索命中率
├── requirements.txt
├── .env.example                # 环境变量模板
├── docs/
│   └── demo.png                # 界面演示截图
├── scripts/
│   └── build_index.py         # PDF → FAISS + BM25 索引构建
└── data/
    ├── pdfs/                    # 源 PDF（用户自备，.gitignore 中）
    ├── index/                   # FAISS/BM25 构建产物（用户自备，.gitignore 中）
    │   ├── faiss_store/
    │   ├── bm25.pkl
    │   └── chunks_for_bm25.pkl
    └── eval/qa_pairs.jsonl      # ★ 随仓库提交：50 题评估集，体积小、是核心方法论产出
```

---

## 三项 Agent 增强能力（v2 → v3）

| 能力 | 实现节点 | 解决的问题 |
|---|---|---|
| **任务规划** | `planner_node` | 复合问题（"计算 + 解释"）在 v2 的 for-loop 中大模型只调一个工具就停 |
| **答案自检** | `reflect_node` + `route_after_reflect` | v2 生成质量参差不齐，无内建反馈机制 |
| **检索兜底** | `route_after_execute` + `web_expand_node` | v2 本地库覆盖不到最新研究（2024+）时静默失败 |

三者共同把架构从"LLM + Tools 循环"升级为"感知—规划—行动—反思"闭环。

---

## 评估设计与结果

### 为什么不用 RAGAS

RAG 评估关心"检索命中率、拒答准确率、答案相关性"；**Agent 评估重点不同**：

- **任务完成率**：问题是否被真正解答（关键点/参考答案覆盖率）
- **工具选择准确率**：该用的工具是否被调用
- **答案忠实性**：答案是否超出工具返回的证据（幻觉检测）
- **多轮上下文理解**：追问时能否正确理解指代

### 评估集设计

项目提供两套互补的评估：

**`evaluate.py`（手工设计，15 题）**——面向 Agent 能力，题目和期望工具是手工构造的：

| 类别 | 题量 | 用途 |
|---|---|---|
| A 类 · 单工具 | 5 | 检验基础检索能力 |
| B 类 · 多工具 | 3 | 检验 Planner 的任务拆解能力 |
| 忠实性采样 | 5 | 检验幻觉抑制 |
| 多轮追问 | 2 组 | 检验上下文继承 |

**`evaluate_v2.py` + `data/eval/qa_pairs.jsonl`（50 题）**——面向检索与生成的事实准确性，每题带 `reference_answer`（可核对的具体事实）和 `expected_source`（应命中的文献），自动分类 A/B 类，并新增两个维度：

- **拒答准确率**：题目本身答案是"未提及/未涉及"（幻觉陷阱），检验模型是否会在没有证据时编造
- **检索命中率**：Top-5 检索结果是否包含 `expected_source` 指定的正确文献

打分器全部走 LLM-as-judge（temperature=0）。

### 三代结果对比

| 指标 | v1 RAG | v3 LangGraph Agent |
|---|---|---|
| 生成质量 / 综合得分 | 3.22 / 5.0 | **4.18 / 5.0** |
| A 类单工具任务完成 | — | 4.60 / 5.0 |
| A 类工具选择准确率 | — | 100% |
| B 类多工具任务完成 | — | 4.67 / 5.0 |
| B 类工具选择准确率 | — | 100% |
| 答案忠实性 | — | 3.00 / 5.0 |
| 多轮对话连贯性 | — | 4.00 / 5.0 |
| **相比 v1 提升** | baseline | **+29.8%** |

> **评估方法论迭代记录**：v3 上线初期，评估脚本沿用了 v2 时代的 `steps` 字段拼接方式作为 judge 输入，节点化架构下该字段一度只含节点元信息（如 `kb_hits=True`）而非真实工具输出，导致忠实性分虚低（2.60）。定位问题后修正 `agent_core.py` 中 trace→steps 的转换逻辑，让 judge 拿到真实检索/计算证据，忠实性回升至 3.00，综合分从 3.68 提升到 4.18。这也是 Agent 项目相比传统 RAG 项目的一个额外工程挑战：**评估管线要随 Agent 架构同步演进**，节点化之后旧评估口径可能直接失效。

---

## 快速开始

### 1. 环境准备

```bash
git clone <this-repo>
cd <this-repo>
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入智谱 API Key
# 申请：https://open.bigmodel.cn/
```

### 3. 准备数据并构建索引

把 PDF 论文放到 `data/pdfs/` 下：

```bash
python scripts/build_index.py
```

首次运行会自动下载 BGE 模型（约 400MB），之后走本地缓存。

### 4. 试跑一个问题

```python
from agent_core import run_agent
result = run_agent("TDOA 定位的基本原理是什么？")
print(result["answer"])
for s in result["steps"]:
    print(f"  [{s['tool']}] {s['output'][:80]}")
```

### 5. 运行评估

```bash
python evaluate.py       # 4 维基础评估（15 题）
python evaluate_v2.py    # 6 维扩展评估（50+ 题，含拒答/检索命中率）
```

---

## 关键设计决策

<details>
<summary><b>为什么 Planner 单独抽出节点，而不是让大模型在循环里自己决定？</b></summary>

复合问题（"计算精度 + 解释原理"）在 v2 的 for-loop + `bind_tools` 模式下，大模型经常只调一个工具就结束。v3 抽出独立的 Planner 节点，一次性拆解、显式规划，B 类多工具题的工具准确率从 v2 实测的 0-67% 提升到 100%。

</details>

<details>
<summary><b>Reflect 用同一个大模型自评，不是自欺欺人吗？</b></summary>

三层防御：Planner 拆解 → Execute 层的 rerank 分数把关 → Reflect 层自检。Reflect 不是唯一质量控制。此外：
- 温度设 0，Reflect prompt 只判"缺口"和"编造"两件事
- 硬上限 `MAX_AGENT_ITERATIONS=2`，防止死循环
- 生产环境应换独立模型（如 GLM-4 生成 + 另一模型评审）做交叉验证，是当前 Roadmap 的一项

</details>

<details>
<summary><b>阈值 0.3 是怎么定的？</b></summary>

跑一轮评估拿到 30+ 次检索的 top1 rerank 分数分布 → 人工标注"相关 / 不相关" → 相关组中位数 ~0.5，不相关组 ~0.15 → 0.3 是最佳区分点。这个数字会随知识库更新调整。

</details>

<details>
<summary><b>为什么选 BGE 而不是 OpenAI text-embedding-3？</b></summary>

- 中文语料场景，BGE 中文效果对齐甚至优于 OpenAI 通用向量
- 本地推理，无外部依赖，无 API 费用
- 512 维（bge-small）→ FAISS 索引小，检索快
- 与同族 Cross-Encoder 重排器组合，训练数据分布一致，相性更好

</details>

<details>
<summary><b>v1 到 v3 为什么不是重写而是渐进迭代？</b></summary>

检索管线（FAISS+BM25+RRF+重排）从 v1 到 v3 完全没动过——它不是瓶颈，工具调用和任务规划能力才是。每一代升级都是对上一代实测暴露出的具体问题的针对性回应（见"版本演进"一节），而不是推倒重来，这也是评估脚本能够跨版本复用、效果提升可归因的原因。

</details>

---

## Roadmap

- [ ] Planner 输出改用 JSON Schema 强约束（智谱 `response_format`）
- [ ] Reflect 换独立模型做交叉验证（避免同模型自评自）
- [ ] 接入 LangSmith 做 tracing 与可观测
- [ ] 评估集扩展 confidence interval 分析
- [ ] 支持流式输出（`app.astream`）

---

## Acknowledgements

- [LangGraph](https://github.com/langchain-ai/langgraph)
- [BAAI BGE 系列模型](https://github.com/FlagOpen/FlagEmbedding)
- [智谱 AI 开放平台](https://open.bigmodel.cn/)
