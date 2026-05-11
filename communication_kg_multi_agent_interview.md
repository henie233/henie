# 通信领域知识图谱与多智能体 LLM 项目面试叙述

## 1. 项目概述

本项目是一个面向通信领域的知识增强型多智能体 LLM 系统。整体目标是将通信协议、标准文档、设备手册、论文和 FAQ 等非结构化资料，经过清洗、结构化、向量化和图谱化处理后，构建一个支持 KG 检索、RAG 问答、多智能体推理以及 SFT/RL 后训练的系统。

项目核心技术栈包括：

- NLP 处理：Stanza、spaCy、正则规则、领域词典
- 图谱构建：NetworkX，工程化可扩展到 Neo4j / NebulaGraph
- 向量检索：FAISS / Milvus / Qdrant
- 混合检索：Dense Retrieval + BM25 + KG Retrieval
- 多智能体编排：LangGraph
- 微调训练：Transformers、TRL、PEFT、LoRA、QLoRA、Unsloth
- 分布式优化：PyTorch Distributed、DeepSpeed ZeRO、FlashAttention
- 强化学习后训练：GRPO 类多轨迹偏好优化

整体流程可以概括为：

```text
原始通信领域语料
  -> 数据清洗与结构化
  -> 文档数据库构建
  -> 向量库构建
  -> 知识图谱构建
  -> KG + 向量 + BM25 混合检索
  -> Rerank 重排
  -> LangGraph 多智能体 QA
  -> SFT 监督微调
  -> GRPO 强化学习后训练
  -> 双机四卡分布式训练优化
```

## 2. 数据清洗

通信领域文档通常包含大量缩写、协议表格、跨章节引用和流程描述，因此数据清洗阶段不仅是去噪，还要尽可能保留结构信息。

### 2.1 文档解析

不同来源使用不同解析工具：

- PDF：PyMuPDF、pdfplumber、unstructured
- HTML / Web 文档：BeautifulSoup、trafilatura
- Word / Markdown：python-docx、markdown-it
- 表格：保留表头、字段名和单元格语义

例如协议表格不会直接转成普通文本，而是转成半结构化形式：

```text
表名：5G QoS Identifier Mapping
字段：5QI=1, Resource Type=GBR, Priority Level=20, Packet Delay Budget=100ms
```

这样后续实体抽取、向量检索和问答生成都会更稳定。

### 2.2 文本规范化

主要处理包括：

- 去除页眉页脚、目录、版权声明和重复段落
- 统一标点、大小写、单位和编号格式
- 标准化通信缩写，例如 UE、gNB、AMF、SMF、UPF
- 保留文档层级，例如 `3GPP TS 23.501 / 5.6.2 / Session Management`
- 使用 hash 对 chunk 去重，避免重复文档污染检索结果

### 2.3 Chunk 切分

通信协议不适合简单按固定长度切分，因此采用结构优先的 chunk 策略：

1. 优先按标题、章节、条款和表格边界切分。
2. 每个 chunk 保留 doc_id、section_path、page、title、source、version 等元信息。
3. 对超长章节再按语义窗口切分。
4. chunk 大小通常控制在 512 到 1024 tokens。
5. overlap 控制在 100 到 150 tokens。

这样可以兼顾召回粒度和上下文完整性。

## 3. 数据库构建

清洗后的数据一般会进入三个库。

### 3.1 文档元数据库

用于管理文档来源、版本和 chunk 元信息：

```text
documents:
  - doc_id
  - title
  - source
  - version
  - domain
  - publish_time

chunks:
  - chunk_id
  - doc_id
  - section_path
  - content
  - page
  - token_count
  - hash
```

### 3.2 三元组数据库

用于保存实体关系抽取结果：

```text
triples:
  - subject
  - relation
  - object
  - evidence_chunk_id
  - confidence
  - source_doc
```

示例：

```text
(AMF, selects, SMF)
(SMF, controls, UPF)
(UE, establishes, PDU Session)
(QoS Flow, identified_by, QFI)
```

### 3.3 训练样本库

用于保存 SFT 和 RL 阶段的数据：

```text
qa_samples:
  - query
  - retrieved_context
  - kg_paths
  - reasoning_trace
  - final_answer
  - citations
  - reward_score
```

## 4. 向量库构建

向量库主要负责语义召回。

### 4.1 Embedding 模型

近两年常用选择包括：

- bge-large-zh-v1.5
- bge-m3
- gte-large
- e5-mistral

通信领域存在中英文混合、缩写密集和长文档问题，因此可以优先选择 bge-m3 这类多语言、长文本表现较好的 embedding 模型。

### 4.2 FAISS 建库

每个 chunk 经过 embedding 后写入 FAISS 索引：

```text
chunk_id
embedding
doc_id
section_path
content
metadata
```

检索时流程为：

```text
query -> query embedding -> FAISS top-K -> candidate chunks
```

原型阶段可以使用 FAISS，本地部署简单；生产环境可以扩展到 Milvus、Qdrant 或 Elasticsearch dense vector。

## 5. 知识图谱构建

项目中使用 Stanza 做基础 NLP 分析，使用 NetworkX 构建通信领域知识图谱。

### 5.1 实体定义

常见实体类型包括：

```text
NetworkFunction: AMF, SMF, UPF, PCF, UDM
Device: UE, gNB
Protocol: NAS, PFCP, HTTP/2
Interface: N1, N2, N3, N4
Identifier: IMSI, SUPI, S-NSSAI, QFI
Procedure: Registration, PDU Session Establishment
QoS: 5QI, ARP, GBR
```

### 5.2 关系是否需要自己定义

关系类型通常需要自己定义，尤其是通信领域这种垂直领域知识图谱。关系抽取之前要先设计 schema / ontology，也就是定义：

```text
有哪些实体类型
有哪些关系类型
哪些实体之间允许存在这些关系
```

常见关系包括：

```text
connects_to
controls
selects
manages
identified_by
uses_protocol
uses_interface
belongs_to
contains
maps_to
depends_on
supports
participates_in
```

示例：

```text
AMF --selects--> SMF
SMF --controls--> UPF
UE --connects_to--> gNB
QoS Flow --identified_by--> QFI
Network Slice --identified_by--> S-NSSAI
PDU Session --managed_by--> SMF
```

面试中可以强调：关系必须映射到预定义 schema，避免 LLM 或规则抽取时产生大量不可控关系。

### 5.3 关系抽取方法

采用规则、句法和 LLM 辅助的组合方案。

#### 规则模板

```text
X is responsible for Y -> X responsible_for Y
X is identified by Y -> X identified_by Y
X connects to Y via Z -> X connects_to Y, X uses_interface Z
X consists of Y -> X contains Y
```

#### Stanza 依存句法

例如：

```text
AMF selects an SMF for the PDU Session.
```

可抽取为：

```text
subject = AMF
relation = selects
object = SMF
```

#### LLM 辅助抽取

对复杂段落可让 LLM 按 schema 输出 JSON：

```json
{
  "subject": "AMF",
  "relation": "selects",
  "object": "SMF",
  "evidence": "AMF selects an SMF for the PDU Session.",
  "confidence": 0.91
}
```

其中 relation 必须来自预定义枚举。

### 5.4 NetworkX 图构建

图节点保存实体属性，边保存关系和证据：

```python
G.add_node(entity, type="NetworkFunction", aliases=["Access and Mobility Management Function"])
G.add_edge(subject, object, relation=relation, evidence_chunk_id=chunk_id, confidence=score)
```

后处理包括：

- 实体消歧，例如 UE 与 User Equipment 合并
- 别名归一，例如 gNodeB、gNB、Next Generation NodeB
- 孤立节点清理
- 低置信边过滤
- PageRank / degree centrality 计算核心实体
- 社区发现，划分核心网、接入网、切片、QoS 等子领域

## 6. Query Parser 后的检索链路

用户输入 prompt 后，LLM 或规则模块会先生成 query parser 结果：

```json
{
  "intent": "explain_procedure",
  "entities": ["UE", "PDU Session", "AMF", "SMF", "UPF"],
  "keywords": ["establish", "session management", "user plane"],
  "domain": "5G Core Network"
}
```

工程上推荐做成并行召回，而不是严格先向量再 KG。

```text
用户 Prompt
  -> Query Parser
  -> 意图、关键词、实体、改写 query、过滤条件
  -> 并行召回：
       1. FAISS 向量库召回 top-K chunks
       2. KG 实体链接与 k-hop 子图召回
       3. 可选 BM25 关键词召回
  -> KG facts / evidence chunks / vector chunks 合并去重
  -> Reranker 精排
  -> LLM 基于最终 context 作答
```

### 6.1 向量召回

将 query embedding 后送入 FAISS：

```text
FAISS(query_embedding) -> top-K chunks
```

这一步适合召回语义相关的协议解释、流程说明和 FAQ。

### 6.2 KG 召回

对 query parser 中的实体做 entity linking：

```text
UE -> User Equipment
gNB -> next generation NodeB
PDU session -> PDU Session
```

然后在 KG 中做 k-hop 邻域扩展：

```text
UE -> establishes -> PDU Session
PDU Session -> managed_by -> SMF
AMF -> selects -> SMF
SMF -> controls -> UPF
UPF -> forwards -> user_plane_traffic
```

KG 返回的不只是实体，还包括：

- 相关实体
- 关系边
- 多跳路径
- 边置信度
- evidence_chunk_id

### 6.3 KG 到 chunk 的映射

构建 KG 时，每条三元组都绑定来源 chunk：

```text
(subject, relation, object, evidence_chunk_id)
```

因此 KG 检索得到路径后，可以反查原始证据：

```text
KG paths -> evidence_chunk_id -> source chunk text
```

也就是说，系统会得到该实体在 KG 中最近几 hop 的实体、关系路径，以及这些关系对应的文档 chunk。

## 7. 融合检索与重排

最终候选通常来自三路：

```text
candidate_chunks =
  vector_chunks
  union kg_evidence_chunks
  union bm25_chunks
```

之后进行去重和 rerank。

常用 reranker：

- bge-reranker-large
- bge-reranker-v2-m3
- cross-encoder/ms-marco-MiniLM
- Cohere Rerank

重排输入：

```text
query + candidate_context
```

输出相关性分数。最终 top-N context 会被组织成：

```text
[KG Facts]
- AMF selects SMF for PDU Session management.
- SMF controls UPF through the N4 interface.
- UPF handles user plane traffic forwarding.

[Document Evidence]
- 3GPP TS 23.501, section ...
- 3GPP TS 23.502, section ...
```

## 8. LangGraph 多智能体 QA

使用 LangGraph 将问答流程建模为有状态图，每个智能体负责一个子任务。

### 8.1 Agent 设计

```text
Query Generator Agent:
  负责 query 改写、缩写扩展、多检索 query 生成。

Planner Agent:
  判断问题类型，例如事实型、流程型、对比型、故障排查型。

KG Retriever Agent:
  基于实体链接和 k-hop 扩展检索 KG 子图。

Vector Retriever Agent:
  从 FAISS / Milvus / Qdrant 和 BM25 中召回相关 chunk。

Reranker Agent:
  对 KG facts 和文档 chunk 统一重排。

Reasoner Agent:
  基于证据进行多步推理。

Answer Agent:
  生成结构化答案。

Verifier Agent:
  检查答案是否有幻觉、是否引用证据、是否遗漏关键实体。
```

### 8.2 状态设计

```python
state = {
    "query": "...",
    "rewritten_queries": [],
    "entities": [],
    "kg_paths": [],
    "retrieved_chunks": [],
    "reranked_context": [],
    "reasoning": "",
    "answer": "",
    "verification_result": ""
}
```

整体流程：

```text
用户问题
  -> Query Generator
  -> Planner
  -> KG Retriever + Vector Retriever
  -> Reranker
  -> Reasoner
  -> Answer
  -> Verifier
  -> 如果不通过，回到检索或问题改写
```

## 9. SFT 监督微调

SFT 的目标是让模型学会通信领域问答风格、证据引用和 KG/RAG 上下文使用方式。

### 9.1 数据构造

训练样本来自：

1. 真实 FAQ
2. 文档自动生成 QA
3. KG 路径生成的结构化 QA
4. 多智能体运行轨迹
5. 人工审核后的高质量样本

样本格式：

```json
{
  "instruction": "解释 UE 建立 PDU Session 时 AMF、SMF、UPF 的作用",
  "input": "KG facts + retrieved context",
  "output": "结构化答案 + 推理过程 + 引用"
}
```

还会加入无答案或证据不足样本，让模型学会在资料不足时拒答或提示不确定。

### 9.2 微调方式

为了降低成本，使用 PEFT / LoRA / QLoRA：

- 基座模型：Qwen2.5、Llama 3.x、Mistral、DeepSeek 系列
- 框架：Transformers + TRL + PEFT
- 加速：Unsloth
- 量化：4-bit NF4
- 精度：bf16 / fp16
- 优化器：paged AdamW 8-bit

## 10. GRPO 强化学习后训练

SFT 后模型具备基本问答能力，但检索策略、推理路径和引用质量仍可能不稳定，因此进一步使用 GRPO 类方法做后训练。

### 10.1 MDP 建模

将多智能体 QA 过程建模为马尔可夫决策过程：

```text
state_t:
  当前问题、已识别实体、已检索证据、已有推理和中间状态

action_t:
  改写 query、选择 KG 检索、选择向量检索、生成答案、触发验证

reward_t:
  检索质量、答案准确性、引用一致性、推理简洁性
```

状态转移：

```text
s_t --agent action--> s_{t+1}
```

目标是最大化累计奖励：

```text
G_t = r_t + gamma * G_{t+1}
```

对应贝尔曼思想：

```text
V(s) = max_a [R(s, a) + gamma * V(s')]
```

### 10.2 GRPO 思路

对同一个问题采样多条多智能体轨迹：

```text
trajectory_1, trajectory_2, ..., trajectory_n
```

然后用规则 reward、模型 reward 或人工偏好分数对轨迹打分。GRPO 通过组内相对优势更新策略，不强依赖单独的 value model，适合推理型和多轨迹比较场景。

### 10.3 奖励设计

不同 agent 可以设计不同奖励。

```text
Query Agent:
  - 是否覆盖原问题实体
  - 是否正确扩展缩写
  - 是否提升召回率

KG Retriever Agent:
  - 命中的实体数量
  - KG 路径是否短且相关
  - 是否找到关键中间节点
  - 关系边是否有高置信证据

Reranker Agent:
  - 正确证据是否排在前面
  - 无关 chunk 是否被降权
  - top-k context 是否覆盖答案所需信息

Answer Agent:
  - 答案准确性
  - 是否基于证据
  - 是否有幻觉
  - 是否结构清晰
  - 是否给出引用

Verifier Agent:
  - 是否发现错误答案
  - 是否指出缺失证据
  - 是否能触发重新检索
```

总 reward 示例：

```text
R = w1 * factuality
  + w2 * evidence_grounding
  + w3 * kg_path_quality
  + w4 * answer_completeness
  - w5 * hallucination
  - w6 * unnecessary_tokens
```

## 11. 双机四卡分布式训练

假设双机四卡，即两台机器总共四张 GPU，可以使用 PyTorch Distributed + DeepSpeed。

### 11.1 torchrun 启动

主节点：

```bash
torchrun \
  --nnodes=2 \
  --nproc_per_node=2 \
  --node_rank=0 \
  --master_addr=<master_ip> \
  --master_port=29500 \
  train.py
```

第二台机器：

```bash
torchrun \
  --nnodes=2 \
  --nproc_per_node=2 \
  --node_rank=1 \
  --master_addr=<master_ip> \
  --master_port=29500 \
  train.py
```

### 11.2 DeepSpeed ZeRO

训练优化可以使用：

- ZeRO-1：切分 optimizer states
- ZeRO-2：切分 optimizer states 和 gradients
- ZeRO-3：切分参数、梯度和优化器状态

LoRA / QLoRA 训练 7B 或 14B 模型时，ZeRO-2 通常已经比较合适；如果做全参微调或更大模型，可以使用 ZeRO-3。

配置示例：

```json
{
  "bf16": {
    "enabled": true
  },
  "zero_optimization": {
    "stage": 2,
    "offload_optimizer": {
      "device": "cpu"
    }
  },
  "gradient_accumulation_steps": 8,
  "train_micro_batch_size_per_gpu": 1
}
```

### 11.3 训练开销优化

主要优化手段包括：

```text
PEFT / LoRA:
  只训练 adapter 参数，降低显存和训练成本。

QLoRA:
  4-bit NF4 量化，bf16 compute，适合小资源训练大模型。

Unsloth:
  优化 LoRA / QLoRA 微调速度和显存占用。

Gradient Checkpointing:
  用计算换显存，减少激活保存。

FlashAttention / SDPA:
  加速长上下文 attention 计算。

DeepSpeed ZeRO:
  切分优化器状态、梯度和参数。

Gradient Accumulation:
  在小显存下模拟更大 batch size。
```

## 12. 面试回答总结

可以在面试中这样总结：

> 这个项目本质上是一个通信领域知识增强 LLM 系统。我先对协议文档、设备手册和 FAQ 做清洗、结构化和 chunk 切分，然后分别构建文档数据库、向量库和知识图谱。向量库负责语义召回，KG 负责实体关系和多跳推理，两者结合后再通过 reranker 精排。
>
> 在检索阶段，用户 prompt 会先经过 query parser，抽取意图、关键词和实体。系统并行执行 FAISS 向量召回、KG 实体链接与 k-hop 子图召回，以及可选 BM25 关键词召回。KG 中每条边都绑定 evidence_chunk_id，因此可以从实体关系路径反查原始文档 chunk。最后将多路候选合并去重、重排，再交给 LLM 生成带引用的答案。
>
> 在多智能体层面，我用 LangGraph 将 query rewrite、KG retrieval、vector retrieval、rerank、reasoning、answer 和 verification 设计成多个 agent，并通过共享 state 控制流程流转。复杂问题会先识别实体，再检索 KG 子图和文档证据，最后生成可解释、可溯源的答案。
>
> 在训练层面，我先构造领域 SFT 数据，让模型学会通信领域问答和证据引用；之后把多智能体问答过程建模成马尔可夫决策过程，结合贝尔曼方程思想设计不同 agent 的奖励，并用 GRPO 做后训练，优化整条问答轨迹。
>
> 为了控制训练成本，我使用 LoRA、QLoRA、4-bit 量化、Unsloth、gradient checkpointing 和 FlashAttention 做单机优化；在双机四卡场景下使用 PyTorch Distributed 和 DeepSpeed ZeRO 切分优化器状态、梯度和参数，从而支持更大模型和更长上下文的训练。
