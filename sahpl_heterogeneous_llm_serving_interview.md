# SAHPL：异构 GPU 集群中的多模型分布式 LLM Serving 项目面试叙述

## 1. 项目概述

本项目面向异构 GPU 集群中的多模型分布式 LLM Serving 场景，提出了一种阶段对齐异构放置方法 SAHPL。项目目标是在多种 GPU 型号、多种模型规格和长期动态请求负载下，同时优化模型副本规模和模型层放置策略，从而降低长期请求服务时延，并提升 decode 阶段吞吐。

可以将项目总结为：

```text
异构 GPU 集群资源画像
  -> 多模型 Serving 工作负载建模
  -> vLLM 推理阶段性能 profiling
  -> 外层 replica provisioning 搜索
  -> 内层 heterogeneous layer placement
  -> pipeline stage 执行时间对齐
  -> vLLM 部署与调度
  -> 长期请求时延与 decode 吞吐评估
```

项目的核心思想是：传统部署方法往往只关注单个瓶颈阶段，或者只保证模型参数和 KV Cache 能够放入显存；但在异构 GPU 集群中，不同 GPU 的计算能力、显存容量、显存带宽和互联带宽差异明显。如果仍然按均匀层数或简单内存可行性放置模型，很容易导致 pipeline 某些阶段过慢，其他阶段空闲，从而拉高端到端 latency 并降低 decode throughput。

SAHPL 通过外层副本规模搜索和内层阶段执行时间对齐，联合优化：

```text
replica provisioning:
  每个模型应该部署多少个副本，以及副本分配到哪些 GPU 组。

layer placement:
  每个模型副本的 transformer layers 应该如何切分并放置到异构 GPU 上。

stage alignment:
  让每个 pipeline stage 的执行时间尽可能接近，避免长尾瓶颈阶段拖慢整个 serving pipeline。
```

## 2. 项目背景

### 2.1 LLM Serving 的特点

LLM Serving 与普通深度学习推理不同，它具有几个明显特点：

```text
请求长度不固定:
  prompt length 和 generated tokens 差异很大。

推理分为两个阶段:
  prefill 阶段处理输入 prompt，计算量大、并行度高。
  decode 阶段逐 token 生成，受 KV Cache 和调度效率影响明显。

KV Cache 占用显存:
  长上下文和大 batch 会显著增加显存压力。

在线请求动态到达:
  长期运行时请求到达率、模型分布和序列长度会持续变化。

多模型共存:
  一个集群可能同时服务 7B、13B、34B、70B 等不同模型。
```

因此，LLM Serving 的优化目标不仅是让模型能够部署成功，还要在真实负载下优化：

```text
Time To First Token, TTFT
Time Per Output Token, TPOT
End-to-end Latency
Decode Throughput
GPU Utilization
SLO Attainment
```

### 2.2 异构 GPU 集群问题

实际集群中经常同时存在不同 GPU，例如：

```text
H100 / A100:
  计算能力强，显存大，适合大模型或高负载模型。

L40S / A10:
  性价比较高，适合中等规模模型。

T4 / V100:
  老旧或低算力 GPU，适合小模型、低优先级副本或轻负载阶段。
```

这些 GPU 在以下方面差异明显：

```text
计算吞吐:
  FP16 / BF16 / INT8 / FP8 Tensor Core 性能不同。

显存容量:
  16GB、24GB、40GB、80GB 等差异会影响模型和 KV Cache 可容纳规模。

显存带宽:
  decode 阶段对 memory bandwidth 较敏感。

互联带宽:
  NVLink、PCIe、跨机器网络带宽差异会影响 pipeline / tensor parallel 通信。
```

如果仍然采用同构集群假设下的层均分策略，例如每张 GPU 放相同数量的 layers，那么慢 GPU 对应的 stage 会成为长期瓶颈。

## 3. vLLM Serving 基础

本项目基于 vLLM 构建和评估分布式 LLM Serving。vLLM 的关键能力包括：

```text
PagedAttention:
  将 KV Cache 切分为 block，减少显存碎片，提高长上下文 serving 的显存利用率。

Continuous Batching:
  动态合并在线请求，提高吞吐。

Prefix Cache:
  对共享 prefix 的请求复用 KV Cache。

OpenAI-compatible API:
  方便接入真实业务请求。

Tensor Parallel / Pipeline Parallel:
  支持大模型跨多卡部署。
```

在 serving 过程中，一个请求通常经历：

```text
request arrival
  -> scheduler queue
  -> prefill
  -> decode loop
  -> output streaming
  -> request finish
```

其中：

```text
prefill:
  对输入 prompt 一次性计算 KV Cache。
  计算密集，受 prompt length 和 batch size 影响明显。

decode:
  每次生成一个 token，需要反复访问 KV Cache。
  长期 serving 中 decode 阶段往往决定持续吞吐。
```

## 4. 问题定义

### 4.1 输入

SAHPL 的输入包括：

```text
GPU 集群:
  - GPU 类型
  - 显存容量
  - 单层执行时间 profile
  - 显存带宽
  - GPU 间通信带宽
  - 节点拓扑

模型集合:
  - model_id
  - layer 数量
  - hidden size
  - attention heads
  - 参数量
  - 每层参数显存
  - 每 token KV Cache 显存

请求负载:
  - 每个模型的请求到达率
  - prompt length 分布
  - output length 分布
  - SLO 目标
  - 优先级或权重
```

### 4.2 输出

SAHPL 输出两类决策：

```text
Replica Provisioning:
  每个模型部署多少个 replica。
  每个 replica 使用哪些 GPU。

Layer Placement:
  每个 replica 的 layers 如何切分为 pipeline stages。
  每个 stage 放在哪张 GPU 或哪组 GPU 上。
```

### 4.3 优化目标

目标是在资源约束下最小化长期服务时延，并提升 decode 吞吐：

```text
minimize:
  weighted average latency
  P95 / P99 latency
  TTFT
  TPOT

maximize:
  decode throughput
  GPU utilization
  SLO attainment
```

约束包括：

```text
参数显存约束
KV Cache 显存约束
pipeline stage 顺序约束
GPU 独占或共享约束
跨节点通信约束
副本数量整数约束
```

## 5. 为什么传统方法不足

### 5.1 只关注内存可行性

一种简单方法是只要模型参数和 KV Cache 能放进 GPU，就认为 placement 可行。但在异构 GPU 中，可行不代表高效。

例如：

```text
A100 stage: 20 ms
T4 stage:   90 ms
A100 stage: 22 ms
```

虽然模型能够部署，但 pipeline 的吞吐会被 T4 stage 限制。其他 GPU 大量等待，decode throughput 明显下降。

### 5.2 只关注瓶颈阶段

另一类方法只优化当前 bottleneck stage，但忽略副本规模和长期请求分布。对于多模型 serving，如果只局部优化某个 stage，可能出现：

```text
某个模型副本过少，排队时延很高。
某个模型副本过多，占用高性能 GPU，导致其他模型性能下降。
单个 stage 被优化后，新的 stage 成为瓶颈。
prefill 和 decode 负载比例变化后，原 placement 不再稳定。
```

### 5.3 均匀 layer 切分不适合异构 GPU

同构集群中可以近似按层数均分，但异构 GPU 中更合理的是按执行时间均衡：

```text
快 GPU 放更多 layers。
慢 GPU 放更少 layers。
显存大的 GPU 承担更多 KV Cache 或更大 stage。
跨节点通信昂贵时尽量减少跨节点边界。
```

## 6. SAHPL 方法总览

SAHPL 可以理解为 Stage-Aligned Heterogeneous Placement for LLM Serving。它的核心是将复杂联合优化拆成两层：

```text
外层:
  搜索每个模型的 replica 数量和 GPU 组分配。

内层:
  对每个 replica，在给定 GPU 组内搜索 layer placement，
  让 pipeline stages 的执行时间尽可能对齐。
```

整体流程：

```text
1. 对不同 GPU 上的模型层执行时间进行 profiling。
2. 估计每个模型在不同 GPU 组合上的 prefill / decode stage time。
3. 外层枚举或启发式搜索 replica provisioning。
4. 内层对每个 replica 求解异构 layer placement。
5. 计算队列时延、执行时延、显存占用和 decode throughput。
6. 选择长期 serving 目标最优的部署方案。
7. 将 placement 下发到基于 vLLM 的 serving runtime。
```

## 7. Profiling 与性能建模

### 7.1 Layer 执行时间 Profile

SAHPL 需要先离线 profile 不同 GPU 上的模型层执行时间。

profile 内容包括：

```text
prefill_layer_time[gpu_type][model][seq_len][batch_size]
decode_layer_time[gpu_type][model][batch_size]
attention_time
mlp_time
norm_time
communication_time
kv_cache_read_write_time
```

对于 transformer 模型，每一层通常包含：

```text
RMSNorm / LayerNorm
QKV projection
Attention
Output projection
MLP / FFN
Residual connection
```

如果模型层结构基本一致，可以用单层 profile 乘以 layer 数量；如果部分层存在差异，则为不同层单独建模。

### 7.2 显存模型

显存占用包括：

```text
model weights memory:
  模型参数显存。

KV Cache memory:
  与 batch size、sequence length、layer 数、hidden size 相关。

activation temporary memory:
  prefill 阶段中间激活和临时 buffer。

runtime overhead:
  CUDA graph、allocator、vLLM block manager 等额外开销。
```

简化估计：

```text
memory_stage =
  weights_of_assigned_layers
  + kv_cache_per_token * max_tokens * assigned_layers
  + runtime_overhead
```

### 7.3 通信模型

对于 pipeline parallel，stage 之间需要传输 hidden states：

```text
comm_time =
  hidden_size * seq_len * dtype_size / bandwidth
  + latency_overhead
```

如果跨节点部署，还需要考虑：

```text
PCIe bandwidth
NVLink bandwidth
InfiniBand / Ethernet bandwidth
network latency
serialization overhead
```

因此 layer placement 不只看 GPU 计算速度，还要尽量避免高频跨节点通信。

## 8. 内层：阶段执行时间对齐的 Layer Placement

### 8.1 Stage Time 定义

假设一个模型副本被切分到 k 个 pipeline stages。第 i 个 stage 的执行时间为：

```text
T_i = compute_time_i + communication_time_i
```

其中：

```text
compute_time_i:
  分配到第 i 个 stage 的 layers 在对应 GPU 上的执行时间。

communication_time_i:
  与相邻 stage 传输 hidden states 的通信开销。
```

pipeline 的稳定吞吐由最慢 stage 决定：

```text
T_pipeline = max(T_1, T_2, ..., T_k)
```

所以 SAHPL 的内层目标是：

```text
minimize max(T_i)
subject to:
  memory_i <= GPU_memory_i
  layers are assigned in order
  each layer is assigned exactly once
```

同时为了避免 stage 时间差过大，可以加入 alignment loss：

```text
alignment_loss = sum_i |T_i - mean(T)|
```

最终目标：

```text
minimize:
  max(T_i) + lambda * alignment_loss + mu * cross_node_comm_cost
```

### 8.2 为什么是阶段对齐

在 pipeline serving 中，长期吞吐不是由平均 stage time 决定，而是由最慢 stage 决定。阶段对齐的直觉是：

```text
快 GPU 可以放更多 layers。
慢 GPU 放更少 layers。
显存大但算力一般的 GPU 可以放 memory-heavy 但 compute-light 的部分。
跨节点边界尽量减少。
```

例如同一个 32 层模型部署在 A100、A10、T4 三张 GPU 上：

```text
均匀切分:
  A100: 11 layers -> 22 ms
  A10:  11 layers -> 55 ms
  T4:   10 layers -> 90 ms
  pipeline bottleneck = 90 ms

SAHPL 切分:
  A100: 18 layers -> 36 ms
  A10:  9 layers  -> 45 ms
  T4:   5 layers  -> 45 ms
  pipeline bottleneck = 45 ms
```

后者让 stage time 更接近，decode 吞吐显著提升。

### 8.3 动态规划思路

因为 transformer layers 有顺序约束，layer placement 可以用动态规划或启发式搜索求解。

定义：

```text
dp[i][j]:
  前 i 层放到前 j 个 stages 的最小最大 stage time。
```

转移：

```text
dp[i][j] =
  min over p < i {
    max(dp[p][j-1], stage_time(p+1, i, gpu_j))
  }
```

同时检查：

```text
stage_memory(p+1, i, gpu_j) <= gpu_memory_j
```

如果考虑通信成本，则 stage_time 中加入从 stage j-1 到 stage j 的通信时间。

### 8.4 启发式优化

当模型数、GPU 数和候选副本很多时，完整动态规划成本较高，可以使用启发式：

```text
1. 根据 GPU 单层速度计算 capacity score。
2. 按 capacity 比例初始分配 layer 数。
3. 计算每个 stage time。
4. 从最慢 stage 向最快 stage 迁移边界 layers。
5. 每次迁移检查显存和通信约束。
6. 直到 max stage time 不再下降。
```

这种方法计算开销低，适合外层 replica 搜索中被反复调用。

## 9. 外层：Replica Provisioning 搜索

### 9.1 为什么需要副本规模搜索

多模型 serving 中，单个模型的 placement 最优不代表全局最优。原因是：

```text
请求到达率不同:
  热门模型需要更多副本。

模型大小不同:
  大模型占用更多 GPU，小模型可以用较少资源服务更多请求。

SLO 不同:
  高优先级模型可能需要更多低时延副本。

资源竞争:
  给某个模型增加副本会减少其他模型可用 GPU。
```

因此外层需要搜索每个模型的 replica 数量。

### 9.2 搜索变量

```text
r_m:
  模型 m 的 replica 数量。

G_{m,r}:
  模型 m 的第 r 个 replica 使用的 GPU 子集。

P_{m,r}:
  该 replica 内部的 layer placement。
```

### 9.3 目标函数

对每个模型，根据请求到达率和 replica 服务速率估计排队时延与执行时延：

```text
latency_m =
  queueing_delay_m
  + prefill_time_m
  + decode_time_m
```

全局目标：

```text
minimize sum_m weight_m * latency_m
maximize sum_m decode_throughput_m
subject to GPU resource constraints
```

### 9.4 搜索策略

外层可以采用：

```text
Greedy Search:
  每次给边际收益最高的模型增加一个 replica。

Beam Search:
  保留 top-B 个 provisioning 状态，逐步扩展。

Local Search:
  在当前解附近移动 GPU 或调整 replica 数量。

Integer Programming:
  小规模场景下可用 ILP 求解作为 oracle baseline。
```

实际系统中更适合使用 greedy + local search，因为它能兼顾效果和部署时延。

### 9.5 边际收益

增加一个 replica 的收益可以定义为：

```text
benefit =
  latency_reduction
  + alpha * throughput_gain
  + beta * SLO_improvement
  - gamma * resource_cost
```

如果某个模型当前排队严重，则增加 replica 的收益更高；如果某个模型已经资源充足，再增加 replica 的边际收益会下降。

## 10. SAHPL 联合优化流程

完整算法可以描述为：

```text
Input:
  GPU cluster C
  model set M
  workload W
  profiling table P

Output:
  replica provisioning R
  layer placement L

Step 1:
  对每个 model 和 GPU type 读取 prefill/decode profile。

Step 2:
  构建候选 GPU group，例如单机组、跨机组、高性能组、混合组。

Step 3:
  外层搜索 replica provisioning。

Step 4:
  对每个候选 replica 调用内层 layer placement。

Step 5:
  内层以 stage time alignment 为目标，求解该 replica 的最优层切分。

Step 6:
  聚合所有 replica 的服务率，估计长期 queueing delay、TTFT、TPOT 和 throughput。

Step 7:
  选择全局目标最优的部署方案。

Step 8:
  将 placement plan 下发给 vLLM serving runtime。
```

简化伪代码：

```python
best_plan = None
best_score = float("inf")

for provisioning in search_replica_plans(models, cluster, workload):
    placements = []
    feasible = True

    for replica in provisioning.replicas:
        placement = align_stage_time(
            model=replica.model,
            gpu_group=replica.gpus,
            profile=profile_table,
            memory_budget=memory_budget,
            comm_matrix=comm_matrix,
        )
        if placement is None:
            feasible = False
            break
        placements.append(placement)

    if not feasible:
        continue

    score = estimate_long_term_latency(
        provisioning=provisioning,
        placements=placements,
        workload=workload,
    )

    if score < best_score:
        best_score = score
        best_plan = (provisioning, placements)
```

## 11. 与 vLLM 的系统集成

### 11.1 部署控制层

SAHPL 可以作为 vLLM 上层的 placement optimizer：

```text
Workload Monitor:
  监控每个模型请求到达率、prompt length、output length 和 SLO。

Profiler:
  收集不同 GPU 上 prefill / decode 的执行时间。

Placement Optimizer:
  运行 SAHPL，生成 replica provisioning 和 layer placement。

Deployment Controller:
  启动或停止 vLLM worker，分配 GPU，加载模型分片。

Router:
  将请求路由到合适 replica，支持 least queue、weighted round-robin 或 SLO-aware routing。
```

### 11.2 请求路由

多副本情况下需要请求路由：

```text
least_queue:
  将请求发送到当前队列最短的 replica。

weighted_round_robin:
  根据 replica 服务速率设置权重。

SLO-aware:
  对即将超时的请求优先路由到空闲或高性能 replica。

model-aware:
  不同模型请求路由到对应模型副本池。
```

### 11.3 Runtime 执行

部署计划可以表示为：

```json
{
  "model": "llama-13b",
  "replicas": [
    {
      "replica_id": "llama-13b-r0",
      "pipeline_stages": [
        {
          "rank": 0,
          "gpu": "node0:gpu0:A100",
          "layers": [0, 1, 2, 3, 4, 5, 6, 7]
        },
        {
          "rank": 1,
          "gpu": "node0:gpu1:A10",
          "layers": [8, 9, 10, 11, 12]
        },
        {
          "rank": 2,
          "gpu": "node1:gpu0:T4",
          "layers": [13, 14, 15]
        }
      ]
    }
  ]
}
```

## 12. 实验设计

### 12.1 实验场景

可以设置多种异构集群：

```text
Small cluster:
  4 GPUs: A100 + A10 + T4 + V100

Medium cluster:
  8-16 GPUs across 2-4 nodes

Large cluster:
  32+ GPUs with mixed H100 / A100 / L40S / A10
```

多模型组合：

```text
7B:
  高 QPS、低延迟模型。

13B / 14B:
  中等规模主力模型。

34B:
  中高质量模型。

70B:
  高质量、低 QPS 或高优先级模型。
```

请求负载：

```text
Poisson arrival
trace-driven workload
burst workload
diurnal workload
long prompt workload
long decode workload
```

### 12.2 Baselines

对比方法包括：

```text
Memory-Only Placement:
  只要显存可行就部署，layer 尽量均匀切分。

Uniform Layer Placement:
  每个 stage 分配相同数量 layers。

Bottleneck-Only Optimization:
  只针对当前最慢 stage 做局部调整。

Homogeneous Assumption:
  假设所有 GPU 性能相同，忽略异构差异。

High-End First:
  优先把大模型放到高性能 GPU，低性能 GPU 处理剩余模型。

ILP Oracle:
  小规模场景下用整数规划近似最优，作为上界参考。
```

### 12.3 Metrics

主要指标：

```text
Average latency:
  平均端到端请求时延。

P95 / P99 latency:
  长尾服务时延。

TTFT:
  从请求到第一个 token 输出的时间。

TPOT:
  每个输出 token 的平均时间。

Decode throughput:
  每秒生成 token 数。

SLO attainment:
  满足服务等级目标的请求比例。

GPU utilization:
  GPU 计算和显存利用率。

Stage imbalance:
  pipeline stages 执行时间方差或 max/mean 比值。
```

### 12.4 预期结果

SAHPL 相比传统方法的优势主要体现在：

```text
1. 降低平均 latency 和 P95 / P99 latency。
2. 提升 decode tokens/s。
3. 减少 pipeline stage imbalance。
4. 提升异构 GPU 利用率。
5. 在长期请求负载下保持更稳定的 SLO attainment。
```

## 13. 项目难点与解决方案

### 13.1 难点一：异构 GPU 性能不可简单线性建模

不同 GPU 对 prefill 和 decode 的加速比不同，同一 GPU 在不同 batch size 和 seq_len 下表现也不同。

解决方案：

```text
使用离线 profiling 建立查表模型。
按 prefill 和 decode 分别建模。
对常见 batch size 和 seq_len 做插值。
运行时持续采集实际 latency，对 profile 做校准。
```

### 13.2 难点二：Layer Placement 与 Replica Provisioning 相互耦合

副本数量影响每个副本可用 GPU，layer placement 又影响单副本服务速率，二者不能独立最优。

解决方案：

```text
使用外层 replica 搜索 + 内层 stage alignment。
外层评估资源分配和排队时延。
内层评估每个 replica 的执行时延和吞吐。
通过联合 score 选择全局更优部署。
```

### 13.3 难点三：只优化单次请求不等于优化长期服务

长期 serving 中，队列积压、continuous batching、decode 循环和请求长度分布都会影响实际时延。

解决方案：

```text
在目标函数中加入 queueing delay。
使用 trace-driven simulator 评估长期 latency。
对 prompt length 和 output length 分布建模。
关注 P95/P99 而不仅是平均值。
```

### 13.4 难点四：跨节点通信可能抵消异构放置收益

将 layers 放到更多 GPU 上可能降低单 GPU 计算时间，但增加跨节点通信。

解决方案：

```text
在 stage_time 中加入 communication_time。
对跨节点边界加入惩罚。
优先在节点内完成高频 stage 连接。
只有当计算收益大于通信成本时才跨节点切分。
```

### 13.5 难点五：KV Cache 显存与请求动态性

即使模型参数可以放下，长上下文或高并发也可能导致 KV Cache 溢出。

解决方案：

```text
在 memory model 中显式估计 KV Cache。
结合 vLLM PagedAttention 降低碎片。
为每个 replica 设置 max_num_batched_tokens 和 max_num_seqs。
在 placement 中保留显存 safety margin。
```

## 14. 面试可展开的技术亮点

### 14.1 从模型部署变成联合优化问题

可以强调这个项目不是简单把模型跑起来，而是把 LLM Serving 部署建模为联合优化：

```text
资源层:
  异构 GPU、显存、互联拓扑。

模型层:
  多模型、多层结构、参数显存、KV Cache。

请求层:
  到达率、长度分布、SLO。

决策层:
  replica 数量、GPU 分组、layer placement。

目标层:
  latency、throughput、stage balance、GPU utilization。
```

### 14.2 阶段对齐比单纯内存可行更重要

面试中可以用一个简单例子说明：

```text
如果一个 replica 的三个 pipeline stage 分别是 20 ms、80 ms、25 ms，
那么 pipeline throughput 由 80 ms 决定。
SAHPL 会让快 GPU 承担更多 layers，慢 GPU 承担更少 layers，
把 stage time 调整到 45 ms、48 ms、46 ms 这种更均衡的状态。
```

这可以直观体现项目价值。

### 14.3 为什么提升 decode throughput

decode 阶段是逐 token 循环，如果某个 stage 长期慢于其他 stage，会导致整个 decode pipeline 每个 token 都被最慢 stage 卡住。

SAHPL 通过 stage alignment 降低 `max stage time`，因此可以提升：

```text
tokens per second
GPU active time
continuous batching efficiency
long-term serving stability
```

## 15. 面试总结话术

可以在面试中这样介绍：

> 这个项目主要解决异构 GPU 集群中的多模型 LLM Serving 部署优化问题。传统方法通常只关注模型是否能放进显存，或者只优化当前瓶颈 stage，但在真实集群里 GPU 型号、显存、算力和互联带宽差异很大，均匀 layer 切分很容易导致某些 pipeline stage 变成长期瓶颈，最终拉高请求时延并降低 decode 吞吐。
>
> 我提出的 SAHPL 方法将问题拆成外层 replica provisioning 和内层 layer placement 两部分。外层根据不同模型的请求到达率、SLO 和资源占用，搜索每个模型应该部署多少个副本以及副本使用哪些 GPU；内层在给定 GPU 组内，根据不同 GPU 的 prefill/decode profile、显存和通信开销，搜索 transformer layers 的切分方式，让各 pipeline stage 的执行时间尽可能对齐。
>
> 系统基于 vLLM 构建，利用 vLLM 的 PagedAttention 和 continuous batching 处理在线请求，同时在上层加入 workload monitor、profiler、placement optimizer 和 router。SAHPL 会根据 profile 估计每种 placement 的 stage time、显存占用、decode throughput 和长期排队时延，选择全局 latency 更低的部署方案。
>
> 这个项目的核心贡献是把异构集群中的 LLM Serving 从简单的内存可行部署，提升为同时考虑副本规模、层放置、pipeline 阶段平衡、KV Cache 和长期请求负载的联合优化问题。实验上，相比仅关注瓶颈阶段或内存可行性的传统方法，SAHPL 能降低长期请求服务时延，减少 P95/P99 长尾，并提升 decode token throughput。
