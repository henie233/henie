# 基于 Reflexion Agent 的大规模无线网络参数优化项目面试叙述

## 1. 项目概述

本项目是一个面向大规模无线网络的智能参数优化系统。项目首先构建通信网络仿真环境，用于模拟多小区、多用户、多业务流量下的无线网络运行状态；然后基于 Reflexion Agent 框架构建 LLM 智能体，使模型能够根据历史参数配置、网络 KPI 变化和历史优化轨迹进行反思，并在多轮迭代中逐步调整网络参数，最终提升吞吐量、覆盖质量、负载均衡和用户体验。

项目核心可以概括为：

```text
无线网络仿真环境
  -> 网络状态与 KPI 采集
  -> LLM 生成参数优化动作
  -> 仿真器执行新参数
  -> 评估网络性能变化
  -> Reflexion Agent 总结经验与失败原因
  -> 多轮迭代优化
  -> SFT 监督微调
  -> RL / Preference 后训练
  -> 部署为自动化网络参数优化智能体
```

项目中的 Reflexion Agent 并不是只做单轮问答，而是让模型具备“尝试-观察-反思-改进”的闭环能力。模型会记录每一轮参数调整前后的 KPI 差异，通过历史 LLM 输出和网络性能之间的对应关系，总结哪些动作有效、哪些动作无效，从而在下一轮提出更合理的参数调整方案。

## 2. 技术栈

项目中可以使用如下近两年主流技术、库和工具：

```text
网络仿真:
  ns-3、Sionna、OMNeT++、自研 system-level simulator

数据处理:
  pandas、NumPy、PyArrow、Polars

训练框架:
  PyTorch、Transformers、TRL、PEFT、Unsloth

智能体框架:
  Reflexion Agent、LangGraph、Pydantic、JSON Schema

分布式与加速:
  DeepSpeed、Accelerate、PyTorch Distributed、FlashAttention

实验管理:
  Hydra、Weights & Biases、MLflow

模型:
  Qwen2.5、Llama 3.x、Mistral、DeepSeek 系列
```

## 3. 无线网络仿真环境构建

该项目的第一步是构建一个可控、可重复、可批量运行的无线网络仿真环境。因为真实网络参数不能直接频繁试错，所以需要先在仿真器中模拟不同区域、不同负载和不同用户移动模式下的网络运行状态。

### 3.1 网络拓扑建模

仿真环境中通常会建模：

```text
基站:
  - 宏站 Macro Cell
  - 微站 Small Cell
  - 扇区 Sector
  - 天线高度、方位角、下倾角

用户:
  - UE 位置分布
  - 移动速度
  - 业务类型
  - 接入小区

无线环境:
  - 路损模型
  - 阴影衰落
  - 快衰落
  - 干扰模型
  - SINR / RSRP / RSRQ 计算

业务流:
  - eMBB 大带宽业务
  - URLLC 低时延业务
  - mMTC 海量连接业务
  - 视频、网页、IoT、VoIP 等流量模型
```

### 3.2 可优化参数

智能体需要优化的参数可以分为几类。

#### 覆盖类参数

```text
tx_power:
  小区发射功率

antenna_tilt:
  天线电子下倾角 / 机械下倾角

azimuth:
  天线方位角

beam_config:
  波束方向、波束宽度、波束权重
```

#### 切换类参数

```text
handover_threshold:
  切换门限

time_to_trigger:
  切换触发时间

cell_individual_offset:
  小区个性化偏置 CIO

hysteresis:
  切换迟滞参数
```

#### 资源调度类参数

```text
scheduler_policy:
  PF、RR、Max C/I 等调度策略

prb_allocation:
  PRB 资源分配比例

qos_priority:
  不同业务 QoS 优先级

mcs_limit:
  MCS 上下限控制
```

#### 负载均衡类参数

```text
load_balancing_offset:
  负载均衡偏置

cell_reselection_priority:
  小区重选优先级

traffic_steering_weight:
  业务引导权重
```

### 3.3 KPI 指标

每次仿真运行后会采集网络 KPI：

```text
覆盖质量:
  - 平均 RSRP
  - 平均 SINR
  - 弱覆盖用户比例

容量体验:
  - 小区吞吐量
  - 用户平均吞吐量
  - 边缘用户吞吐量 P5 / P10

时延可靠性:
  - 平均时延
  - P95 时延
  - 丢包率

移动性:
  - 切换成功率
  - 切换失败率
  - Ping-pong handover 比例

负载均衡:
  - 小区 PRB 利用率
  - 小区负载方差
  - 热点小区比例

能耗:
  - 总发射功率
  - 单 bit 能耗
```

这些 KPI 后续会作为 Reflexion 的观察结果，也是 SFT 和后训练 reward 的主要来源。

## 4. 将参数优化建模为序列决策问题

无线网络参数优化不是一次性生成答案，而是一个多轮序列决策问题。

### 4.1 状态 State

每一轮的状态包括：

```text
state_t = {
  当前网络拓扑,
  当前参数配置,
  当前 KPI,
  历史参数调整记录,
  历史 KPI 变化,
  Reflexion 记忆,
  约束条件
}
```

### 4.2 动作 Action

动作是 LLM 生成的参数调整方案，例如：

```json
{
  "target_cells": ["cell_12", "cell_15"],
  "parameter_updates": [
    {
      "cell_id": "cell_12",
      "parameter": "tx_power",
      "old_value": 43,
      "new_value": 41,
      "reason": "reduce interference to neighboring overloaded cell"
    },
    {
      "cell_id": "cell_15",
      "parameter": "cell_individual_offset",
      "old_value": 0,
      "new_value": 2,
      "reason": "offload traffic from hotspot cell_12"
    }
  ]
}
```

### 4.3 状态转移

仿真器执行动作后产生新的 KPI：

```text
s_t + action_t -> simulator -> s_{t+1}
```

### 4.4 Reward

reward 用于衡量本轮参数调整是否有效：

```text
R = w1 * throughput_improvement
  + w2 * edge_user_improvement
  + w3 * latency_reduction
  + w4 * load_balance_improvement
  + w5 * handover_success_improvement
  - w6 * interference_increase
  - w7 * constraint_violation
  - w8 * excessive_parameter_change
```

这个 reward 既可以用于后训练，也可以用于筛选高质量样本。

## 5. Reflexion Agent 框架

Reflexion 的核心思想是让智能体不只输出动作，还要根据执行结果进行自我反思，将成功经验和失败原因写入记忆，并用于下一轮决策。

### 5.1 Agent 组成

项目中可以将 Reflexion Agent 拆成几个模块：

```text
Actor:
  根据当前网络状态和历史记忆生成参数调整动作。

Evaluator:
  调用仿真器执行动作，并计算新旧 KPI 差异和 reward。

Reflector:
  分析动作为什么成功或失败，总结下一轮改进建议。

Memory:
  保存历史状态、动作、KPI、reward 和 reflection。

Controller:
  控制多轮迭代、终止条件、异常回滚和样本落库。
```

### 5.2 多轮优化流程

完整闭环如下：

```text
初始网络状态 s0
  -> Actor 生成参数调整 action_0
  -> 仿真器执行 action_0
  -> Evaluator 得到 KPI_1 和 reward_0
  -> Reflector 生成 reflection_0
  -> Memory 写入轨迹
  -> Actor 基于 s1 + reflection_0 生成 action_1
  -> 重复直到达到最大轮数或 KPI 收敛
```

### 5.3 Reflection 示例

```text
上一轮将 cell_12 的发射功率降低 2 dB 后，热点小区干扰下降，邻区 cell_15 的边缘用户 SINR 提升。
但 cell_12 的弱覆盖用户比例上升，说明功率下降幅度过大。
下一轮应保持 cell_12 的功率不再继续降低，并优先通过 CIO 和负载均衡偏置将部分用户迁移到 cell_15。
```

这种 reflection 会作为下一轮 prompt 的一部分，让模型在历史经验基础上做更稳健的动作。

## 6. Prompt 与 Response 格式设计

由于网络参数优化需要可执行动作，所以 response 必须格式规范，不能让模型自由输出自然语言。因此项目中会设计严格的 JSON Schema。

### 6.1 Prompt 输入

```text
你是无线网络参数优化智能体。

当前网络状态:
- cell_12 PRB 利用率: 92%
- cell_12 平均 SINR: 8.5 dB
- cell_15 PRB 利用率: 48%
- cell_15 平均 SINR: 14.2 dB
- 区域平均吞吐量: 63 Mbps
- 边缘用户 P10 吞吐量: 4.8 Mbps
- 切换失败率: 3.1%

历史动作:
- 上一轮 cell_12 tx_power: 43 -> 41
- cell_12 弱覆盖比例上升 2.3%

历史反思:
- 降低 cell_12 功率可以减少干扰，但幅度过大会导致弱覆盖。
- 下一轮应优先考虑负载均衡参数，而不是继续降低发射功率。

请输出下一轮参数优化动作。
```

### 6.2 Response JSON Schema

```json
{
  "diagnosis": "string",
  "optimization_goal": "string",
  "actions": [
    {
      "cell_id": "string",
      "parameter": "string",
      "old_value": "number|string",
      "new_value": "number|string",
      "expected_effect": "string",
      "risk": "string"
    }
  ],
  "constraints_check": {
    "max_change_exceeded": false,
    "coverage_risk": "low|medium|high",
    "handover_risk": "low|medium|high"
  },
  "reflection_hint": "string"
}
```

通过 Pydantic 或 JSON Schema 校验输出，只有通过校验的动作才会送入仿真器执行。

## 7. SFT 数据构造

项目先进行 SFT，再进行后训练。SFT 的目标是让模型学会基本任务格式、通信网络诊断逻辑和规范化参数输出。

### 7.1 为什么用 Teacher 模型生成 SFT 数据

由于 response 必须满足严格 JSON 格式，并且要包含 diagnosis、action、expected_effect、risk 和 constraints_check 等字段，因此直接用小模型生成很容易格式错误。

所以项目中使用更强的 teacher model 生成 SFT 数据，主要作用是：

```text
1. 保证 response 格式稳定，符合 JSON Schema。
2. 让样本包含合理的网络诊断逻辑。
3. 让动作幅度符合工程约束。
4. 让回答中包含 expected_effect 和 risk，方便后续 Reflexion 使用。
5. 降低人工标注成本。
```

### 7.2 SFT 样本来源

SFT 数据可以来自：

```text
仿真场景生成:
  随机生成不同拓扑、负载、流量和无线环境。

专家规则生成:
  对典型问题使用规则生成初始动作，例如热点小区卸载、弱覆盖补偿、切换失败优化。

Teacher 模型生成:
  将网络状态和目标输入 teacher model，生成规范化动作。

历史优化轨迹:
  从 Reflexion 多轮运行中提取成功动作和高 reward 样本。

人工审核样本:
  对关键场景进行专家抽检和修正。
```

### 7.3 SFT 样本格式

```json
{
  "instruction": "根据当前无线网络状态生成下一轮参数优化动作，必须输出合法 JSON。",
  "input": {
    "network_state": {
      "cell_12_prb_usage": 0.92,
      "cell_12_avg_sinr": 8.5,
      "cell_15_prb_usage": 0.48,
      "edge_user_p10_throughput": 4.8,
      "handover_failure_rate": 0.031
    },
    "history": [
      {
        "round": 1,
        "action": "cell_12 tx_power 43 -> 41",
        "result": "interference reduced, weak coverage increased"
      }
    ],
    "reflection": "Avoid further reducing tx_power; prefer load balancing."
  },
  "output": {
    "diagnosis": "cell_12 is overloaded and reducing tx_power further may increase weak coverage.",
    "optimization_goal": "offload traffic from cell_12 to cell_15 while keeping coverage stable.",
    "actions": [
      {
        "cell_id": "cell_15",
        "parameter": "cell_individual_offset",
        "old_value": 0,
        "new_value": 2,
        "expected_effect": "encourage more UEs to select cell_15 and reduce cell_12 load.",
        "risk": "may increase handover attempts near the border."
      }
    ],
    "constraints_check": {
      "max_change_exceeded": false,
      "coverage_risk": "low",
      "handover_risk": "medium"
    },
    "reflection_hint": "observe whether cell_12 PRB usage drops without increasing ping-pong handover."
  }
}
```

## 8. 多轮样本清洗与扩增

项目的一个重点是：不仅使用同一轮样本训练，还会通过清洗不同轮的样本得到更多高质量训练数据。

### 8.1 单轮样本

单轮样本形式：

```text
当前状态 s_t
历史 reflection
当前动作 action_t
执行结果 reward_t
```

如果 reward 较高，说明动作有效，可以作为正样本：

```text
(s_t, reflection_t) -> action_t
```

### 8.2 跨轮样本

跨轮样本更有价值，因为它体现了 Reflexion 的改进能力：

```text
第 t 轮动作失败
  -> 第 t 轮 reflection 总结失败原因
  -> 第 t+1 轮动作修正
  -> KPI 改善
```

可以构造训练样本：

```text
输入:
  s_t + failed_action_t + bad_result_t + reflection_t

输出:
  improved_action_{t+1}
```

这类样本能教模型如何从失败中修正策略。

### 8.3 样本清洗规则

清洗时主要过滤：

```text
格式错误:
  JSON 解析失败、字段缺失、字段类型错误。

约束违规:
  参数超过工程范围、单轮调整幅度过大、修改了不可调参数。

性能退化:
  reward 显著为负，且 reflection 没有给出有效修正。

逻辑矛盾:
  diagnosis 说弱覆盖严重，但 action 继续降低发射功率。

重复样本:
  相同状态下重复生成几乎相同动作。

不稳定样本:
  同一动作在相似场景中多次导致 KPI 大幅波动。
```

### 8.4 样本打分

可以为每条轨迹计算质量分：

```text
sample_score =
  alpha * reward_improvement
  + beta * format_validity
  + gamma * constraint_satisfaction
  + delta * reflection_quality
  - eta * action_risk
```

高分样本进入 SFT 或偏好训练，低分样本可以用于构造负样本或 preference pair。

## 9. 后训练设计

SFT 后模型已经能输出格式正确的动作，但还不一定能在多轮优化中取得最优 KPI，因此需要后训练。

### 9.1 后训练目标

后训练主要优化：

```text
1. 动作是否真正提升 KPI。
2. 多轮优化是否收敛更快。
3. 是否能避免重复无效动作。
4. 是否能利用 reflection 修正失败策略。
5. 是否遵守参数约束和网络工程规则。
```

### 9.2 Preference Pair 构造

同一个状态下采样多个动作：

```text
action_a -> reward_a
action_b -> reward_b
action_c -> reward_c
```

如果 `reward_a > reward_b`，就构造偏好对：

```text
chosen = action_a
rejected = action_b
```

这可以用于 DPO / IPO / KTO 等偏好优化方法。

### 9.3 GRPO / RL 后训练

也可以对同一状态采样一组候选动作，用仿真器计算每个动作的 reward，然后通过组内相对优势更新策略：

```text
prompt -> [action_1, action_2, action_3, action_4]
simulator -> [reward_1, reward_2, reward_3, reward_4]
group advantage -> policy update
```

这种方式适合 Reflexion 场景，因为同一个状态天然可以生成多条候选参数调整轨迹。

### 9.4 多轮轨迹奖励

不仅看单轮 reward，还要看多轮累计效果：

```text
G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...
```

例如某一轮动作短期吞吐量略降，但降低了干扰，后续两轮整体 KPI 明显提升，这种动作不应该被简单判为负样本。

## 10. Reflexion 记忆机制

Reflexion 的关键是 memory 设计。Memory 不应该无限增长，而是要筛选对下一轮决策最有帮助的信息。

### 10.1 Memory 内容

```text
short_term_memory:
  最近几轮状态、动作、KPI、reward 和 reflection。

long_term_memory:
  在相似场景中验证有效的经验规则。

failure_memory:
  曾经导致 KPI 退化或约束违规的动作。

case_memory:
  典型网络问题和成功优化案例。
```

### 10.2 Memory 检索

当遇到新场景时，可以根据当前网络状态检索相似历史案例：

```text
当前状态 embedding
  -> 向量检索相似历史优化案例
  -> 取出有效 action 和 reflection
  -> 作为 Actor prompt 的上下文
```

这样 Reflexion Agent 不只是依赖当前 prompt，还可以复用历史优化经验。

## 11. 分布式训练与仿真加速

该项目有两个主要成本：模型训练成本和仿真评估成本。

### 11.1 模型训练优化

可以使用：

```text
LoRA / QLoRA:
  只训练 adapter，降低显存消耗。

Unsloth:
  加速 LoRA / QLoRA SFT 训练。

DeepSpeed ZeRO:
  切分优化器状态、梯度和参数。

FlashAttention:
  加速长上下文训练，因为 prompt 中包含历史轨迹和 KPI 表。

Gradient Checkpointing:
  用计算换显存，支持更长序列。
```

双机四卡场景下可以使用 torchrun：

```bash
torchrun \
  --nnodes=2 \
  --nproc_per_node=2 \
  --node_rank=0 \
  --master_addr=<master_ip> \
  --master_port=29500 \
  train.py
```

另一台机器设置 `node_rank=1`。

### 11.2 仿真并行

后训练需要大量调用仿真器，因此仿真也要并行化：

```text
scenario-level parallelism:
  不同网络场景并行运行。

candidate-level parallelism:
  同一状态下多个候选 action 并行评估。

round-level cache:
  对相同状态和相同 action 的仿真结果做缓存。

Ray / multiprocessing:
  将仿真任务分发到多个 CPU worker 或多台机器。
```

如果使用 ns-3 这类仿真器，通常将仿真任务封装成可批量调用的 worker；如果使用自研 system-level simulator，则可以进一步向量化计算 KPI。

## 12. 项目难点与解决方案

### 难点一：LLM 输出必须可执行

自然语言输出不能直接进入仿真器，因此必须设计严格 JSON Schema，并通过 teacher model 和 SFT 让模型学会稳定输出。

解决方案：

```text
- Teacher model 生成规范 response。
- Pydantic / JSON Schema 做格式校验。
- 输出非法时触发 repair agent 或重新采样。
- SFT 数据中加入格式修复样本。
```

### 难点二：单轮优化不代表长期最优

无线网络参数之间有耦合关系，单轮提升可能导致后续退化。

解决方案：

```text
- 使用多轮累计 reward。
- 保存历史 action-KPI 对应关系。
- 通过 Reflexion 总结短期收益和长期风险。
- 清洗跨轮样本，学习从失败动作到改进动作的转换。
```

### 难点三：仿真成本高

每个候选动作都要运行仿真，后训练成本较高。

解决方案：

```text
- 并行运行多个场景和候选动作。
- 缓存相同 state-action 的结果。
- 先用轻量 surrogate model 预筛候选动作。
- 对高价值样本再运行高精度仿真。
```

### 难点四：参数约束复杂

无线网络参数有工程范围和耦合约束，不能任意调整。

解决方案：

```text
- 在 prompt 中显式提供参数范围。
- 使用 action validator 拦截非法动作。
- reward 中惩罚约束违规。
- 训练数据中过滤越界和高风险样本。
```

## 13. 面试总结话术

可以在面试中这样介绍：

> 这个项目主要是构建一个面向大规模无线网络的参数优化智能体。我先搭建通信网络仿真环境，模拟多小区、多用户和多业务流量下的网络状态，并采集吞吐量、SINR、PRB 利用率、切换失败率、边缘用户速率等 KPI。然后将网络参数优化建模为多轮序列决策问题，state 是当前网络状态和历史优化轨迹，action 是发射功率、天线下倾角、CIO、切换门限、调度策略等参数调整，reward 来自仿真后 KPI 的改善情况。
>
> 在智能体设计上，我基于 Reflexion 框架实现 Actor、Evaluator、Reflector 和 Memory。Actor 根据当前 KPI 和历史 reflection 生成参数调整动作，Evaluator 调用仿真器得到新 KPI 和 reward，Reflector 分析本轮动作为什么有效或失败，并把经验写入 memory，供下一轮优化使用。这样模型可以通过历史 LLM 输出和网络性能之间的对应关系不断反思，逐步提升参数优化效果。
>
> 在训练层面，我先用 teacher model 生成 SFT 数据，保证 response 是严格 JSON 格式，包含 diagnosis、actions、expected_effect、risk 和 constraints_check 等字段，使模型先学会规范输出和基础网络优化逻辑。之后基于 Reflexion 的多轮轨迹做后训练：不仅使用同一轮的高 reward 样本，还会清洗不同轮之间的失败-反思-改进样本，构造更多高质量训练数据。后训练可以使用 DPO / GRPO 等方法，让模型偏向选择真正能提升 KPI、满足约束并能持续改进的参数动作。
>
> 项目的核心价值在于把 LLM 从单轮建议生成器变成了一个可以在仿真环境中持续试错、反思和改进的网络优化智能体。相比传统规则优化，它能利用历史案例和多轮反馈处理更复杂的参数耦合；相比普通 LLM 问答，它的输出是可执行、可验证、可通过仿真 reward 闭环优化的。
