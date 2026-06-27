# LLM & Multi-Modal RL Post-Training 面试深度准备指南

> 基于 verl-omni / verl / vllm-omni 三大框架的深度分析，面向 LLM 算法实习面试

---

## 目录

1. [项目全景与技术栈概览](#1-项目全景与技术栈概览)
2. [verl 核心架构深度理解](#2-verl-核心架构深度理解)
3. [verl-omni 多模态 RL 扩展](#3-verl-omni-多模态-rl-扩展)
4. [vllm-omni 推理引擎架构](#4-vllm-omni-推理引擎架构)
5. [RL 算法原理与实现细节](#5-rl-算法原理与实现细节)
6. [分布式训练与系统优化](#6-分布式训练与系统优化)
7. [多轮对话与 Agent 训练](#7-多轮对话与-agent-训练)
8. [Reward 设计与工程实践](#8-reward-设计与工程实践)
9. [三项目对照与技术选型](#9-三项目对照与技术选型)
10. [面试深挖点与考察方向](#10-面试深挖点与考察方向)
11. [项目经验包装建议](#11-项目经验包装建议)
12. [附录：关键代码位置速查](#12-附录关键代码位置速查)

---

## 1. 项目全景与技术栈概览

### 1.1 三大项目关系

```
┌─────────────────────────────────────────────────────────────────┐
│                          verl-omni                               │
│   多模态 & 扩散模型 RL 训练框架                                    │
│   (Diffusion, Omni-modal, Unified Understand+Gen)               │
├─────────────────────────────────────────────────────────────────┤
│                           │ 构建于                               │
│                           ▼                                      │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                         verl                              │   │
│  │      文本 LLM RL 训练框架 (PPO, GRPO, DPO, etc.)          │   │
│  │      HybridFlow 架构，Single Controller 模式              │   │
│  └──────────────────────────────────────────────────────────┘   │
│                           │ 使用                                 │
│                           ▼                                      │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                      vllm-omni                            │   │
│  │   多模态推理引擎 (Text, Image, Video, Audio Generation)   │   │
│  │   扩展 vLLM 支持扩散模型 & 全模态生成                      │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### 1.2 各项目定位对比

| 维度 | verl | verl-omni | vllm-omni |
|------|------|-----------|-----------|
| **定位** | 文本 LLM RL 训练 | 多模态生成 RL 训练 | 多模态推理服务 |
| **输入模态** | Text, Vision-Language | Text, Image, Video, Audio | Text, Image, Video, Audio |
| **输出模态** | Text | Image, Video, Audio, Text | Text, Image, Video, Audio |
| **模型架构** | Transformer (AR) | Diffusion + AR + Unified | AR + Diffusion |
| **训练算法** | PPO, GRPO, DPO, RLOO, etc. | FlowGRPO, DanceGRPO, DPO, DiffusionNFT | N/A (推理) |
| **推理引擎** | vLLM, SGLang | vLLM-Omni | vLLM-Omni (核心) |
| **训练后端** | FSDP, Megatron, VeOmni | FSDP, VeOmni | N/A |
| **关键创新** | 3D-HybridEngine | Diffusion RL Pipeline | Multi-Stage Orchestrator |

### 1.3 技术栈全景

```
训练框架层:
├── verl (核心)
│   ├── Single Controller (Ray)
│   ├── Hybrid Engine (Actor + Rollout 共置)
│   ├── Training Backend: FSDP / Megatron / VeOmni
│   └── Rollout Backend: vLLM / SGLang / HF
│
├── verl-omni (扩展)
│   ├── Diffusion Pipeline Adapters (8种)
│   ├── Diffusion Loss Functions (7种)
│   ├── Reward Loop (Visual, Multi-reward)
│   ├── Agent Loop (Diffusion Agent)
│   └── Rollout Correction (IS/RS)
│
推理引擎层:
└── vllm-omni
    ├── Multi-Stage Orchestrator
    ├── AR Stage (GPUARWorker)
    ├── Diffusion Stage (DiffusionEngine)
    ├── Generation Stage (GPUGenerationWorker)
    ├── 40+ Diffusion Models
    └── 60+ AR Models
```

---

## 2. verl 核心架构深度理解

### 2.1 HybridFlow 设计思想

**核心论文**: HybridFlow (arXiv:2409.19256)

**架构核心**: Single Controller 模式

```
┌─────────────────────────────────────────────────────────────────┐
│                    Controller (单进程 Driver)                     │
│                                                                  │
│  for batch in dataloader:                                       │
│      rollout = actor.generate(prompt)                           │
│      ref_logprob = ref.compute_logprob(rollout)                 │
│      values = critic.compute_values(rollout)                    │
│      rewards = reward.compute_scores(rollout)                   │
│      advantages = compute_advantages(values, rewards)           │
│      actor.update(advantages)                                   │
│      critic.update(values)                                      │
└─────────────────────────────────────────────────────────────────┘
                              │
            ┌─────────────────┼─────────────────┐
            ▼                 ▼                 ▼
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │ Actor Workers │  │Critic Workers│  │Reward Workers│
    │  (多GPU)      │  │  (多GPU)      │  │  (多GPU)     │
    └──────────────┘  └──────────────┘  └──────────────┘
```

**为什么选择 Single Controller?**

| 特性 | Single Controller (verl) | Multi Controller (DeepSpeed-Chat) |
|------|-------------------------|-----------------------------------|
| 控制逻辑 | 单进程，简单易调试 | 多进程，需要同步 |
| 代码复用 | 高，计算与控制解耦 | 低，耦合严重 |
| 通信开销 | 额外的数据传输 | 计算本地化 |
| 灵活性 | 高，易于扩展新算法 | 低，改动成本大 |

### 2.2 核心组件详解

#### DataProto - 数据传输协议

**文件**: `verl/protocol.py`

```python
class DataProto:
    """
    统一的数据传输格式
    - batch: TensorDict - tensor数据 (input_ids, attention_mask, etc.)
    - non_tensor_batch: dict - 非tensor数据 (原始文本, metadata)
    """
```

**关键设计**:
- 支持自动 padding 到指定 divisor（适配不同并行度）
- 支持 split/concat 操作用于数据分发
- 与 Ray WorkerGroup 配合实现透明的数据分发与收集

**面试考察点**: DataProto 如何处理不同长度的序列？为什么要 padding？

#### WorkerGroup 与资源管理

```python
# 三种 WorkerGroup 对应 PPO 的三个核心模型
actor_rollout_ref_wg  # Actor + Rollout + Reference 共置
critic_wg            # Critic 模型
reward_wg            # Reward 模型
```

**共置(Colocation)策略**:
- Actor 与 Rollout 共置: 使用 NCCL 快速权重传输
- Actor 与 Reference 共置: 支持高效的 LoRA PPO（reference 就是 base model）

### 2.3 训练后端对比

| 后端 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| FSDP | 简单易用，PyTorch 原生 | 通信开销大 | 中小规模模型 |
| FSDP2 | 更好的内存效率，可组合 | 较新，生态不完善 | 推荐使用 |
| Megatron-LM | 高效的 3D 并行 | 复杂，需要修改模型代码 | 大规模模型(>100B) |

**FSDP 原理**:
```
Forward: AllGather 参数 -> 计算 -> 丢弃非本地参数
Backward: AllGather 参数 -> 计算 -> ReduceScatter 梯度
```

**Megatron 的 3D 并行**:
- **TP (Tensor Parallel)**: 单层内的矩阵切分
- **PP (Pipeline Parallel)**: 层间切分
- **DP (Data Parallel)**: 数据并行

---

## 3. verl-omni 多模态 RL 扩展

### 3.1 核心设计理念

**为什么需要 verl-omni?**

多模态生成 RL 训练与文本 LLM RL 不仅在模型结构上不同，在 I/O 模式、计算特性和运行时瓶颈上也有本质差异：

1. **I/O 模式差异**:
   - 文本 LLM: 自回归 token 生成，输入输出都是 token 序列
   - 扩散模型: 迭代去噪过程，输入是噪声+条件，输出是图像/视频/音频

2. **计算特性差异**:
   - 文本 LLM: 计算密集型，主要瓶颈在 attention
   - 扩散模型: 内存密集型，需要存储中间激活

3. **训练算法差异**:
   - 文本 LLM: PPO/GRPO 使用 token-level probability ratio
   - 扩散模型: FlowGRPO/DanceGRPO 需要处理连续空间的概率流

### 3.2 支持的模型类型

**三大模型家族**:

1. **扩散生成模型** (Image, Video, Audio):
   - Qwen-Image: Text → Image
   - Wan2.2: Text → Video
   - SD3.5: Text → Image

2. **统一理解+生成模型**:
   - BAGEL: Text + Image 理解与生成
   - HunyuanImage-3.0: Text + Image

3. **全模态模型**:
   - Qwen3-Omni: Text / Image / Video / Audio

### 3.3 核心算法支持

| 算法 | Trainer Type | Loss Class | Advantage | 适用模型 |
|------|--------------|------------|-----------|----------|
| **FlowGRPO** | policy_gradient | `FlowGRPOLoss` | `compute_flow_grpo_outcome_advantage` | Qwen-Image, SD3.5, BAGEL |
| **FlowGRPO + CPS/SDE** | policy_gradient | `FlowGRPOLoss` | Same + SDE noise | Qwen-Image |
| **Flow-DPPO** | policy_gradient | `FlowDPPOLoss` | Same | Qwen-Image |
| **MixGRPO** | policy_gradient | `FlowGRPOLoss` | Same (with MixGRPO sampling) | Qwen-Image |
| **GRPO-Guard** | policy_gradient | `GRPOGuardLoss` | Same (with mean drift) | Qwen-Image |
| **DanceGRPO** | policy_gradient | `FlowGRPOLoss` | Same (video) | Wan2.2 |
| **DPO** | direct_preference | `DPOLoss` | N/A (pair-based) | Qwen-Image, SD3.5 |
| **DiffusionNFT** | direct_preference | `DiffusionNFTLoss` | Group advantage -> reward prob | Qwen-Image |
| **GSPO** | policy_gradient | verl PPO loss | verl GAE | Qwen3-Omni Thinker |

### 3.4 FlowGRPO 算法详解

**核心思想**: 将 GRPO 的组内相对比较思想扩展到扩散模型的连续空间

**算法流程**:
```
1. 对每个 prompt，采样 n 个图像形成一个 group
2. 计算每个图像的 reward (如 OCR 准确率、美学评分)
3. 组内归一化得到 advantage: A_i = (r_i - mean(r_group)) / std(r_group)
4. 使用 flow matching 的 loss 训练模型
```

**关键实现** (`verl_omni/trainer/diffusion/diffusion_algos.py`):

```python
@register_diffusion_loss("flow_grpo")
class FlowGRPOLoss(DiffusionLossFn):
    def compute_loss(self, model_output, data, ...):
        # 1. 计算 velocity field 的 KL 散度
        # 2. 使用 advantage 加权
        # 3. PPO-style clipping
```

**面试深挖点**: FlowGRPO 与标准 GRPO 的核心区别是什么？

### 3.5 Pipeline Adapter 设计

**文件**: `verl_omni/pipelines/model_base.py`

```python
class DiffusionModelBase(ABC):
    """基于注册表的抽象基类"""
    
    @staticmethod
    def register(architecture, algorithm):
        """注册装饰器"""
        def decorator(cls):
            _registry[(architecture, algorithm)] = cls
            return cls
        return decorator
    
    @abstractmethod
    def build_scheduler(self):
        """构建扩散调度器"""
        
    @abstractmethod
    def set_timesteps(self, num_inference_steps):
        """设置时间步"""
        
    @abstractmethod
    def prepare_model_inputs(self, ...):
        """准备模型输入"""
        
    @abstractmethod
    def forward_and_sample_previous_step(self, ...):
        """前向传播并采样前一步"""
```

**8 种 Pipeline Adapter**:
1. `qwen_image_flow_grpo` - Qwen-Image + FlowGRPO
2. `qwen_image_mix_grpo` - Qwen-Image + MixGRPO
3. `qwen_image_dpo` - Qwen-Image + DPO
4. `qwen_image_diffusion_nft` - Qwen-Image + DiffusionNFT
5. `bagel_flow_grpo` - BAGEL + FlowGRPO
6. `sd3_flow_grpo` - SD3.5 + FlowGRPO
7. `sd3_dpo` - SD3.5 + DPO
8. `wan22_dance_grpo` - Wan2.2 + DanceGRPO

### 3.6 Rollout Correction (实验性)

**文件**: `verl_omni/trainer/diffusion/rollout_correction.py`

**问题**: 扩散模型的 rollout 生成与训练之间存在 off-policy gap

**解决方案**:

1. **Bypass 模式**: 跳过 old-log-prob 重计算，直接使用 rollout log-probs
2. **Decoupled 模式**: 重计算 old log-probs 并使用 IS 校正

```python
# Importance Sampling (IS) 校正
w_i = π_new(x_i) / π_old(x_i)
advantage = w_i * advantage_i

# Rejection Sampling (RS) 校正
if w_i < threshold:
    reject sample
```

---

## 4. vllm-omni 推理引擎架构

### 4.1 核心设计: Multi-Stage Orchestrator

**架构图**:
```
┌─────────────────────────────────────────────────────────────────┐
│                     AsyncOmniEngine                             │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    Orchestrator                           │   │
│  │  (Background Thread with own asyncio loop)               │   │
│  │                                                          │   │
│  │  Request ──> Stage 0 ──> Stage 1 ──> Stage 2 ──> Output  │   │
│  │           (AR Stage)  (Diffusion)  (Vocoder)             │   │
│  └──────────────────────────────────────────────────────────┘   │
│                              │                                   │
│            ┌─────────────────┼─────────────────┐                │
│            ▼                 ▼                 ▼                │
│    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐        │
│    │  Stage Pool 0 │  │  Stage Pool 1 │  │  Stage Pool 2 │        │
│    │  (AR Worker)  │  │(Diffusion Eng)│  │(Gen Worker)   │        │
│    └──────────────┘  └──────────────┘  └──────────────┘        │
└─────────────────────────────────────────────────────────────────┘
```

**为什么需要多阶段架构?**

1. **异构计算**: AR 阶段用 KV Cache，Diffusion 阶段用 step-based 执行
2. **资源隔离**: 不同阶段可以分配不同的 GPU 资源
3. **灵活组合**: 支持任意数量和类型的 stage

### 4.2 Diffusion Engine 设计

**文件**: `vllm_omni/diffusion/diffusion_engine.py`

**核心特性**:
- Step-based 执行循环
- 独立的调度器 (RequestScheduler / StepScheduler)
- 支持批量处理
- 支持 abort 和超时处理

**扩散模型 Pipeline 接口**:
```python
class SupportsStepExecution(Protocol):
    def prepare_encode(self, ...):
        """准备编码"""
        
    def denoise_step(self, ...):
        """去噪步骤"""
        
    def step_scheduler(self, ...):
        """步骤调度"""
        
    def post_decode(self, ...):
        """后处理解码"""
```

### 4.3 与 verl-omni 的集成

**关键集成点**:

1. **Custom Pipeline Worker Extension**:
   - `vLLMOmniColocateWorkerExtension` - 用于 Actor+Rollout 共置
   - 支持 LoRA 管理、内存管理

2. **Log Probability 返回**:
   - `DiffusionOutput` 包含 `trajectory_latents` 和 `trajectory_log_probs`
   - 用于 RL 训练中的 advantage 计算

3. **Weight Sync**:
   - 通过 `collective_rpc` 支持 sleep/wake 模式
   - 支持异步权重同步

**RL Flow**:
```
verl-omni trainer
  → Ray actor: vLLMOmniHttpServer (uses AsyncOmni internally)
    → Orchestrator 提交到 AR stage (text/token generation)
    → Forward output 到 diffusion stage (image/video generation)
    → DiffusionOutput with latents + log_probs 返回
  → verl-omni 计算 rewards, 更新模型
```

---

## 5. RL 算法原理与实现细节

### 5.1 PPO (Proximal Policy Optimization)

**核心公式**:
```
L^CLIP(θ) = E[min(r_t(θ)A_t, clip(r_t(θ), 1-ε, 1+ε)A_t)]
其中 r_t(θ) = π_θ(a|s) / π_θ_old(a|s)
```

**verl 实现要点** (`verl/trainer/ppo/core_algos.py`):

```python
# 1. 计算 ratio
ratio = torch.exp(log_prob - old_log_prob)

# 2. 双端裁剪 (Dual-Clip PPO)
pg_losses1 = -advantages * ratio
pg_losses2 = -advantages * torch.clamp(ratio, 1-cliprange_low, 1+cliprange_high)

# 3. 下界裁剪：当 advantage<0 时，防止 ratio 过大导致过度惩罚
pg_losses3 = -advantages * clip_ratio_c  # clip_ratio_c 默认 3.0
```

**GAE (Generalized Advantage Estimation)**:
```python
# 核心递推公式
δ_t = r_t + γ * V(s_{t+1}) - V(s_t)
A_t = δ_t + γλ * δ_{t+1} + (γλ)^2 * δ_{t+2} + ...
```

**面试深挖点**:
1. **为什么需要 PPO 的 clip 机制？** 防止 policy 更新过大导致训练不稳定
2. **clip_ratio 的选择？** 通常 0.2，太小学习慢，太大不稳定
3. **GAE 中 γ 和 λ 的作用？** γ 控制折扣，λ 控制 bias-variance tradeoff
4. **Dual-Clip 是什么？** 对负 advantage 加上界，防止 ratio 过大时过度惩罚好样本

### 5.2 GRPO (Group Relative Policy Optimization)

**核心思想**: 无需 Critic 模型，通过组内相对比较计算 advantage

**算法流程**:
```
1. 对每个 prompt，采样 n 个 response 形成一个 group
2. 计算每个 response 的 reward
3. 组内归一化得到 advantage: A_i = (r_i - mean(r_group)) / std(r_group)
4. 用 advantage 更新 policy
```

**verl 实现** (`verl/trainer/ppo/core_algos.py`):
```python
@register_adv_est(AdvantageEstimator.GRPO)
def compute_grpo_outcome_advantage(token_level_rewards, response_mask, index, ...):
    scores = token_level_rewards.sum(dim=-1)  # 每个 response 的总 reward
    
    # 按 prompt 分组
    for i in range(bsz):
        id2score[index[i]].append(scores[i])
    
    # 组内归一化
    for idx in id2score:
        id2mean[idx] = torch.mean(torch.stack(id2score[idx]))
        id2std[idx] = torch.std(torch.stack(id2score[idx]))
    
    # 计算 advantage
    for i in range(bsz):
        scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
```

**GRPO vs PPO 对比**:
| 特性 | PPO | GRPO |
|------|-----|------|
| Critic 模型 | 需要 | 不需要 |
| 内存占用 | 高（需要存储 Critic） | 低 |
| 采样效率 | 单样本 | 需要多个样本形成 group |
| 适用场景 | 通用 | 更适合 outcome reward |

**面试必问**: GRPO 的 advantage 为什么要除以 std？

答：除以 std 实现**自适应归一化**，使得不同难度问题的 advantage scale 一致。如果不除 std，简单问题的 reward 差异小导致 advantage 小，学习信号弱。

**DrGRPO 的改进**:
```python
# DrGRPO 去掉了 std normalization，消除长度偏差
scores[i] = scores[i] - id2mean[index[i]]  # 不除 std
loss_agg_mode = "seq-mean-token-sum-norm"   # 使用全局常数归一化
```

### 5.3 其他重要算法

#### RLOO (REINFORCE Leave-One-Out)
```python
# 每个样本的 baseline 是其他样本的均值
baseline_i = (sum(scores) - scores[i]) / (n-1)
advantage_i = scores[i] - baseline_i
```

#### DAPO (Dynamic Sampling Policy Optimization)
**关键改进**:
1. **动态采样**: 过滤全对/全错的 group，只保留有区分度的样本
2. **Clip-Higher**: 放宽上界 clip，鼓励探索
3. **Token-level Loss**: 避免长度偏差

#### REINFORCE++
```python
# 使用折扣回报作为 advantage
returns = discounted_cumsum(rewards, gamma)
advantages = whiten(returns)  # 白化处理
```

### 5.4 KL 散度控制

**两种方式**:

1. **KL Penalty in Reward**:
```python
reward = base_reward - beta * KL(policy || reference)
```

2. **KL Loss**:
```python
loss = policy_loss + kl_coef * KL(policy || reference)
```

**KL 计算方式** (`verl/trainer/ppo/core_algos.py`):
```python
# k1: 精确 KL
kl = log_prob - ref_log_prob

# k2: 近似 KL (MSE)
kl = 0.5 * (log_prob - ref_log_prob)^2

# k3: low variance KL
# 更稳定的估计
```

**Adaptive KL Controller**:
```python
class AdaptiveKLController:
    def update(self, current_kl, n_steps):
        proportional_error = clip(current_kl / target_kl - 1, -0.2, 0.2)
        mult = 1 + proportional_error * n_steps / horizon
        self.value *= mult
```

**面试深挖**: 为什么需要 KL 控制？
- 防止 reward hacking：模型可能找到 reward 函数的漏洞
- 保持生成质量：避免退化成只生成高 reward 但无意义的文本
- 稳定训练：防止 policy 更新过大

### 5.5 扩散模型 RL 算法

#### FlowGRPO 详细实现

**文件**: `verl_omni/trainer/diffusion/diffusion_algos.py`

```python
@register_diffusion_loss("flow_grpo")
class FlowGRPOLoss(DiffusionLossFn):
    def compute_loss(self, model_output, data, ...):
        # 1. 获取 velocity field prediction
        v_pred = model_output["velocity"]
        
        # 2. 计算 target velocity (from flow matching)
        v_target = compute_target_velocity(data)
        
        # 3. 计算 KL 散度
        kl_loss = F.mse_loss(v_pred, v_target, reduction='none')
        
        # 4. 使用 advantage 加权
        advantages = data["advantages"]
        
        # 5. PPO-style clipping
        ratio = torch.exp(-kl_loss)
        clipped_ratio = torch.clamp(ratio, 1 - cliprange, 1 + cliprange)
        
        loss = -torch.min(ratio * advantages, clipped_ratio * advantages)
        return loss.mean()
```

**面试深挖**: FlowGRPO 如何处理连续空间的概率比？

答：FlowGRPO 使用 velocity field 的 KL 散度作为 proxy，而不是直接计算概率比。这是因为扩散模型在连续空间操作，无法直接计算离散 token 的概率比。

#### DanceGRPO (视频生成)

**核心创新**: 将 GRPO 扩展到视频生成的时序维度

```python
# 视频的 advantage 计算
# 不仅考虑单帧质量，还考虑时序一致性
advantage = frame_reward + temporal_consistency_reward
```

---

## 6. 分布式训练与系统优化

### 6.1 3D-HybridEngine

**核心创新**: Actor 和 Rollout 共用同一组 GPU，通过 weight resharding 避免冗余

```
训练阶段:                  推理阶段:
┌─────────────┐           ┌─────────────┐
│ FSDP/Megatron│           │   vLLM      │
│  Actor 权重   │    ───>   │  Rollout 权重 │
│  DP 分布      │  reshard  │  TP 分布      │
└─────────────┘           └─────────────┘
```

**关键优化**:
1. **权重传输**: 使用 NCCL 而非内存拷贝
2. **内存复用**: 训练和推理共享显存空间
3. **通信重叠**: 计算与通信重叠

**面试考察点**:
- resharding 的具体实现？
- 为什么不直接用两组 GPU？

### 6.2 Ray 分布式执行

**Single Controller 模式**:

```python
# Ray ResourcePool 管理 GPU 资源
resource_pool = RayResourcePool(
    num_nodes=4,
    num_gpus_per_node=8,
    strategy="STRICT_PACK"  # 节点内紧凑调度
)

# WorkerGroup 管理分布式 worker
worker_group = RayWorkerGroup(
    resource_pool=resource_pool,
    worker_cls=ActorRolloutRefWorker
)

# 数据分发
data = DataProto(...)
worker_group.execute("train_batch", data)  # 自动分发到各 worker
```

**Dispatch 模式**:
| 模式 | 描述 |
|------|------|
| `RANK_ZERO` | 只发送到 rank 0 |
| `ONE_TO_ALL` | 发送相同数据到所有 worker |
| `DP_COMPUTE` | 按 DP rank 分割数据 |
| `DP_COMPUTE_PROTO` | 按 DP rank 分割 DataProto |

### 6.3 vLLM/SGLang 集成

**Rollout 后端选择**:

| 后端 | 特点 | 适用场景 |
|------|------|----------|
| vLLM | 成熟稳定，PagedAttention | 通用场景 |
| SGLang | 高效的多轮对话，RadixAttention | Agent/多轮训练 |
| HF Transformers | 简单，调试方便 | 测试/小规模 |

**vLLM 的 PagedAttention**:
```python
# 核心思想：KV Cache 分页管理
# 类似操作系统的虚拟内存
- 按需分配 KV Cache 块
- 支持 dynamic batching
- 内存碎片整理
```

**SGLang 的 RadixAttention**:
```python
# 核心思想：前缀共享
# 多个请求共享相同的 prompt 前缀的 KV Cache
- 自动检测公共前缀
- 减少重复计算
- 特别适合多轮对话
```

### 6.4 性能优化技巧

#### 序列长度平衡
```python
# verl/utils/seqlen_balancing.py
# 问题：不同样本长度差异大，导致 GPU 负载不均
# 解决：按长度排序，均匀分配到不同 GPU

def get_seqlen_balanced_partitions(lengths, num_partitions):
    # 贪心算法：每次将最长序列分配给当前总长度最小的分区
```

#### 序列打包 (Sequence Packing)
```python
# 将多个短序列打包成一个长序列
# 需要修改 attention mask 避免跨序列 attention
```

#### 梯度累积
```python
# 用小 batch 模拟大 batch
for micro_batch in micro_batches:
    loss = forward(micro_batch) / num_micro_batches
    loss.backward()
optimizer.step()
```

### 6.5 权重同步机制

**Checkpoint Engine**:
| Engine | 描述 |
|--------|------|
| `NCCLCheckpointEngine` | NCCL 权重传输 |
| `HCCLCheckpointEngine` | 华为 HCCL for NPU |
| `NIXLCheckpointEngine` | NVIDIA NIXL |
| `MooncakeCheckpointEngine` | Mooncake checkpoint |

**Weight Sync Flow**:
```
1. 训练完成，Actor 权重在 FSDP 分布
2. CheckpointEngine 收集所有权重
3. 通过 NCCL 传输到 Rollout Engine
4. Rollout Engine 更新权重
5. 开始下一轮 rollout
```

---

## 7. 多轮对话与 Agent 训练

### 7.1 多轮 Rollout 架构

**核心挑战**:
1. 多轮交互需要维护对话状态
2. 每轮可能调用外部工具
3. 需要正确处理 token 级别的 loss mask

**verl 的多轮实现** (`verl/workers/rollout/sglang_rollout`):

```python
# 核心流程
for turn in conversation:
    # 1. LLM 生成回复（可能包含 tool_call）
    response = llm.generate(messages)
    
    # 2. 解析 tool_call 并执行
    if has_tool_call(response):
        tool_result = execute_tool(tool_call)
        messages.append(tool_result)
    
    # 3. 继续生成直到结束
```

**Delta-based Tokenization**:
```python
# 关键：只对 assistant 生成的 token 计算 loss
prev = tokenizer.apply_chat_template(messages[:i], add_generation_prompt=True)
curr = tokenizer.apply_chat_template(messages[:i+1])
token_ids = tokenizer.encode(curr[len(prev):])  # 只取增量
loss_mask = [1] * len(token_ids)
```

**面试必问**: 为什么用 delta-based tokenization？
- 直接 tokenize 完整消息无法区分哪些 token 是 assistant 生成的
- 不同角色的 token 需要不同的 loss mask
- 避免 system/user prompt 参与 loss 计算

### 7.2 Tool Integration

**BaseTool 接口** (`verl/tools/base_tool.py`):
```python
class BaseTool:
    async def create(self, instance_id) -> tuple[str, ToolResponse]:
        """创建工具实例"""
        
    async def execute(self, instance_id, parameters) -> tuple[ToolResponse, float, dict]:
        """执行工具，返回(结果, step_reward, metrics)"""
        
    async def calc_reward(self, instance_id) -> float:
        """计算工具相关的 reward"""
        
    async def release(self, instance_id) -> None:
        """释放工具资源"""
```

**Function Tool 简化注册**:
```python
@function_tool
def get_weather(city: str) -> dict:
    """Get the current weather for a city.
    
    Args:
        city: The city to look up, e.g. "Tokyo" or "San Francisco".
    """
    return {"temperature_c": 17.3, "condition": "drizzle"}
```

### 7.3 Agent 训练的特殊考虑

**多轮 Reward 设计**:
```
方案1: Outcome Reward - 只在最后给 reward
方案2: Step Reward - 每步工具调用给 reward
方案3: 混合 - 结合 outcome 和 step reward
```

**Context Length 管理**:
```python
# 多轮对话容易超出 context window
# 解决方案：
1. 截断历史消息
2. 压缩推理内容（如 Qwen3 的 reasoning）
3. 使用更长的 context 模型
```

**训练稳定性**:
```python
# 多轮训练的挑战
1. 轨迹长度差异大 -> 需要序列长度平衡
2. 工具调用失败率高 -> 需要超时和重试机制
3. Reward 稀疏 -> 需要 shaped reward
```

---

## 8. Reward 设计与工程实践

### 8.1 Reward 类型

#### 1. Rule-based Reward (Verifiable Reward)
```python
# 数学题：答案是否正确
def compute_score(solution_str, ground_truth):
    answer = extract_answer(solution_str)
    return 1.0 if match(answer, ground_truth) else 0.0

# 代码题：是否通过测试用例
def compute_score(code, test_cases):
    return 1.0 if run_tests(code, test_cases) else 0.0
```

#### 2. Model-based Reward
```python
# 使用 Reward Model 打分
reward = reward_model(input_ids, attention_mask)
```

#### 3. Hybrid Reward
```python
# 组合多种 reward
reward = alpha * rule_reward + (1-alpha) * model_reward
```

### 8.2 verl 的 Reward Manager

**文件**: `verl/workers/reward_manager/naive.py`

```python
class NaiveRewardManager:
    def __call__(self, data: DataProto) -> torch.Tensor:
        # 支持多种 reward 来源
        # 1. 直接使用 RM score
        if "rm_scores" in data.batch:
            return data.batch["rm_scores"]
        
        # 2. 使用自定义 compute_score 函数
        for sample in data:
            score = self.compute_score(response, ground_truth)
            reward_tensor[i, -1] = score  # 放在最后一个 token
        
        return reward_tensor
```

### 8.3 verl-omni 的视觉 Reward

**文件**: `verl_omni/reward_loop/reward_manager/visual.py`

```python
class VisualRewardManager:
    """单 reward 函数的视觉 reward 管理器"""
    
    def __call__(self, prompts, images):
        # 支持异步计算
        # 支持多种视觉 reward: HPSv3, GenRM-OCR, UnifiedReward
```

**MultiVisualRewardManager**:
```python
class MultiVisualRewardManager:
    """多 reward 聚合管理器"""
    
    def __call__(self, prompts, images):
        # 加权聚合多个 reward
        total_reward = sum(w_i * r_i for w_i, r_i in zip(weights, rewards))
```

### 8.4 内置 Reward Scorer

**verl-omni 支持的视觉 reward**:
| Scorer | 描述 |
|--------|------|
| `HPSv3Reward` | 人类偏好评分 (0-10) |
| `GenRM-OCR` | 基于 VLM 的 OCR 评分 |
| `UnifiedReward` | 多维度评分 |
| `JPEGCompressibility` | JPEG 压缩率评分 |
| `HTTPScorerClient` | HTTP 远程评分 |

**verl 支持的文本 reward**:
| Scorer | 描述 |
|--------|------|
| `GSM8K` | 数学推理评分 |
| `MathVerify` | 数学验证 |
| `Geo3K` | 几何评分 |
| `PrimeCode` | 代码执行评分 |

### 8.5 数学 Reward 实现细节

**答案提取** (`verl/utils/reward_score/math_reward.py`):
```python
def last_boxed_only_string(string):
    """提取 LaTeX boxed 中的答案"""
    idx = string.rfind("\\boxed")
    # 处理嵌套括号
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                break
```

**答案匹配**:
```python
def is_equiv(str1, str2):
    """数学等价性判断"""
    # 1. 标准化处理
    ss1 = strip_string(str1)  # 去空格、统一格式
    ss2 = strip_string(str2)
    
    # 2. 数值比较（处理浮点数）
    try:
        return abs(float(ss1) - float(ss2)) < 1e-6
    except:
        return ss1 == ss2
```

---

## 9. 三项目对照与技术选型

### 9.1 核心差异对比

| 维度 | verl | verl-omni | vllm-omni |
|------|------|-----------|-----------|
| **目标** | 文本 LLM RL 训练 | 多模态生成 RL 训练 | 多模态推理服务 |
| **输入** | Text, VLM | Text, Image, Video, Audio | Text, Image, Video, Audio |
| **输出** | Text | Image, Video, Audio | Text, Image, Video, Audio |
| **模型** | Transformer (AR) | Diffusion + AR | AR + Diffusion |
| **训练** | PPO, GRPO, DPO, etc. | FlowGRPO, DanceGRPO, etc. | N/A |
| **推理** | vLLM, SGLang | vLLM-Omni | vLLM-Omni (核心) |
| **后端** | FSDP, Megatron | FSDP, VeOmni | N/A |
| **创新** | 3D-HybridEngine | Diffusion RL Pipeline | Multi-Stage Orchestrator |

### 9.2 技术选型指南

**场景 1: 文本 LLM RL 训练**
- 选择: **verl**
- 原因: 成熟稳定，支持多种算法，社区活跃

**场景 2: 图像生成模型 RL 训练**
- 选择: **verl-omni**
- 原因: 专门针对扩散模型优化，支持 FlowGRPO 等算法

**场景 3: 视频生成模型 RL 训练**
- 选择: **verl-omni**
- 原因: 支持 DanceGRPO，专门处理时序一致性

**场景 4: 多模态推理服务**
- 选择: **vllm-omni**
- 原因: 高效的多阶段架构，支持流式输出

**场景 5: Agent 训练**
- 选择: **verl** + SGLang
- 原因: SGLang 的 RadixAttention 适合多轮对话

### 9.3 架构演进路径

```
verl (文本 LLM)
    │
    ├──> verl-omni (多模态生成)
    │        │
    │        └──> 支持更多模型 (HunyuanImage-3.0, etc.)
    │
    └──> vllm-omni (多模态推理)
             │
             └──> 支持更多模态 (3D, Robotics, etc.)
```

---

## 10. 面试深挖点与考察方向

### 10.1 算法理解深度

**Q1: PPO 的 clip 机制具体是怎么工作的？**

标准回答：
```
PPO 的核心是限制 policy 更新幅度。ratio = π_new/π_old 表示新旧策略的概率比。

当 advantage > 0（好的 action）：
- 我们希望增大 ratio，但不能超过 1+ε
- clip(ratio, 1-ε, 1+ε) 的上界是 1+ε

当 advantage < 0（差的 action）：
- 我们希望减小 ratio，但不能低于 1-ε
- Dual-clip 进一步加下界 c，防止 ratio 过大时过度惩罚

最终 loss 取两者最小值，确保更新保守。
```

**Q2: GRPO 为什么不需要 Critic？有什么 trade-off？**

标准回答：
```
GRPO 不需要 Critic 因为：
1. 使用组内相对比较代替绝对价值估计
2. baseline 是同组其他样本的均值

Trade-off：
优点：节省内存，实现简单
缺点：
1. 需要更多采样（每个 prompt 需要 n 个 response）
2. 只适用于 outcome reward，不适用于 process reward
3. 组内方差大时估计不稳定
```

**Q3: FlowGRPO 与标准 GRPO 的核心区别是什么？**

标准回答：
```
核心区别在于概率空间：
1. 标准 GRPO: 离散 token 空间，可以直接计算概率比
2. FlowGRPO: 连续空间（velocity field），无法直接计算概率比

FlowGRPO 的解决方案：
1. 使用 velocity field 的 KL 散度作为 proxy
2. 通过 flow matching 的 target velocity 计算 loss
3. 使用 PPO-style clipping 限制更新幅度

这样既保留了 GRPO 的组内比较思想，又适应了连续空间的特性。
```

### 10.2 系统设计能力

**Q4: 如何设计一个高效的 RL 训练系统？**

考察点：
```
1. 计算与控制分离
   - 控制流单进程，简单易调试
   - 计算流多进程，充分利用 GPU

2. 资源调度
   - 支持模型共置节省内存
   - 支持弹性资源分配

3. 通信优化
   - 使用 NCCL 进行 GPU 通信
   - 计算与通信重叠

4. 容错机制
   - Checkpoint 保存与恢复
   - 训练过程监控
```

**Q5: 如何处理大规模模型的训练？**

考察点：
```
1. 并行策略选择
   - TP: 单层内切分（通信密集）
   - PP: 层间切分（有 pipeline bubble）
   - DP: 数据并行（通信较少）

2. 内存优化
   - 混合精度训练
   - 梯度检查点
   - CPU Offload

3. 通信优化
   - 梯度压缩
   - 异步通信
   - 通信计算重叠
```

**Q6: vLLM-Omni 的多阶段架构解决了什么问题？**

标准回答：
```
问题：多模态模型（如 Qwen3-Omni）包含异构的计算阶段：
1. AR 阶段：文本生成，使用 KV Cache
2. Diffusion 阶段：图像生成，step-based 执行
3. Vocoder 阶段：音频生成，非 AR 架构

如果用单一引擎处理，会有以下问题：
1. 无法针对不同阶段优化
2. 资源分配不灵活
3. 难以支持流式输出

vLLM-Omni 的解决方案：
1. Multi-Stage Orchestrator：独立管理每个阶段
2. Stage Pool：每个阶段有自己的 worker pool
3. Stage-to-Stage Transfer：高效的数据传递
```

### 10.3 工程实践能力

**Q7: 如何调试 RL 训练中的问题？**

标准回答：
```
1. 数值检查
   - 监控 reward 分布
   - 检查 loss 曲线
   - 观察 KL 散度

2. 可视化
   - 生成样本质量
   - attention 可视化
   - 梯度分布

3. 常见问题
   - Reward Hacking: 模型找到 reward 漏洞
   - 训练不稳定: 降低学习率，增加 clip
   - 模式坍塌: 增加 entropy bonus
```

**Q8: 如何设计一个好的 Reward 函数？**

标准回答：
```
1. 明确目标
   - 什么是"好"的输出？
   - 如何量化这个目标？

2. 避免漏洞
   - 测试边界情况
   - 考虑对抗样本

3. 信号强度
   - 不能太稀疏（全是 0 或 1）
   - 不能太密集（失去区分度）

4. 可验证性
   - Rule-based > Model-based
   - 但 Model-based 更灵活
```

### 10.4 前沿技术理解

**Q9: DAPO 相比 GRPO 有什么改进？**

标准回答：
```
1. 动态采样 (Dynamic Sampling)
   - 过滤全对/全错的 group
   - 只保留有区分度的样本
   - 提高训练效率

2. Clip-Higher
   - 放宽上界 clip (如从 0.2 到 0.28)
   - 鼓励探索，避免 entropy collapse

3. Token-level Loss
   - 使用 token 级别的 loss 而非 sequence 级别
   - 避免长度偏差

4. 实验结果
   - 在 AIME 2024 上达到 50 分
   - 超过 DeepSeek-R1-Zero-32B
```

**Q10: Agent RL 面临的主要挑战是什么？**

标准回答：
```
1. Credit Assignment
   - 多轮交互中，哪一步贡献了最终 reward？
   - 解决：step reward / reward shaping

2. 探索效率
   - 工具调用空间巨大
   - 解决：curriculum learning / demonstration

3. 训练稳定性
   - 轨迹长度差异大
   - 工具调用可能失败
   - 解决：robust reward design

4. 评估困难
   - 开放式任务难以自动评估
   - 解决：多维度评估指标
```

**Q11: 扩散模型 RL 与文本 LLM RL 的核心区别是什么？**

标准回答：
```
1. 概率空间
   - 文本 LLM: 离散 token 空间，概率可直接计算
   - 扩散模型: 连续空间，需要 flow matching

2. 训练目标
   - 文本 LLM: 最大化 token-level probability ratio
   - 扩散模型: 最小化 velocity field 的 KL 散度

3. Reward 设计
   - 文本 LLM: 通常在序列末尾给 reward
   - 扩散模型: 需要图像级别的 reward（如美学评分）

4. Rollout 方式
   - 文本 LLM: 自回归生成
   - 扩散模型: 迭代去噪

5. 训练稳定性
   - 扩散模型更难训练，因为：
     - 连续空间的梯度估计方差大
     - 需要处理不同时间步的权重
```

---

## 11. 项目经验包装建议

### 11.1 如何描述项目经验

**如果你只是学习了代码**:
```
"我深入研究了 verl/verl-omni 框架的源码实现，理解了其 HybridFlow 架构设计，
包括单控制器模式、FSDP/Megatron 训练后端集成、vLLM/SGLang 推理
引擎集成等核心组件。通过分析其 PPO、GRPO、FlowGRPO 等算法实现，深入理解了
LLM/多模态模型后训练的技术栈。"
```

**如果你做过相关实验**:
```
"基于 verl/verl-omni 框架，我在 [任务] 上进行了 RL 训练实验。主要工作包括：
1. 设计了 [reward 函数]，解决了 [具体问题]
2. 优化了 [训练配置]，提升了 [具体指标]
3. 分析了 [训练过程]，发现了 [具体 insight]"
```

### 11.2 面试展示要点

**1. 技术深度**
- 不要只说"用了 PPO"，要说清楚 PPO 的 clip 机制、GAE 计算
- 不要只说"分布式训练"，要说清楚 FSDP 的 AllGather/ReduceScatter

**2. 工程能力**
- 描述你如何 debug 训练问题
- 描述你如何优化性能

**3. 系统思维**
- 解释为什么选择某个设计方案
- 讨论不同方案的 trade-off

**4. 前沿理解**
- 了解最新的算法（DAPO、FlowGRPO 等）
- 讨论 Agent RL 的发展方向

### 11.3 常见问题准备

**Q: 介绍一下 verl 的架构？**
```
verl 采用 HybridFlow 架构，核心是单控制器模式：
1. 控制流单进程，实现 RL 算法逻辑
2. 计算流多进程，支持 FSDP/Megatron
3. 通过 WorkerGroup 抽象，实现透明的分布式调用
4. 支持模型共置，节省内存和通信
```

**Q: PPO 和 GRPO 怎么选？**
```
选择依据：
1. 有 Critic 模型 -> PPO
2. 只有 outcome reward -> GRPO
3. 内存受限 -> GRPO
4. 需要 process reward -> PPO

实际上 GRPO 在数学/代码任务上效果很好，
因为这些任务有明确的正确性判断。
```

**Q: 如何处理多轮对话的 RL 训练？**
```
关键技术：
1. Delta-based tokenization：只对 assistant 生成的 token 算 loss
2. 工具集成：BaseTool 接口支持异步工具调用
3. Context 管理：处理超长对话历史
4. Reward 设计：outcome + step reward 结合
```

**Q: verl-omni 如何扩展 verl 支持多模态？**
```
主要扩展点：
1. Pipeline Adapter：针对不同模型+算法组合的适配器
2. Diffusion Loss：FlowGRPO、DanceGRPO 等扩散模型专用 loss
3. Reward Loop：支持视觉 reward 和多 reward 聚合
4. Agent Loop：支持扩散模型的 agent 式 rollout
5. Rollout Correction：处理 off-policy gap
```

**Q: vLLM-Omni 的多阶段架构如何工作？**
```
核心组件：
1. Orchestrator：后台线程，管理请求生命周期
2. Stage Pool：每个阶段的 worker 池，支持负载均衡
3. Stage-to-Stage Transfer：高效的数据传递

工作流程：
1. 请求进入 Orchestrator
2. Orchestrator 将请求路由到 Stage 0 (AR)
3. Stage 0 完成后，结果传递到 Stage 1 (Diffusion)
4. Stage 1 完成后，结果返回给用户
```

---

## 12. 附录：关键代码位置速查

### 12.1 verl 核心代码

| 功能 | 文件路径 | 关键行号 |
|------|----------|----------|
| 核心算法 | `verl/trainer/ppo/core_algos.py` | 1-2487 |
| Ray Trainer | `verl/trainer/ppo/ray_trainer.py` | - |
| Worker 定义 | `verl/workers/engine_workers.py` | 76-761 |
| Rollout 实现 | `verl/workers/rollout/vllm_rollout/` | - |
| Reward Manager | `verl/workers/reward_manager/` | - |
| 数据处理 | `verl/utils/dataset/rl_dataset.py` | - |
| 工具接口 | `verl/tools/base_tool.py` | - |
| 协议定义 | `verl/protocol.py` | - |
| 配置管理 | `verl/base_config.py` | - |
| 主入口 | `verl/trainer/main_ppo.py` | 1-183 |

### 12.2 verl-omni 核心代码

| 功能 | 文件路径 | 关键行号 |
|------|----------|----------|
| 主入口 | `verl_omni/trainer/main_diffusion.py` | 33, 48, 101 |
| Policy Gradient Trainer | `verl_omni/trainer/diffusion/ray_diffusion_trainer.py` | 847-1163 |
| Direct Preference Trainer | `verl_omni/trainer/diffusion/ray_diffusion_trainer.py` | 1165-1553 |
| 算法配置 | `verl_omni/trainer/config/algorithm.py` | 28-59 |
| Loss 注册表 | `verl_omni/trainer/diffusion/diffusion_algos.py` | 50-1051 |
| FlowGRPO Loss | `verl_omni/trainer/diffusion/diffusion_algos.py` | 268-358 |
| Flow-DPPO Loss | `verl_omni/trainer/diffusion/diffusion_algos.py` | 361-463 |
| DPO Loss | `verl_omni/trainer/diffusion/diffusion_algos.py` | 590-778 |
| DiffusionNFT Loss | `verl_omni/trainer/diffusion/diffusion_algos.py` | 781-1010 |
| Advantage Estimator | `verl_omni/trainer/diffusion/diffusion_algos.py` | 190-265 |
| Worker 类 | `verl_omni/workers/engine_workers.py` | 97-996 |
| Pipeline Base | `verl_omni/pipelines/model_base.py` | 28-255 |
| Pipeline Registry | `verl_omni/pipelines/__init__.py` | 1-41 |
| Agent Loop Worker | `verl_omni/agent_loop/diffusion_agent_loop.py` | 85-371 |
| Rollout Correction | `verl_omni/trainer/diffusion/rollout_correction.py` | 1-202 |
| Visual Reward Manager | `verl_omni/reward_loop/reward_manager/visual.py` | 25-103 |
| Multi Reward Manager | `verl_omni/reward_loop/reward_manager/multi.py` | 49-175 |
| Model Config | `verl_omni/workers/config/diffusion/model.py` | 37-181 |
| Actor Config | `verl_omni/workers/config/diffusion/actor.py` | 38-191 |
| Rollout Config | `verl_omni/workers/config/diffusion/rollout.py` | 37-201 |
| Hydra Main Config | `verl_omni/trainer/config/diffusion_trainer.yaml` | 1-297 |
| Qwen3-Omni Patches | `verl_omni/models/transformers/qwen3_omni_thinker.py` | 1-177 |
| QwenImage Patches | `verl_omni/models/diffusers/qwen_image.py` | 1-87 |
| RL Dataset | `verl_omni/utils/dataset/rl_dataset.py` | 38-122 |
| Reward Scorers | `verl_omni/utils/reward_score/` | 7 files |
| Build Config | `pyproject.toml` | 1-157 |

### 12.3 vllm-omni 核心代码

| 功能 | 文件路径 | 关键行号 |
|------|----------|----------|
| Package Init | `vllm_omni/__init__.py` | 1-63 |
| Monkey-patches | `vllm_omni/patch.py` | 1-417 |
| Engine Types | `vllm_omni/engine/__init__.py` | 60-131 |
| Async Engine | `vllm_omni/engine/async_omni_engine.py` | 187-327 |
| Orchestrator | `vllm_omni/engine/orchestrator.py` | 202-375 |
| Stage Pool | `vllm_omni/engine/stage_pool.py` | 47-80 |
| Stage Runtime | `vllm_omni/engine/stage_runtime.py` | 1-100 |
| CLI Args | `vllm_omni/engine/arg_utils.py` | 91-105 |
| Diffusion Engine | `vllm_omni/diffusion/diffusion_engine.py` | 101-120 |
| Diffusion Registry | `vllm_omni/diffusion/registry.py` | 22-80+ |
| Diffusion Interface | `vllm_omni/diffusion/models/interface.py` | 23-102 |
| Model Registry (AR) | `vllm_omni/model_executor/models/registry.py` | 8-393 |
| Omni Config | `vllm_omni/config/omni_config.py` | 1-100 |
| Stage Config | `vllm_omni/config/stage_config.py` | - |
| Omni Entrypoint | `vllm_omni/entrypoints/omni.py` | 25-215 |
| AsyncOmni | `vllm_omni/entrypoints/async_omni.py` | 110-1105 |
| OmniBase | `vllm_omni/entrypoints/omni_base.py` | 98-654 |
| OpenAI API Server | `vllm_omni/entrypoints/openai/api_server.py` | 1-3436 |
| CLI Serve | `vllm_omni/entrypoints/cli/serve.py` | 77-902 |
| Input Data Types | `vllm_omni/inputs/data.py` | 23-357 |
| Output Types | `vllm_omni/outputs.py` | 12-436 |
| AR Worker | `vllm_omni/worker/gpu_ar_worker.py` | 24-128 |
| Generation Worker | `vllm_omni/worker/gpu_generation_worker.py` | 23-106 |
| verl-omni E2E Test | `tests/e2e/offline_inference/rlhf_test/test_verl_omni_e2e.py` | 1-588 |
| Worker Extension | `tests/e2e/offline_inference/custom_pipeline/worker_extension.py` | 1-77 |
| Deploy YAML | `vllm_omni/deploy/glm_image.yaml` | 1-85 |

---

## 参考资源

1. [HybridFlow 论文](https://arxiv.org/abs/2409.19256v2)
2. [verl 官方文档](https://verl.readthedocs.io/en/latest/)
3. [verl-omni 官方文档](https://verl-omni.readthedocs.io/en/latest/)
4. [vLLM-Omni 论文](https://arxiv.org/abs/2602.02204)
5. [PPO 论文](https://arxiv.org/abs/1707.06347)
6. [GRPO 论文](https://arxiv.org/pdf/2402.03300)
7. [DAPO 论文](https://dapo-sia.github.io/)
8. [Flow Matching 论文](https://arxiv.org/abs/2210.02747)
9. [FlowGRPO 论文](https://arxiv.org/abs/2505.05470)

---

*最后更新: 2026 年 6 月*

*本文档基于 verl-omni / verl / vllm-omni 项目源码分析，为 LLM 算法实习面试准备。*
