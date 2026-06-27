# verl-omni 学习增量笔记

> 基于 8x RTX 4090 复现过程中的增量学习记录
> 对比前两轮分析，记录新学到的点

---

## 目录

1. [Phase 1: SD3.5 Offline DPO 学习记录](#1-phase-1-sd35-offline-dpo-学习记录)
2. [Phase 2: SD3.5 FlowGRPO 学习记录](#2-phase-2-sd35-flowgrpo-学习记录)
3. [Phase 3: BAGEL FlowGRPO LoRA 学习记录](#3-phase-3-bagel-flowgrpo-lora-学习记录)
4. [Phase 4: Qwen-Image FlowGRPO LoRA 学习记录](#4-phase-4-qwen-image-flowgrpo-lora-学习记录)
5. [工程实践增量知识点](#5-工程实践增量知识点)
6. [算法理解增量知识点](#6-算法理解增量知识点)
7. [系统设计增量知识点](#7-系统设计增量知识点)

---

## 1. Phase 1: SD3.5 Offline DPO 学习记录

### 1.1 环境搭建增量

**新增知识点**: 4090 的 CUDA 兼容性

```
前两轮认知：
- 4090 支持 CUDA 12.x
- 需要安装对应版本的 PyTorch

增量认知：
- 4090 (Ada Lovelace) 支持 FA2 但 FA3 支持有限
- 需要设置 DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA
- vLLM 回退到 SDPA 时性能会有下降
```

**代码位置**: `docs/start/install.md:76`

```bash
# 4090 需要的环境变量
export DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA
```

### 1.2 DPO 算法理解增量

**新增知识点**: Offline vs Online DPO 的本质区别

```
前两轮认知：
- DPO 使用 chosen/rejected pair
- Offline DPO 使用预计算的数据
- Online DPO 使用实时生成的数据

增量认知：
- Offline DPO 的核心问题：分布偏移 (distribution shift)
  - 训练数据的分布可能与当前 policy 不一致
  - 导致学习到的 policy 可能不是最优的

- Online DPO 的解决方案：
  - 使用当前 policy 生成 chosen/rejected pair
  - 通过 reward 函数实时评分
  - 保持 on-policy 训练

- verl-omni 的实现：
  - Offline: 直接从数据集加载 pair
  - Online: 使用 rollout 生成 pair，reward 函数评分
  - 代码：verl_omni/trainer/diffusion/ray_diffusion_trainer.py:1165-1553
```

**新增知识点**: DPO Beta 的作用

```
前两轮认知：
- DPO beta 控制 KL 约束强度
- beta 越大，约束越强

增量认知：
- beta 的具体影响：
  - beta=100.0 (默认): 较强的 KL 约束
  - beta 越小，policy 越容易偏离 reference
  - beta 越大，policy 越接近 reference

- 在扩散模型中的特殊性：
  - 扩散模型的 KL 散度计算与 LLM 不同
  - 使用 velocity field 的 KL 散度
  - beta 需要根据具体任务调整

- 调参建议：
  - 从 beta=100.0 开始
  - 如果训练不稳定，增大 beta
  - 如果学习太慢，减小 beta
```

### 1.3 LoRA 微调增量

**新增知识点**: LoRA 在扩散模型中的应用

```
前两轮认知：
- LoRA 通过低秩分解减少参数量
- 适用于 Transformer 的注意力层

增量认知：
- 扩散模型的 LoRA 目标模块：
  - 注意力层: to_q, to_k, to_v, to_out.0
  - 交叉注意力: add_q_proj, add_k_proj, add_v_proj, to_add_out
  - MLP 层: img_mlp.net.0.proj, img_mlp.net.2, txt_mlp.net.0.proj, txt_mlp.net.2

- LoRA rank 的选择：
  - rank=16: 轻量级，适合 4090
  - rank=32: 平衡选择
  - rank=64: 更多参数，需要更多显存

- LoRA alpha 的作用：
  - alpha = rank * 2 是常见设置
  - alpha 控制 LoRA 的缩放因子
  - alpha/rank 越大，LoRA 的影响越大

- 代码位置：verl_omni/workers/config/diffusion/model.py:37-181
```

### 1.4 FSDP 配置增量

**新增知识点**: FSDP offload 的权衡

```
前两轮认知：
- param_offload 将参数卸载到 CPU
- optimizer_offload 将优化器状态卸载到 CPU

增量认知：
- offload 的性能影响：
  - param_offload: 每次前向/反向传播需要 PCIe 传输
    - PCIe 4.0 带宽: ~32 GB/s
    - 7B 模型 (14GB): ~0.44 秒传输时间
    - 性能损失: ~20-30%

  - optimizer_offload: Adam 状态在 CPU 上更新
    - Adam 状态: 2x 模型参数
    - 7B 模型: ~28GB Adam 状态
    - 更新时间: ~0.88 秒
    - 性能损失: ~10-15%

- 4090 的权衡：
  - 必须启用 offload（24GB 显存不足）
  - 接受性能损失
  - 通过减小 batch size 补偿

- 最佳实践：
  - 优先启用 optimizer_offload（影响较小）
  - 如果仍然 OOM，再启用 param_offload
  - 使用 bf16 减少内存占用
```

---

## 2. Phase 2: SD3.5 FlowGRPO 学习记录

### 2.1 FlowGRPO 算法增量

**新增知识点**: 连续空间的概率比计算

```
前两轮认知：
- FlowGRPO 使用 velocity field 的 KL 散度
- 将 ODE 转换为 SDE 引入随机性

增量认知：
- SDE 的数学原理：
  - ODE: dx = v(x, t) dt (确定性)
  - SDE: dx = [v(x, t) + noise] dt + sigma * dW (随机性)
  - noise 用于探索，sigma 控制噪声强度

- Log-probability 的计算：
  - 使用高斯分布的 log-prob
  - mean = v(x, t) * dt
  - variance = (sigma * sqrt(dt))^2
  - log_prob = -0.5 * ||x - mean||^2 / variance - 0.5 * log(variance)

- 关键实现细节：
  - samples 必须 upcast 到 float32（精度要求）
  - log_probs 在所有非 batch 维度上 mean pooling
  - 与 LLM 的 token-level log_probs 不同

- 代码位置：verl_omni/pipelines/schedulers/flow_match_sde.py:148-316
```

**新增知识点**: SDE Window 的作用

```
前两轮认知：
- SDE Window 只训练部分去噪步骤
- 减少训练成本

增量认知：
- SDE Window 的具体实现：
  - sde_window_size: 活跃的 SDE 步数（默认 2）
  - sde_window_range: 窗口起始范围（默认 [0,5]）
  - 从 10 步推理中随机选择 2 步训练

- 为什么有效：
  - 扩散模型的训练是迭代的
  - 不同步骤的梯度贡献不同
  - 早期步骤（大噪声）更重要
  - 晚期步骤（小噪声）可以跳过

- 性能提升：
  - 训练速度: 10 步 -> 2 步 = 5x 加速
  - 内存占用: 减少 ~80%（不需要存储所有步骤的激活）
  - 精度影响: 很小（实验验证）

- 代码位置：verl_omni/docs/algo/flowgrpo.md:19-20
```

### 2.2 Advantage 计算增量

**新增知识点**: GRPO 的组内归一化细节

```
前两轮认知：
- GRPO 使用组内相对比较
- A_i = (r_i - mean(r_group)) / std(r_group)

增量认知：
- global_std vs per-group std：
  - per-group std: 每个 prompt group 独立计算 std
    - 优点：适应不同难度的问题
    - 缺点：如果 group 内 std 很小，advantage 会很大

  - global std: 使用整个 batch 的 std
    - 优点：advantage 更稳定
    - 缺点：可能忽略不同难度的差异

- DrGRPO 的改进：
  - 去掉 std normalization
  - A_i = r_i - mean(r_group)
  - 使用 loss_agg_mode="seq-mean-token-sum-norm" 补偿
  - 消除长度偏差

- 代码位置：verl_omni/trainer/diffusion/diffusion_algos.py:190-265
```

### 2.3 Reward 系统增量

**新增知识点**: 视觉 Reward 的设计

```
前两轮认知：
- OCR Reward 使用 VLM 生成文字转录
- 通过 Levenshtein 距离计算相似度

增量认知：
- OCR Reward 的实现细节：
  - 使用 Qwen3-VL-8B-Instruct 作为 VLM
  - 发送图像到 VLM，获取文字转录
  - 计算 Levenshtein 距离
  - Score = 1 - dist/len(ground_truth)
  - 幻觉惩罚：最多 1 个字符的容错

- 多 Reward 聚合：
  - MultiVisualRewardManager 支持多个 reward
  - 加权平均：combined_score = sum(w_i * score_i)
  - 失败的 sub-reward 贡献 0
  - 支持异步计算

- Reward 函数的选择：
  - OCR: 文字准确性
  - HPSv3: 美学评分（0-10）
  - UnifiedReward: 多维度评分（对齐、连贯、风格）
  - JPEG Compressibility: 图像复杂度

- 代码位置：
  - verl_omni/reward_loop/reward_manager/visual.py:25-103
  - verl_omni/reward_loop/reward_manager/multi.py:49-175
  - verl_omni/utils/reward_score/genrm_ocr.py:81-184
```

### 2.4 多卡资源分配增量

**新增知识点**: Resource Pool 的设计

```
前两轮认知：
- Actor 和 Rollout 共享 GPU
- Reward Model 可以使用独立 GPU

增量认知：
- Resource Pool 的实现：
  - Actor + Rollout: 使用一组 GPU（如 GPU 0-1）
  - Reward Model: 使用另一组 GPU（如 GPU 2）
  - 通过 Ray ResourcePool 管理

- 独立 Resource Pool 的优势：
  - 避免内存竞争
  - 支持异步 reward 计算
  - Reward 计算与 rollout 重叠

- 配置方式：
  - reward.reward_model.enable_resource_pool=True
  - trainer.n_gpus=3 (2 actor + 1 reward)
  - reward.reward_model.gpu_memory_utilization=0.9

- 性能对比：
  - 同步 reward: 420 秒/步
  - 异步 reward: 360 秒/步
  - 提升: ~14%

- 代码位置：verl_omni/docs/algo/async_reward.md
```

---

## 3. Phase 3: BAGEL FlowGRPO LoRA 学习记录

### 3.1 BAGEL 模型架构增量

**新增知识点**: Mixture-of-Transformers (MoT) 架构

```
前两轮认知：
- BAGEL 是统一多模态模型
- 支持理解和生成

增量认知：
- MoT 架构的特点：
  - 不同模态使用不同的 Transformer 路径
  - 生成路径: q_proj_moe_gen, k_proj_moe_gen, ...
  - 理解路径: 共享的 Transformer 层
  - 通过门控机制融合

- LoRA 微调的特殊性：
  - 只微调生成路径（moe_gen）
  - 不微调解码器（理解路径）
  - 保持理解能力，提升生成能力

- 为什么使用 float32 LoRA：
  - MoT 的门控机制对精度敏感
  - float32 避免数值不稳定
  - 牺牲一些内存换取稳定性

- 代码位置：verl_omni/pipelines/bagel_flowgrpo/
```

### 3.2 Pipeline Adapter 增量

**新增知识点**: 注册机制的设计

```
前两轮认知：
- Pipeline Adapter 适配不同模型
- 使用注册表管理

增量认知：
- 注册机制的实现：
  - DiffusionModelBase.register(architecture, algorithm)
  - 装饰器模式，自动注册到 _registry
  - 查找：_registry[(architecture, algorithm)]

- Pipeline Adapter 的职责：
  - build_scheduler(): 构建扩散调度器
  - set_timesteps(): 设置时间步
  - prepare_model_inputs(): 准备模型输入
  - forward_and_sample_previous_step(): 前向传播

- 8 种 Pipeline Adapter：
  1. qwen_image_flow_grpo
  2. qwen_image_mix_grpo
  3. qwen_image_dpo
  4. qwen_image_diffusion_nft
  5. bagel_flow_grpo
  6. sd3_flow_grpo
  7. sd3_dpo
  8. wan22_dance_grpo

- 如何添加新模型：
  1. 创建新的 pipeline 目录
  2. 实现 DiffusionModelBase 子类
  3. 使用 @register 装饰器
  4. 在 __init__.py 中导入

- 代码位置：verl_omni/pipelines/model_base.py:28-255
```

### 3.3 分布式训练增量

**新增知识点**: 8 卡训练的资源调度

```
前两轮认知：
- FSDP 支持分布式训练
- 需要配置 GPU 分组

增量认知：
- 8 卡的资源分配策略：
  - Actor + Rollout: 4 卡（GPU 0-3）
  - Reward Model: 4 卡（GPU 4-7）
  - FSDP: 4 路数据并行
  - Rollout: TP=2，2 路张量并行

- 内存预算（单卡 24GB）：
  - Actor 参数（offload 到 CPU）: ~0GB
  - Rollout 引擎: ~7-10GB（gpu_memory_utilization=0.4）
  - 激活值 + 开销: ~4-6GB
  - 总计: ~18-22GB（紧张但可行）

- OOM 处理优先级：
  1. Rollout OOM -> 增加 ROLLOUT_TP
  2. Reward OOM -> 增加 REWARD_TP
  3. Actor OOM -> 减少 ppo_micro_batch_size_per_gpu
  4. Log-prob OOM -> 减少 log_prob_micro_batch_size_per_gpu

- 性能优化：
  - 使用 bf16 减少内存
  - 启用 gradient checkpointing
  - 使用 sequence packing
```

---

## 4. Phase 4: Qwen-Image FlowGRPO LoRA 学习记录

### 4.1 Qwen-Image 模型增量

**新增知识点**: Qwen-Image 的架构特点

```
前两轮认知：
- Qwen-Image 是大型扩散模型
- 支持文本到图像生成

增量认知：
- 模型规模：
  - 参数量: 大型（具体未公开）
  - BF16 权重: ~40GB
  - 需要多卡 + offload 才能训练

- 架构特点：
  - 基于 Diffusers 的 Transformer
  - 支持 Ulysses 序列并行
  - 支持 Classifier-Free Guidance (CFG)

- CFG 的影响：
  - true_cfg_scale=1.0: 无 CFG
  - true_cfg_scale=4.0: 强 CFG
  - CFG 需要 2x 前向传播
  - 4090 上建议禁用 CFG（节省内存）

- 模型补丁：
  - verl_omni/models/diffusers/qwen_image.py
  - 修改 forward() 支持 Ulysses 注意力掩码
  - 支持序列并行训练
```

### 4.2 Rollout Correction 增量

**新增知识点**: Off-policy 问题的解决方案

```
前两轮认知：
- Rollout 和 Training 的精度不匹配
- 需要 Rollout Correction

增量认知：
- Off-policy 问题的来源：
  1. 精度不匹配：Rollout (BF16) vs Training (FP32)
  2. 模型更新滞后：Rollout 使用旧权重
  3. Attention 实现差异：vLLM vs PyTorch

- Bypass 模式：
  - 跳过 old_log_prob 重计算
  - 直接使用 rollout_log_prob 作为 old
  - PPO ratio 已经处理了 IS
  - 只使用 RS rejection sampling
  - 节省 ~20% 时间

- Decoupled 模式：
  - 重计算 old_log_prob（更准确但更慢）
  - 计算 IS weights: clamp(exp(old - rollout), low, high)
  - 计算 RS mask: 拒绝 log-ratio 超出阈值的样本
  - Combined: IS * RS 作为 loss 权限

- 监控指标：
  - rollout_corr/rollout_is_mean: IS 权重均值
  - rollout_corr/rollout_rs_seq_masked_fraction: 拒绝率（应 <10%）
  - rollout_corr/kl: KL(pi_rollout || pi_old)

- 代码位置：verl_omni/trainer/diffusion/rollout_correction.py
```

### 4.3 性能优化增量

**新增知识点**: MFU 和吞吐量优化

```
前两轮认知：
- MFU 衡量 GPU 利用率
- 需要优化以提高吞吐量

增量认知：
- MFU 计算：
  - MFU = 实际 FLOPS / 理论 FLOPS
  - 4090 理论 BF16 FLOPS: ~82.6 TFLOPS
  - 实际 MFU: ~30-50%（取决于配置）

- 吞吐量优化技巧：
  1. 减少 SDE Window: 10 步 -> 2 步 = 5x
  2. 异步 Reward: 420s -> 360s = 14%
  3. Rollout Correction Bypass: 节省 20%
  4. 使用 FSDP2: 更好的内存效率
  5. 序列打包: 减少 padding 开销

- 4090 的特殊考虑：
  - PCIe 带宽限制: ~32 GB/s
  - offload 性能损失: ~20-30%
  - 需要更小的 batch size
  - 接受较低的 MFU

- 性能对比：
  - H100 + 无 offload: ~0.08 images/GPU/s
  - 4090 + offload: ~0.02-0.03 images/GPU/s
  - 差距: ~3-4x（可接受）

- 代码位置：verl_omni/docs/algo/performance.md
```

---

## 5. 工程实践增量知识点

### 5.1 调试技巧增量

**新增知识点**: 训练指标的解读

```
前两轮认知：
- 监控 reward、loss、KL 散度
- 使用 wandb 可视化

增量认知：
- 关键诊断指标：
  1. actor/ratio_mean: PPO ratio 均值
     - 正常范围: 0.95-1.05
     - 如果远小于 1.0: 可能有精度问题
     - 如果远大于 1.0: policy 更新过大

  2. actor/pg_clipfrac: Clip 比例
     - 正常范围: 0.01-0.1
     - 如果太高 (>0.5): clip_ratio 太小
     - 如果太低 (<0.01): clip_ratio 太大

  3. zero_std_ratio: 零标准差比例
     - 正常范围: < 0.5
     - 如果 >0.5: reward 失去区分度

  4. rollout_probs_diff_mean: Rollout vs Actor 概率差异
     - 正常范围: < 0.005
     - 如果 >0.01: 有精度问题

- 代码位置：
  - verl_omni/trainer/diffusion/diffusion_metric_utils.py:25-95
  - verl/utils/debug/metrics.py:63-121
```

### 5.2 常见问题增量

**新增知识点**: 4090 特有的问题

```
前两轮认知：
- OOM 问题通过 offload 解决
- 精度问题通过设置 backend 解决

增量认知：
- 4090 特有问题：
  1. FA3 不支持
     - 症状：训练报错或结果异常
     - 解决：设置 DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA

  2. PCIe 带宽限制
     - 症状：offload 后速度很慢
     - 解决：减小 batch size，接受性能损失

  3. 内存碎片
     - 症状：即使 offload 也 OOM
     - 解决：使用 gradient checkpointing，减小 micro batch

  4. CUDA 版本兼容性
     - 症状：编译错误
     - 解决：使用 CUDA 12.1+，PyTorch 2.1+

- 调试流程：
  1. 检查 nvidia-smi 确认 GPU 状态
  2. 检查 CUDA 版本
  3. 检查环境变量
  4. 逐步减小 batch size
  5. 启用 offload
  6. 降低分辨率
```

---

## 6. 算法理解增量知识点

### 6.1 PPO vs GRPO 深度对比

**新增知识点**: 实际选择指南

```
前两轮认知：
- PPO 需要 Critic，GRPO 不需要
- GRPO 更适合 outcome reward

增量认知：
- 实际选择指南：
  1. 有 Critic 模型 -> PPO
     - 例如：有预训练的 value model
     - 优势：更准确的 advantage 估计

  2. 只有 outcome reward -> GRPO
     - 例如：数学题正确性、代码通过率
     - 优势：节省内存，实现简单

  3. 内存受限 -> GRPO
     - 例如：4090 等消费级 GPU
     - 优势：无需 Critic，节省 ~50% 内存

  4. 需要 process reward -> PPO
     - 例如：多步推理、Agent 训练
     - 优势：Critic 可以估计中间步骤的价值

- 在 verl-omni 中的应用：
  - 图像生成: GRPO（outcome reward 是图像质量）
  - 文本生成: PPO 或 GRPO
  - Agent 训练: PPO（需要 process reward）
```

### 6.2 扩散模型 RL 的特殊性

**新增知识点**: 连续空间的挑战

```
前两轮认知：
- 扩散模型在连续空间操作
- 需要 FlowGRPO 等特殊算法

增量认知：
- 连续空间的挑战：
  1. 概率比计算困难
     - 离散空间: ratio = π_new(a) / π_old(a)
     - 连续空间: 需要使用 KL 散度作为 proxy

  2. 探索效率低
     - 离散空间: 可以枚举所有 action
     - 连续空间: 需要 SDE 引入随机性

  3. 梯度方差大
     - 离散空间: 梯度方差可控
     - 连续空间: 需要 advantage clamping

- verl-omni 的解决方案：
  1. FlowGRPO: 使用 velocity field 的 KL 散度
  2. SDE: 引入随机性用于探索
  3. Advantage Clamping: 限制 advantage 范围 [-5, 5]
  4. SDE Window: 只训练部分步骤

- 与 LLM RL 的对比：
  - LLM: token-level probability，离散空间
  - 扩散: step-level velocity，连续空间
  - 核心差异: 概率比的计算方式
```

---

## 7. 系统设计增量知识点

### 7.1 Single Controller 架构增量

**新增知识点**: 实际实现细节

```
前两轮认知：
- Single Controller 模式
- 控制流单进程，计算流多进程

增量认知：
- Ray 的实际使用：
  - TaskRunner 是 Ray remote actor
  - WorkerGroup 管理分布式 worker
  - ResourcePool 管理 GPU 资源

- 数据分发机制：
  - DataProto 是统一数据格式
  - 支持 split/concat 操作
  - 自动 padding 到指定 divisor

- Dispatch 模式：
  - RANK_ZERO: 只发送到 rank 0
  - ONE_TO_ALL: 发送相同数据到所有 worker
  - DP_COMPUTE: 按 DP rank 分割数据
  - DP_COMPUTE_PROTO: 按 DP rank 分割 DataProto

- 错误处理：
  - Worker 崩溃时，Ray 会自动重启
  - 训练状态通过 checkpoint 保存
  - 支持 resume from checkpoint

- 代码位置：
  - verl/single_controller/ray/base.py
  - verl/protocol.py
```

### 7.2 Hybrid Engine 增量

**新增知识点**: 权重同步机制

```
前两轮认知：
- Actor 和 Rollout 共享 GPU
- 通过 weight resharding 避免冗余

增量认知：
- 权重同步的实现：
  1. 训练阶段: FSDP 分布式训练
  2. 同步阶段: 收集所有权重
  3. 推理阶段: 传输到 vLLM engine
  4. 更新阶段: vLLM 更新权重

- Checkpoint Engine：
  - NCCLCheckpointEngine: 使用 NCCL 传输
  - 支持异步传输
  - 支持 LoRA fast-path

- 性能优化：
  - 权重传输与计算重叠
  - 使用 bucketed transfer
  - 使用 ZMQ IPC 通信

- 4090 的特殊考虑：
  - PCIe 带宽限制
  - 需要更小的 bucket size
  - 接受较长的同步时间

- 代码位置：
  - verl_omni/trainer/diffusion/ray_diffusion_trainer.py:1089-1091
  - verl/checkpoint_engine/
```

---

## 附录: 学习里程碑

### A.1 Phase 1 完成标准

- [ ] 环境搭建完成
- [ ] 单卡训练跑通
- [ ] 理解 DPO 算法实现
- [ ] 掌握基本监控（wandb）
- [ ] 记录训练指标和生成样本

### A.2 Phase 2 完成标准

- [ ] 理解 FlowGRPO 算法原理
- [ ] 掌握在线 RL 训练流程
- [ ] 理解 Reward 系统设计
- [ ] 训练曲线和生成样本
- [ ] 超参数调优经验

### A.3 Phase 3 完成标准

- [ ] 理解统一多模态模型架构
- [ ] 掌握多卡分布式训练
- [ ] 理解 Pipeline Adapter 设计
- [ ] 训练曲线和生成样本
- [ ] 内存优化经验

### A.4 Phase 4 完成标准

- [ ] 完整复现 verl-omni 核心流程
- [ ] 理解 Qwen-Image 模型架构
- [ ] 掌握性能优化技巧
- [ ] 训练曲线和生成样本
- [ ] 工程落地经验总结

---

*最后更新: 2026 年 6 月*

*本文档在复现过程中持续更新，记录增量学习点。*
