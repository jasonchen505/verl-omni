# verl-omni 8x RTX 4090 复现计划

> 基于实际硬件资源（8x RTX 4090 24GB）的完整复现方案

---

## 目录

1. [资源评估与可行性分析](#1-资源评估与可行性分析)
2. [分阶段复现计划](#2-分阶段复现计划)
3. [Phase 1: SD3.5 Offline DPO (单卡)](#3-phase-1-sd35-offline-dpo-单卡)
4. [Phase 2: SD3.5 FlowGRPO (3卡)](#4-phase-2-sd35-flowgrpo-3卡)
5. [Phase 3: BAGEL FlowGRPO LoRA (8卡)](#5-phase-3-bagel-flowgrpo-lora-8卡)
6. [Phase 4: Qwen-Image FlowGRPO LoRA (8卡)](#6-phase-4-qwen-image-flowgrpo-lora-8卡)
7. [环境配置指南](#7-环境配置指南)
8. [常见问题与解决方案](#8-常见问题与解决方案)
9. [学习路径与里程碑](#9-学习路径与里程碑)

---

## 1. 资源评估与可行性分析

### 1.1 硬件资源

| 资源 | 规格 | 可用量 |
|------|------|--------|
| GPU | RTX 4090 | 8 卡 |
| 单卡 VRAM | 24GB | 192GB 总计 |
| GPU 架构 | Ada Lovelace | 支持 FA2，有限 FA3 |
| CUDA 版本 | 12.x | 满足要求 |
| 互联 | PCIe 4.0 | 带宽有限 |

### 1.2 模型内存需求

| 模型 | 参数量 | BF16 权重 | 训练内存 | 4090 可行性 |
|------|--------|-----------|----------|-------------|
| SD3.5-Medium | ~2B | ~4GB | ~8GB | ✅ 完全可行 |
| BAGEL-7B-MoT | 7B | ~14GB | ~28GB | ⚠️ 需要 LoRA + Offload |
| Qwen-Image | 大型 | ~40GB | ~80GB | ⚠️ 需要 LoRA + 多卡 + Offload |
| Qwen3-Omni-30B | 30B (3B active) | ~60GB | ~120GB | ❌ 不可行 |
| Qwen2.5-VL-3B | 3B | ~6GB | ~12GB | ✅ 作为 Reward Model |
| Qwen3-VL-8B | 8B | ~16GB | ~32GB | ⚠️ 需要 TP=2 |

### 1.3 复现方案选择

**推荐方案（按可行性排序）**:

| 优先级 | 方案 | GPU 数量 | 模型 | 算法 | 预期效果 |
|--------|------|----------|------|------|----------|
| 1 | Phase 1 | 1 | SD3.5-Medium | Offline DPO | 学习基础流程 |
| 2 | Phase 2 | 3 | SD3.5-Medium | FlowGRPO | 学习在线 RL |
| 3 | Phase 3 | 8 | BAGEL-7B | FlowGRPO LoRA | 学习多模态 |
| 4 | Phase 4 | 8 | Qwen-Image | FlowGRPO LoRA | 完整复现 |

---

## 2. 分阶段复现计划

### 总体时间线

```
Week 1-2: Phase 1 - SD3.5 Offline DPO
          - 环境搭建
          - 单卡跑通 DPO 流程
          - 理解 DPO 算法实现

Week 3-4: Phase 2 - SD3.5 FlowGRPO
          - 3 卡在线 RL 训练
          - 理解 FlowGRPO 算法
          - 学习 Reward 设计

Week 5-6: Phase 3 - BAGEL FlowGRPO LoRA
          - 8 卡多模态训练
          - 理解 Unified 模型
          - 学习 LoRA 微调

Week 7-8: Phase 4 - Qwen-Image FlowGRPO LoRA
          - 8 卡完整复现
          - 性能优化
          - 实验分析
```

### 每阶段学习目标

| 阶段 | 技术学习 | 代码理解 | 实验能力 |
|------|----------|----------|----------|
| Phase 1 | DPO 算法、LoRA 原理 | 数据流、训练循环 | 单卡训练、指标监控 |
| Phase 2 | FlowGRPO、SDE、Advantage | Rollout、Reward 系统 | 在线 RL、超参调优 |
| Phase 3 | 多模态模型、FSDP | Pipeline Adapter、多卡通信 | 多卡训练、内存优化 |
| Phase 4 | 完整 RL 流程、性能优化 | 系统架构、工程落地 | 完整复现、问题排查 |

---

## 3. Phase 1: SD3.5 Offline DPO (单卡)

### 3.1 目标

- 搭建 verl-omni 开发环境
- 理解 DPO 算法实现
- 在单卡 4090 上跑通训练流程
- 学习基本的监控和调试

### 3.2 环境准备

```bash
# 1. 创建 conda 环境
conda create -n verl-omni python=3.12
conda activate verl-omni

# 2. 安装 PyTorch (CUDA 12.x)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 3. 安装 verl-omni
cd /data/home/yizhou/verl-omni
pip install -e ".[gpu]"
pip install -e ".[vllm-omni,train,dev]"

# 4. 验证安装
python -c "import verl_omni; print(verl_omni.__version__)"
python -c "import vllm_omni; print(vllm_omni.__version__)"
```

### 3.3 原始脚本分析

**原始脚本**: `examples/dpo_trainer/run_sd35_medium_offline_dpo_lora.sh`

| 参数 | 原始值 | 4090 适配值 | 说明 |
|------|--------|-------------|------|
| NUM_GPUS | 1 | 1 | 单卡即可 |
| train_batch_size | 16 | 8 | 减小 batch 节省内存 |
| ppo_micro_batch_size_per_gpu | 8 | 4 | 减小 micro batch |
| lora_rank | 32 | 16 | 减小 LoRA rank |
| lora_alpha | 64 | 32 | 对应调整 alpha |
| num_inference_steps | 10 | 10 | 保持不变 |
| resolution | 512 | 384 | 降低分辨率 |

### 3.4 适配后的脚本

```bash
#!/bin/bash
# run_sd35_medium_offline_dpo_lora_4090.sh
# Phase 1: SD3.5 Offline DPO on single RTX 4090

set -x

# 基础配置
MODEL_PATH="stabilityai/stable-diffusion-3.5-medium"
LORA_RANK=16
LORA_ALPHA=32

# 训练配置（适配 4090）
TRAIN_BATCH_SIZE=8
PPO_MINI_BATCH_SIZE=4
PPO_MICRO_BATCH_SIZE_PER_GPU=4
LR=2e-4

# 图像配置
RESOLUTION=384
NUM_INFERENCE_STEPS=10

# 输出目录
OUTPUT_DIR="output/sd35_medium_offline_dpo_lora_4090"
mkdir -p $OUTPUT_DIR

# 启动训练
python -m verl_omni.trainer.main_diffusion \
    algorithm=direct_preference \
    model.algorithm=dpo \
    model.type=diffusion_dpo_model \
    model.external_lib=verl_omni.pipelines.sd3_dpo \
    model_path=${MODEL_PATH} \
    model.lora_rank=${LORA_RANK} \
    model.lora_alpha=${LORA_ALPHA} \
    model.lora_target_modules=['to_q','to_k','to_v','to_out.0','add_q_proj','add_k_proj','add_v_proj','to_add_out'] \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.actor.lr=${LR} \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.rollout.pipeline.height=${RESOLUTION} \
    actor_rollout_ref.rollout.pipeline.width=${RESOLUTION} \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=${NUM_INFERENCE_STEPS} \
    actor_rollout_ref.rollout.pipeline.guidance_scale=4.0 \
    algorithm.dpo_beta=100.0 \
    algorithm.trainer_type=direct_preference \
    algorithm.sample_source=offline \
    trainer.total_epochs=300 \
    trainer.total_training_steps=100 \
    trainer.save_freq=50 \
    trainer.test_freq=20 \
    trainer.val_before_train=True \
    trainer.logger=['console','wandb'] \
    trainer.project_name=verl-omni-4090 \
    trainer.experiment_name=sd35_offline_dpo \
    output_dir=${OUTPUT_DIR} \
    2>&1 | tee ${OUTPUT_DIR}/train.log
```

### 3.5 学习重点

**代码阅读顺序**:
1. `verl_omni/trainer/main_diffusion.py` - 入口点，理解 Hydra 配置
2. `verl_omni/trainer/diffusion/ray_diffusion_trainer.py` - 训练循环
3. `verl_omni/trainer/diffusion/diffusion_algos.py` - DPO Loss 实现
4. `verl_omni/pipelines/sd3_dpo/` - SD3.5 Pipeline Adapter

**关键概念**:
- DPO 的 chosen/rejected pair 如何构造
- Offline vs Online DPO 的区别
- LoRA 如何节省内存
- FSDP 如何分布式训练

### 3.6 预期产出

- [ ] 环境搭建完成
- [ ] 单卡训练跑通
- [ ] 理解 DPO 算法实现
- [ ] 掌握基本监控（wandb）
- [ ] 记录训练指标和生成样本

---

## 4. Phase 2: SD3.5 FlowGRPO (3卡)

### 4.1 目标

- 理解 FlowGRPO 算法原理
- 学习在线 RL 训练流程
- 理解 Reward 系统设计
- 掌握多卡资源分配

### 4.2 原始脚本分析

**原始脚本**: `examples/flowgrpo_trainer/run_sd35_medium_ocr_lora.sh`

| 参数 | 原始值 | 4090 适配值 | 说明 |
|------|--------|-------------|------|
| NUM_GPUS_ACTOR_ROLLOUT | 2 | 2 | 保持不变 |
| NUM_GPUS_REWARD | 1 | 1 | 保持不变 |
| train_batch_size | 8 | 4 | 减小 batch |
| rollout.n | 8 | 4 | 减小采样数 |
| ppo_micro_batch_size_per_gpu | 8 | 4 | 减小 micro batch |
| resolution | 384 | 256 | 降低分辨率 |
| enable_resource_pool | True | True | Reward 独立资源池 |

### 4.3 适配后的脚本

```bash
#!/bin/bash
# run_sd35_medium_ocr_lora_4090.sh
# Phase 2: SD3.5 FlowGRPO on 3x RTX 4090

set -x

# GPU 分配
NUM_GPUS_ACTOR_ROLLOUT=2
NUM_GPUS_REWARD=1
NUM_GPUS=$((NUM_GPUS_ACTOR_ROLLOUT + NUM_GPUS_REWARD))

# 基础配置
MODEL_PATH="stabilityai/stable-diffusion-3.5-medium"
REWARD_MODEL_PATH="Qwen/Qwen2.5-VL-3B-Instruct"
LORA_RANK=16
LORA_ALPHA=32

# 训练配置（适配 4090）
TRAIN_BATCH_SIZE=4
PPO_MINI_BATCH_SIZE=2
PPO_MICRO_BATCH_SIZE_PER_GPU=4
ROLLOUT_N=4
LR=1e-4

# 图像配置
RESOLUTION=256
NUM_INFERENCE_STEPS=10
NOISE_LEVEL=0.8

# 输出目录
OUTPUT_DIR="output/sd35_medium_ocr_lora_4090"
mkdir -p $OUTPUT_DIR

# 启动训练
python -m verl_omni.trainer.main_diffusion \
    model_path=${MODEL_PATH} \
    reward.reward_model.path=${REWARD_MODEL_PATH} \
    model.lora_rank=${LORA_RANK} \
    model.lora_alpha=${LORA_ALPHA} \
    model.lora_target_modules=['to_q','to_k','to_v','to_out.0','add_q_proj','add_k_proj','add_v_proj','to_add_out'] \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.actor.lr=${LR} \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.pipeline.height=${RESOLUTION} \
    actor_rollout_ref.rollout.pipeline.width=${RESOLUTION} \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=${NUM_INFERENCE_STEPS} \
    actor_rollout_ref.rollout.pipeline.guidance_scale=1.0 \
    actor_rollout_ref.rollout.pipeline.noise_level=${NOISE_LEVEL} \
    actor_rollout_ref.rollout.pipeline.sde_type=cps \
    actor_rollout_ref.rollout.pipeline.sde_window_size=3 \
    algorithm.adv_estimator=flow_grpo \
    algorithm.norm_adv_by_std_in_grpo=True \
    reward.reward_model.enable_resource_pool=True \
    reward.reward_model.gpu_memory_utilization=0.9 \
    trainer.n_gpus=${NUM_GPUS} \
    trainer.total_epochs=100 \
    trainer.total_training_steps=100 \
    trainer.save_freq=20 \
    trainer.test_freq=10 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=verl-omni-4090 \
    trainer.experiment_name=sd35_flowgrpo \
    output_dir=${OUTPUT_DIR} \
    2>&1 | tee ${OUTPUT_DIR}/train.log
```

### 4.4 GPU 资源分配

```
┌─────────────────────────────────────────────────────────────┐
│                    3x RTX 4090 资源分配                       │
├─────────────────────────────────────────────────────────────┤
│  GPU 0 & 1: Actor + Rollout (FSDP 训练 + vLLM 推理)         │
│  - Actor 参数（offload 到 CPU）                               │
│  - Rollout 引擎（gpu_memory_utilization=0.4）                │
│  - FSDP 通信                                                │
├─────────────────────────────────────────────────────────────┤
│  GPU 2: Reward Model (Qwen2.5-VL-3B)                        │
│  - 独立资源池                                                │
│  - gpu_memory_utilization=0.9                               │
│  - 异步计算 reward                                          │
└─────────────────────────────────────────────────────────────┘
```

### 4.5 学习重点

**代码阅读顺序**:
1. `verl_omni/trainer/diffusion/diffusion_algos.py:268-358` - FlowGRPO Loss
2. `verl_omni/pipelines/schedulers/flow_match_sde.py` - SDE 实现
3. `verl_omni/reward_loop/reward_manager/visual.py` - Reward Manager
4. `verl_omni/utils/reward_score/genrm_ocr.py` - OCR Reward

**关键概念**:
- FlowGRPO 如何将 GRPO 扩展到连续空间
- SDE 的作用（ODE -> SDE 引入随机性）
- Advantage 计算（组内归一化）
- Reward 函数设计（OCR 准确率）

### 4.6 预期产出

- [ ] 理解 FlowGRPO 算法原理
- [ ] 掌握在线 RL 训练流程
- [ ] 理解 Reward 系统设计
- [ ] 训练曲线和生成样本
- [ ] 超参数调优经验

---

## 5. Phase 3: BAGEL FlowGRPO LoRA (8卡)

### 5.1 目标

- 理解统一多模态模型（Unified Understand + Gen）
- 孆习 LoRA 微调多模态模型
- 掌握 8 卡分布式训练
- 理解 Pipeline Adapter 设计

### 5.2 原始脚本分析

**原始脚本**: `examples/flowgrpo_trainer/run_bagel_flowgrpo_lora.sh`

| 参数 | 原始值 | 4090 适配值 | 说明 |
|------|--------|-------------|------|
| NUM_GPUS | 4 | 8 | 使用全部 8 卡 |
| ROLLOUT_TP | 1 | 2 | 增加 TP 节省内存 |
| REWARD_TP | 4 | 4 | 保持不变 |
| train_batch_size | 32 | 8 | 减小 batch |
| rollout.n | 16 | 4 | 减小采样数 |
| ppo_micro_batch_size_per_gpu | 16 | 4 | 减小 micro batch |
| resolution | 512 | 384 | 降低分辨率 |
| lora_rank | 64 | 32 | 减小 LoRA rank |

### 5.3 适配后的脚本

```bash
#!/bin/bash
# run_bagel_flowgrpo_lora_4090.sh
# Phase 3: BAGEL FlowGRPO LoRA on 8x RTX 4090

set -x

# GPU 分配
NUM_GPUS=8
ROLLOUT_TP=2
REWARD_TP=4

# 基础配置
MODEL_PATH="ByteDance-Seed/BAGEL-7B-MoT"
REWARD_MODEL_PATH="Qwen/Qwen3-VL-8B-Instruct"
LORA_RANK=32
LORA_ALPHA=64

# 训练配置（适配 4090）
TRAIN_BATCH_SIZE=8
PPO_MINI_BATCH_SIZE=4
PPO_MICRO_BATCH_SIZE_PER_GPU=4
ROLLOUT_N=4
LR=1e-4

# 图像配置
RESOLUTION=384
NUM_INFERENCE_STEPS=15
NOISE_LEVEL=0.7

# 输出目录
OUTPUT_DIR="output/bagel_flowgrpo_lora_4090"
mkdir -p $OUTPUT_DIR

# 启动训练
python -m verl_omni.trainer.main_diffusion \
    model_path=${MODEL_PATH} \
    reward.reward_model.path=${REWARD_MODEL_PATH} \
    model.lora_rank=${LORA_RANK} \
    model.lora_alpha=${LORA_ALPHA} \
    model.lora_target_modules=['q_proj_moe_gen','k_proj_moe_gen','v_proj_moe_gen','o_proj_moe_gen','mlp_moe_gen.gate_proj','mlp_moe_gen.up_proj','mlp_moe_gen.down_proj'] \
    model.lora_dtype=float32 \
    actor_rollout_ref.actor.fsdp_config.layer_prefixes=['layers.'] \
    actor_rollout_ref.rollout.tp_size=${ROLLOUT_TP} \
    reward.reward_model.tp_size=${REWARD_TP} \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.actor.lr=${LR} \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.pipeline.height=${RESOLUTION} \
    actor_rollout_ref.rollout.pipeline.width=${RESOLUTION} \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=${NUM_INFERENCE_STEPS} \
    actor_rollout_ref.rollout.pipeline.noise_level=${NOISE_LEVEL} \
    algorithm.adv_estimator=flow_grpo \
    algorithm.global_std=False \
    trainer.n_gpus=${NUM_GPUS} \
    trainer.total_epochs=50 \
    trainer.total_training_steps=200 \
    trainer.save_freq=50 \
    trainer.test_freq=20 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=verl-omni-4090 \
    trainer.experiment_name=bagel_flowgrpo \
    output_dir=${OUTPUT_DIR} \
    2>&1 | tee ${OUTPUT_DIR}/train.log
```

### 5.4 GPU 资源分配

```
┌─────────────────────────────────────────────────────────────┐
│                    8x RTX 4090 资源分配                       │
├─────────────────────────────────────────────────────────────┤
│  GPU 0-3: Actor + Rollout (FSDP 训练 + vLLM 推理)           │
│  - BAGEL-7B 参数（param_offload=True）                       │
│  - Rollout 引擎（TP=2，gpu_memory_utilization=0.4）          │
│  - FSDP 通信                                                │
├─────────────────────────────────────────────────────────────┤
│  GPU 4-7: Reward Model (Qwen3-VL-8B, TP=4)                  │
│  - 独立资源池                                                │
│  - gpu_memory_utilization=0.9                               │
│  - 异步计算 reward                                          │
└─────────────────────────────────────────────────────────────┘
```

### 5.5 学习重点

**代码阅读顺序**:
1. `verl_omni/pipelines/bagel_flowgrpo/` - BAGEL Pipeline Adapter
2. `verl_omni/pipelines/model_base.py` - Pipeline 注册机制
3. `verl_omni/workers/engine_workers.py` - Worker 架构
4. `verl_omni/trainer/diffusion/ray_diffusion_trainer.py` - 训练循环

**关键概念**:
- BAGEL 的 Mixture-of-Transformers 架构
- 多模态模型的 LoRA 微调
- Pipeline Adapter 如何适配不同模型
- 8 卡分布式训练的资源调度

### 5.6 预期产出

- [ ] 理解统一多模态模型架构
- [ ] 掌握多卡分布式训练
- [ ] 理解 Pipeline Adapter 设计
- [ ] 训练曲线和生成样本
- [ ] 内存优化经验

---

## 6. Phase 4: Qwen-Image FlowGRPO LoRA (8卡)

### 6.1 目标

- 完整复现 verl-omni 核心流程
- 理解 Qwen-Image 模型架构
- 掌握性能优化技巧
- 积累工程落地经验

### 6.2 原始脚本分析

**原始脚本**: `examples/flowgrpo_trainer/run_qwen_image_ocr_lora.sh`

| 参数 | 原始值 | 4090 适配值 | 说明 |
|------|--------|-------------|------|
| NUM_GPUS | 4 | 8 | 使用全部 8 卡 |
| ROLLOUT_TP | 1 | 2 | 增加 TP 节省内存 |
| REWARD_TP | 4 | 4 | 保持不变 |
| train_batch_size | 32 | 8 | 减小 batch |
| rollout.n | 16 | 4 | 减小采样数 |
| ppo_micro_batch_size_per_gpu | 16 | 4 | 减小 micro batch |
| resolution | 512 | 384 | 降低分辨率 |
| lora_rank | 64 | 32 | 减小 LoRA rank |
| true_cfg_scale | 4.0 | 1.0 | 禁用 CFG 节省内存 |

### 6.3 适配后的脚本

```bash
#!/bin/bash
# run_qwen_image_ocr_lora_4090.sh
# Phase 4: Qwen-Image FlowGRPO LoRA on 8x RTX 4090

set -x

# GPU 分配
NUM_GPUS=8
ROLLOUT_TP=2
REWARD_TP=4

# 基础配置
MODEL_PATH="Qwen/Qwen-Image"
REWARD_MODEL_PATH="Qwen/Qwen3-VL-8B-Instruct"
LORA_RANK=32
LORA_ALPHA=64

# 训练配置（适配 4090）
TRAIN_BATCH_SIZE=8
PPO_MINI_BATCH_SIZE=4
PPO_MICRO_BATCH_SIZE_PER_GPU=4
ROLLOUT_N=4
LR=3e-4

# 图像配置
RESOLUTION=384
NUM_INFERENCE_STEPS=10
NOISE_LEVEL=1.2
TRUE_CFG_SCALE=1.0  # 禁用 CFG

# 输出目录
OUTPUT_DIR="output/qwen_image_ocr_lora_4090"
mkdir -p $OUTPUT_DIR

# 启动训练
python -m verl_omni.trainer.main_diffusion \
    model_path=${MODEL_PATH} \
    reward.reward_model.path=${REWARD_MODEL_PATH} \
    model.lora_rank=${LORA_RANK} \
    model.lora_alpha=${LORA_ALPHA} \
    model.lora_target_modules=['to_q','to_k','to_v','to_out.0','add_q_proj','add_k_proj','add_v_proj','to_add_out','img_mlp.net.0.proj','img_mlp.net.2','txt_mlp.net.0.proj','txt_mlp.net.2'] \
    actor_rollout_ref.rollout.tp_size=${ROLLOUT_TP} \
    reward.reward_model.tp_size=${REWARD_TP} \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.actor.lr=${LR} \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.pipeline.height=${RESOLUTION} \
    actor_rollout_ref.rollout.pipeline.width=${RESOLUTION} \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=${NUM_INFERENCE_STEPS} \
    actor_rollout_ref.rollout.pipeline.noise_level=${NOISE_LEVEL} \
    actor_rollout_ref.rollout.pipeline.sde_type=sde \
    actor_rollout_ref.rollout.pipeline.sde_window_size=2 \
    actor_rollout_ref.rollout.pipeline.sde_window_range=[0,5] \
    actor_rollout_ref.rollout.pipeline.true_cfg_scale=${TRUE_CFG_SCALE} \
    algorithm.adv_estimator=flow_grpo \
    algorithm.clip_ratio=1e-5 \
    algorithm.adv_clip_max=5.0 \
    trainer.n_gpus=${NUM_GPUS} \
    trainer.total_epochs=15 \
    trainer.total_training_steps=300 \
    trainer.save_freq=30 \
    trainer.test_freq=15 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=verl-omni-4090 \
    trainer.experiment_name=qwen_image_flowgrpo \
    output_dir=${OUTPUT_DIR} \
    2>&1 | tee ${OUTPUT_DIR}/train.log
```

### 6.4 GPU 资源分配

```
┌─────────────────────────────────────────────────────────────┐
│                    8x RTX 4090 资源分配                       │
├─────────────────────────────────────────────────────────────┤
│  GPU 0-3: Actor + Rollout (FSDP 训练 + vLLM 推理)           │
│  - Qwen-Image 参数（param_offload=True）                     │
│  - Rollout 引擎（TP=2，gpu_memory_utilization=0.3）          │
│  - FSDP 通信                                                │
├─────────────────────────────────────────────────────────────┤
│  GPU 4-7: Reward Model (Qwen3-VL-8B, TP=4)                  │
│  - 独立资源池                                                │
│  - gpu_memory_utilization=0.9                               │
│  - 异步计算 reward                                          │
└─────────────────────────────────────────────────────────────┘
```

### 6.5 学习重点

**代码阅读顺序**:
1. `verl_omni/pipelines/qwen_image_flowgrpo/` - Qwen-Image Pipeline
2. `verl_omni/models/diffusers/qwen_image.py` - 模型 Patches
3. `verl_omni/trainer/diffusion/rollout_correction.py` - Rollout Correction
4. `verl_omni/docs/algo/performance.md` - 性能优化

**关键概念**:
- Qwen-Image 的架构特点
- SDE 的三种类型（sde, cps, dance_sde）
- Rollout Correction 的作用
- 性能优化技巧（MFU、吞吐量）

### 6.6 预期产出

- [ ] 完整复现 verl-omni 核心流程
- [ ] 理解 Qwen-Image 模型架构
- [ ] 掌握性能优化技巧
- [ ] 训练曲线和生成样本
- [ ] 工程落地经验总结

---

## 7. 环境配置指南

### 7.1 基础环境

```bash
# 1. 系统要求
# - Ubuntu 22.04 / CentOS 8
# - CUDA 12.1+
# - NVIDIA Driver 535+
# - Python 3.12

# 2. 检查 GPU
nvidia-smi
# 应该看到 8x RTX 4090

# 3. 检查 CUDA
nvcc --version
# 应该是 12.x

# 4. 创建 conda 环境
conda create -n verl-omni python=3.12
conda activate verl-omni
```

### 7.2 依赖安装

```bash
# 1. PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. verl-omni
cd /data/home/yizhou/verl-omni
pip install -e ".[gpu]"
pip install -e ".[vllm-omni,train,dev]"

# 3. 验证安装
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.version.cuda}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'GPU Count: {torch.cuda.device_count()}')

import verl_omni
print(f'verl-omni: {verl_omni.__version__}')

import vllm_omni
print(f'vllm-omni: {vllm_omni.__version__}')
"
```

### 7.3 模型下载

```bash
# 1. HuggingFace 登录
huggingface-cli login

# 2. 下载模型（按需）
# SD3.5-Medium (~5GB)
huggingface-cli download stabilityai/stable-diffusion-3.5-medium

# BAGEL-7B-MoT (~14GB)
huggingface-cli download ByteDance-Seed/BAGEL-7B-MoT

# Qwen-Image (大型，~40GB)
huggingface-cli download Qwen/Qwen-Image

# Reward Models
huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct
```

### 7.4 Wandb 配置

```bash
# 1. 安装 wandb
pip install wandb

# 2. 登录
wandb login

# 3. 设置项目
export WANDB_PROJECT=verl-omni-4090
```

---

## 8. 常见问题与解决方案

### 8.1 OOM (Out of Memory)

**问题**: 训练时 GPU 内存不足

**解决方案**:

| 位置 | 参数 | 调整 |
|------|------|------|
| Rollout OOM | `ROLLOUT_TP` | 增加到 2 或 4 |
| Reward OOM | `REWARD_TP` | 增加到 2 或 4 |
| Actor OOM | `ppo_micro_batch_size_per_gpu` | 减小到 2 或 1 |
| Log-prob OOM | `log_prob_micro_batch_size_per_gpu` | 减小到 4 或 2 |
| Ref OOM | `ref.log_prob_micro_batch_size_per_gpu` | 减小到 4 或 2 |

**通用技巧**:
```bash
# 1. 启用 offload
actor_rollout_ref.actor.fsdp_config.param_offload=True
actor_rollout_ref.actor.fsdp_config.optimizer_offload=True

# 2. 减小 LoRA rank
model.lora_rank=16  # 从 64 减到 16

# 3. 降低分辨率
actor_rollout_ref.rollout.pipeline.height=256
actor_rollout_ref.rollout.pipeline.width=256

# 4. 减小 batch size
data.train_batch_size=4
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2

# 5. 禁用 CFG
actor_rollout_ref.rollout.pipeline.true_cfg_scale=1.0

# 6. 减小 rollout.n
actor_rollout_ref.rollout.n=4  # 从 16 减到 4
```

### 8.2 训练速度慢

**问题**: 训练速度比预期慢很多

**解决方案**:

```bash
# 1. 使用 SDE Window 减少训练步数
actor_rollout_ref.rollout.pipeline.sde_window_size=2  # 只训练 2 步

# 2. 启用异步 Reward
reward.reward_model.enable_resource_pool=True

# 3. 使用 Rollout Correction Bypass
algorithm.rollout_correction.bypass_mode=True

# 4. 减少推理步数
actor_rollout_ref.rollout.pipeline.num_inference_steps=10  # 从 50 减到 10

# 5. 使用 FSDP2（如果支持）
actor_rollout_ref.actor.fsdp_config.strategy=fsdp2
```

### 8.3 精度问题

**问题**: 训练结果与预期不一致

**解决方案**:

```bash
# 1. 检查 Attention Backend
# 4090 不支持 FA3，使用 SDPA
DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA
actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA

# 2. 启用 float32 存储 latents
# 在 pipeline adapter 中确保 latents 使用 float32

# 3. 检查 rollout_probs_diff_mean
# 如果 > 0.01，有精度问题
```

### 8.4 多卡通信问题

**问题**: NCCL 通信错误

**解决方案**:

```bash
# 1. 设置 NCCL 环境变量
export NCCL_IB_DISABLE=1  # 禁用 InfiniBand
export NCCL_P2P_DISABLE=1  # 禁用 P2P（如果有问题）
export NCCL_SOCKET_IFNAME=eth0  # 指定网络接口

# 2. 检查 GPU 拓扑
nvidia-smi topo -m

# 3. 使用 Gloo 后端（如果 NCCL 有问题）
export NCCL_BACKEND=gloo
```

---

## 9. 学习路径与里程碑

### 9.1 Week 1-2: Phase 1 完成标准

**知识掌握**:
- [ ] 理解 DPO 算法原理（chosen/rejected pair）
- [ ] 理解 LoRA 如何节省内存
- [ ] 理解 FSDP 分布式训练
- [ ] 掌握 Hydra 配置系统

**代码理解**:
- [ ] 能解释 `main_diffusion.py` 的执行流程
- [ ] 能解释 `ray_diffusion_trainer.py` 的训练循环
- [ ] 能解释 `diffusion_algos.py` 中的 DPO Loss

**实验能力**:
- [ ] 能独立启动训练
- [ ] 能使用 wandb 监控训练
- [ ] 能分析训练曲线

### 9.2 Week 3-4: Phase 2 完成标准

**知识掌握**:
- [ ] 理解 FlowGRPO 算法原理
- [ ] 理解 SDE 的作用（ODE -> SDE）
- [ ] 理解 Advantage 计算（组内归一化）
- [ ] 理解 Reward 系统设计

**代码理解**:
- [ ] 能解释 FlowGRPO Loss 的实现
- [ ] 能解释 SDE Scheduler 的实现
- [ ] 能解释 Reward Manager 的实现

**实验能力**:
- [ ] 能配置多卡资源分配
- [ ] 能调优超参数（lr, clip_ratio, group size）
- [ ] 能分析 Reward 分布

### 9.3 Week 5-6: Phase 3 完成标准

**知识掌握**:
- [ ] 理解 BAGEL 的 Mixture-of-Transformers 架构
- [ ] 理解多模态模型的 LoRA 微调
- [ ] 理解 Pipeline Adapter 设计
- [ ] 理解 8 卡分布式训练

**代码理解**:
- [ ] 能解释 Pipeline Adapter 的注册机制
- [ ] 能解释 Worker 架构
- [ ] 能解释资源调度逻辑

**实验能力**:
- [ ] 能配置 8 卡训练
- [ ] 能优化内存使用
- [ ] 能处理 OOM 问题

### 9.4 Week 7-8: Phase 4 完成标准

**知识掌握**:
- [ ] 理解 Qwen-Image 的架构特点
- [ ] 理解 Rollout Correction 的作用
- [ ] 理解性能优化技巧
- [ ] 理解工程落地挑战

**代码理解**:
- [ ] 能解释完整的训练流程
- [ ] 能解释性能瓶颈和优化方案
- [ ] 能解释常见问题的排查方法

**实验能力**:
- [ ] 能完整复现 verl-omni
- [ ] 能进行性能分析和优化
- [ ] 能总结工程落地经验

---

## 附录 A: 关键配置参数速查

### A.1 模型配置

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `model_path` | 模型路径 | HuggingFace ID 或本地路径 |
| `model.lora_rank` | LoRA 秩 | 16-32 (4090), 64 (H100) |
| `model.lora_alpha` | LoRA 缩放因子 | rank * 2 |
| `model.lora_target_modules` | LoRA 目标模块 | 注意力 + MLP |
| `model.lora_dtype` | LoRA 数据类型 | float32 (BAGEL), default (其他) |

### A.2 训练配置

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `data.train_batch_size` | 训练 batch 大小 | 4-8 (4090), 32 (H100) |
| `actor_rollout_ref.actor.ppo_mini_batch_size` | Mini-batch 大小 | batch_size / 2 |
| `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu` | 每 GPU micro-batch | 2-4 (4090), 16 (H100) |
| `actor_rollout_ref.actor.lr` | 学习率 | LoRA: 1e-4 ~ 3e-4 |
| `actor_rollout_ref.actor.fsdp_config.param_offload` | 参数 offload | True (4090) |
| `actor_rollout_ref.actor.fsdp_config.optimizer_offload` | 优化器 offload | True (4090) |

### A.3 Rollout 配置

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `actor_rollout_ref.rollout.tp_size` | Tensor Parallel | 2 (4090), 1 (H100) |
| `actor_rollout_ref.rollout.n` | 每 prompt 采样数 | 4 (4090), 16 (H100) |
| `actor_rollout_ref.rollout.pipeline.height` | 图像高度 | 256-384 (4090), 512 (H100) |
| `actor_rollout_ref.rollout.pipeline.width` | 图像宽度 | 256-384 (4090), 512 (H100) |
| `actor_rollout_ref.rollout.pipeline.num_inference_steps` | 推理步数 | 10-15 |
| `actor_rollout_ref.rollout.pipeline.noise_level` | SDE 噪声 | 0.8-1.2 |

### A.4 Reward 配置

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `reward.reward_model.path` | Reward 模型路径 | Qwen2.5-VL-3B (小) 或 Qwen3-VL-8B (大) |
| `reward.reward_model.tp_size` | Reward TP | 1-4 (根据模型大小) |
| `reward.reward_model.gpu_memory_utilization` | GPU 内存比例 | 0.9 (独立 GPU) |
| `reward.reward_model.enable_resource_pool` | 独立资源池 | True (推荐) |

---

## 附录 B: 训练监控指标

### B.1 关键指标

| 指标 | 说明 | 正常范围 |
|------|------|----------|
| `actor/ratio_mean` | PPO ratio 均值 | 0.95-1.05 |
| `actor/pg_clipfrac` | Clip 比例 | 0.01-0.1 |
| `critic/rewards/mean` | Reward 均值 | 任务相关 |
| `critic/rewards/zero_std_ratio` | 零标准差比例 | < 0.5 |
| `actor/grad_norm` | 梯度范数 | 稳定或下降 |
| `actor/ppo_kl` | KL 散度 | < 0.1 |

### B.2 性能指标

| 指标 | 说明 | 目标 |
|------|------|------|
| `perf/throughput` | 吞吐量 (images/GPU/s) | > 0.01 |
| `timing_s/gen` | 生成时间 | 尽量短 |
| `timing_s/update_actor` | 更新时间 | 尽量短 |

---

*最后更新: 2026 年 6 月*

*本文档基于 verl-omni 项目源码分析，为 8x RTX 4090 环境下的复现计划。*
