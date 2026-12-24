---
sidebar_position: 5
---

# 训练

可以训练全身追踪策略，也可以训练独立的纯 RL 梯子策略。追踪策略可导出为 ONNX 格式用于推理部署。

:::info
数据准备请参阅 [数据集参考](../reference/dataset)。常见训练问题请参阅 [训练故障排查](../reference/training-troubleshooting)。
:::

## 环境安装

```bash
conda create -n teleopit python=3.10
conda activate teleopit
pip install -e '.[train]'
```

验证安装：
```bash
python -c "import train_mimic.tasks; print('training OK')"
```

动作数据集仅为 `General-Tracking-G1` 所必需。下载分发的最小数据集，并生成合并后的预计算训练数据集：

```bash
python scripts/setup/download_assets.py --only robots data
python train_mimic/scripts/data/precompute_dataset.py \
    data/datasets --outdir data/datasets_precomputed --jobs 8
```

纯 RL 梯子任务只需要 `robots` 资产组，不需要数据集。

## 训练

### 冒烟测试

```bash
python train_mimic/scripts/train.py \
    --num_envs 64 \
    --max_iterations 100 \
    --motion_file data/datasets_precomputed
```

### 完整训练

```bash
python train_mimic/scripts/train.py \
    --num_envs 4096 \
    --max_iterations 30000 \
    --motion_file data/datasets_precomputed
```

### 多卡训练

```bash
python train_mimic/scripts/train.py \
    --gpu_ids 0 1 2 3 \
    --num_envs 1024 \
    --max_iterations 30000 \
    --motion_file data/datasets_precomputed
```

### 多机多卡训练

跨多台机器训练时，直接使用 `torchrun`：

```bash
torchrun \
    --nnodes=$PET_NNODES \
    --nproc_per_node=$PET_NPROC_PER_NODE \
    --node_rank=$PET_NODE_RANK \
    --master_addr=$PET_MASTER_ADDR \
    --master_port=$PET_MASTER_PORT \
    train_mimic/scripts/train.py \
    --num_envs 1024 \
    --max_iterations 1000 \
    --motion_file data/datasets_precomputed
```

**注意事项：**
- 多卡模式下 `--num_envs` 为每张 GPU 的环境数量
- 多机模式下 `--num_envs` 也按每个进程计算，因此总环境数会随 `world_size` 线性增长
- 默认日志工具为 TensorBoard。使用 `--logger wandb` 或 `--logger swanlab` 可选择 W&B 或 SwanLab；项目名默认使用 `experiment_name`
- `--motion_file` 接受预计算训练数据集根目录或单个预计算 `.h5` shard；shard 会递归发现
- 如果只有最小分发 shard，先运行 `python train_mimic/scripts/data/precompute_dataset.py <minimal_dataset> --outdir <precomputed_dataset>`，再把预计算输出传给训练。
- 训练会在启动时把所有发现的预计算 motion window 全量加载到内存中。
- `--max_iterations` 表示追加迭代次数；例如从 `model_12000.pt` 恢复训练并设置 `--max_iterations 18000`，最终将训练到 `model_30000.pt`

## G6 梯子训练

训练、回放和评估均使用八横杆 G6 梯子及有实际关节的 O6 灵巧手。
每次重置有 60% 的概率采样随机目标，40% 的概率采样 0.1 至 3 秒的示范片段。
示范片段以 50% 的概率镜像。策略控制 29 个身体关节，手指按抓握指令运动。

```bash
python train_mimic/scripts/train_ladder.py --gpu_ids 0 1 --num_envs 4096 --max_iterations 50000
```

每块 GPU 运行 4096 个环境。请先用小规模测试检查显存。
新检查点位于 `logs/rsl_rl/g6_ladder_rl/`，旧焊接手模型的检查点无法加载。

## 导出 ONNX

```bash
python train_mimic/scripts/save_onnx.py \
    --checkpoint logs/rsl_rl/g1_general_tracking/<run>/model_30000.pt \
    --output track.onnx \
    --history_length 10
```

导出的模型为双输入 ONNX（`obs` + `obs_history`）。推理端需要与当前 `velcmd_history` 观测匹配的 167D 双输入 ONNX 策略。

## 评估

### 播放验证

```bash
python train_mimic/scripts/play.py \
    --checkpoint logs/rsl_rl/g1_general_tracking/<run>/model_30000.pt \
    --motion_file data/datasets_precomputed
```

使用 `scripts/visor.sh` 选择 G6 训练记录和检查点，或使用 `scripts/visor.sh --manual` 测试抓握。

### 定量评估

```bash
python train_mimic/scripts/benchmark.py \
    --checkpoint logs/rsl_rl/g1_general_tracking/<run>/model_30000.pt \
    --motion_file data/datasets_precomputed \
    --num_envs 1
```

### 带视频的定量评估

```bash
python train_mimic/scripts/benchmark.py \
    --checkpoint logs/rsl_rl/g1_general_tracking/<run>/model_30000.pt \
    --motion_file data/datasets_precomputed \
    --num_envs 1 \
    --video \
    --video_length 600
```

### 梯子定量评估

```bash
python train_mimic/scripts/benchmark_ladder.py --checkpoint logs/rsl_rl/g6_ladder_rl/<run>/model_50000.pt
scripts/render_video.sh
```

## 训练架构

```text
train_mimic/scripts
    -> train_mimic/app.py
    -> tracking and RL-only ladder task configs
    -> mjlab + rsl_rl
```

关键文件：
- `train_mimic/app.py` - 训练/播放/评估的统一入口
- `train_mimic/tasks/tracking/config/env.py` - General-Tracking-G1 和动态生成梯子的环境构建器
- `train_mimic/tasks/tracking/config/rl.py` - TemporalCNN 追踪和梯子 PPO 配置
- `train_mimic/tasks/tracking/mdp/ladder.py` - 梯子指令、抓握状态、奖励和成功终止条件
- `train_mimic/tasks/tracking/mdp/commands.py` - 支持 `uniform`、`start` 和 `rewind` 采样模式。训练默认使用 `rewind`；播放/评估使用 `start`。
