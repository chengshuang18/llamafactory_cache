# for communication
export NCCL_P2P_DISABLE=0       # 启用 P2P 直接通信
export NCCL_IB_DISABLE=0        # 启用 InfiniBand 支持
export NCCL_IB_HCA=mlx5_0       # 指定 InfiniBand 接口（需要核对你的硬件）
export NCCL_IB_TIMEOUT=22       # 增加 timeout 的时间
export NCCL_DEBUG=INFO          # 输出详细的 NCCL 调试信息
export PYTHONWARNINGS=ignore    # 忽略 NCCL 的 Future 警告

# for python enviroment
source /mnt/shared-storage-user/chengshuang/anaconda3/etc/profile.d/conda.sh
conda activate llamafactory_cache

export HF_ENDPOINT="https://hf-mirror.com"
# export HF_HOME="/mnt/shared-storage-user/chengshuang/.hf_home"
export MODELSCOPE_CACHE="/mnt/shared-storage-user/chengshuang/.cache/modelscope"
export FAIRSEQ2_CACHE_DIR="/mnt/shared-storage-user/chengshuang/.cache/fairseq2"
export TORCH_CUDA_CACHE_PATH="/mnt/shared-storage-user/chengshuang/.cache/torch"
export COMPASS_DATA_CACHE="/mnt/shared-storage-user/chengshuang/.cache/compass"
export HTTP_PROXY=http://liudawei:HuDjhMeoJxdKJATO2ljtNqmbIoL2MAkKRcgTXi1nXZ5CeUKPXR77MWOOVyG2@10.1.20.50:23128
export HTTPS_PROXY=http://liudawei:HuDjhMeoJxdKJATO2ljtNqmbIoL2MAkKRcgTXi1nXZ5CeUKPXR77MWOOVyG2@10.1.20.50:23128
export no_proxy="hf-mirror.com,$no_proxy"  # 大多数工具（如 curl、wget）
export NO_PROXY="hf-mirror.com,$NO_PROXY"  # 部分工具（如 Python 的 requests）
export WANDB_BASE_URL=https://api.bandw.top
export WANDB_API_KEY=609ee35b356dfc8afb95c98599838108995fd7e5
export WANDB_PROJECT="ARmllm"
export WANDB_ENTITY="chengs18"


# for debug, main reduce training efficiency
# export TORCH_DISTRIBUTED_DEBUG=INFO
# export CUDA_LAUNCH_BLOCKING=1
# export TORCH_USE_CUDA_DSA=1
export NCCL_TIMEOUT=3600000
# export NCCL_DEBUG=INFO
# export TORCHDYNAMO_DISABLE=1
wandb offline

# run
cd /mnt/shared-storage-user/chengshuang/projects/mdllm/cache_reuse/LLaMA-Factory
dpkg -l | grep nccl

NODE_COUNT=${NODE_COUNT:-1}
NODE_RANK=${NODE_RANK:-0}
NPROC_PER_NODE=${PROC_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-6000}



# 基础配置文件 (请确保此文件中的 resume_from_checkpoint 设置为 null 或 false)
# CONFIG_FILE="./examples/train_full/sdar_v_ablation/sdar_v_full_sft_stage2_p_rectify.yaml"
CONFIG_FILE="./examples/train_full/cache_train.yaml"

# 模型输出和 checkpoint 目录
OUTPUT_DIR="/mnt/shared-storage-user/chengshuang/projects/mdllm/cache_reuse/ckpt_v1"

# 日志文件配置
LOG_FILE="./logs/qwen25_vl_cache_reuse/node_${NODE_RANK}.log"
# --- 配置区结束 ---


# --- 2. 自动逻辑 ---
# 创建日志目录
LOG_DIR=$(dirname "${LOG_FILE}")
mkdir -p "${LOG_DIR}"

# 检查 OUTPUT_DIR 中是否存在任何 checkpoint-* 目录
# `ls -d` 只列出目录, `2>/dev/null` 抑制找不到文件时的错误, `wc -l` 统计行数
checkpoint_count=$(ls -d ${OUTPUT_DIR}/checkpoint-*/ 2>/dev/null | wc -l)

# 准备 LLaMA-Factory 的额外参数
extra_args=""

if [ "$checkpoint_count" -gt 0 ]; then
  # 如果找到了 checkpoint 目录
  echo "✅ Rank ${NODE_RANK}: Checkpoints found in ${OUTPUT_DIR}. Resuming training."
  # LLaMA-Factory 会自动找到最新的 checkpoint
  extra_args="resume_from_checkpoint=true"
else
  # 如果没有找到
  echo "🔎 Rank ${NODE_RANK}: No checkpoints found. Starting a new training."
  # 不需要添加额外参数，使用配置文件中的默认设置
fi
# --- 自动逻辑结束 ---


# --- 3. 执行训练 ---
# 使用 torchrun 启动分布式训练
# ${extra_args} 会在需要时添加 --resume_from_checkpoint True，否则为空
echo "🚀 Rank ${NODE_RANK}: Starting training with command:"
echo "torchrun --nnodes ${NODE_COUNT} ... ${CONFIG_FILE} ${extra_args}"

torchrun \
    --nnodes ${NODE_COUNT} \
    --node_rank ${NODE_RANK} \
    --nproc_per_node ${NPROC_PER_NODE} \
    --master_addr ${MASTER_ADDR} \
    --master_port ${MASTER_PORT} \
    ./src/llamafactory/launcher.py \
    ${CONFIG_FILE} \
    ${extra_args} 2>&1 | tee ${LOG_FILE}

echo "🎉 Rank ${NODE_RANK}: Training script finished."
