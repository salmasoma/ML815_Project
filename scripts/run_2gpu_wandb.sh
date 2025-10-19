#!/bin/bash
#
# Helper script to run training on 2 GPUs with wandb logging
# Usage: ./run_2gpu_wandb.sh
#

# Configuration
GRAPH_DIR="/l/users/salma.hassan/ML815_Project/outputs"
OUTPUT_DIR="/l/users/salma.hassan/ML815_Project/results/Hierarchical-GAT-2-GPUs-128-Batch-Size"

# Training parameters
BATCH_SIZE=128
LEARNING_RATE=0.001
EPOCHS=200
PATIENCE=50

# Model parameters
HIDDEN_DIM=384
NUM_LAYERS=4
NUM_HEADS=6
DROPOUT=0.3

# Wandb settings
WANDB_PROJECT="ml815-project"
WANDB_RUN_NAME="HIERARCHICAL-GAT-2-GPUs-128-Batch-Size"

# Reproducibility
SEED=42

# Statistical efficiency settings
NORMALIZE_EFFICIENCY="--normalize_efficiency"  # Set to "--no_normalize_efficiency" to disable normalization

GPUS="0,1"

# export CUDA_VISIBLE_DEVICES="2,3" 

echo "=========================================="
echo "Starting 2-GPU Training with Wandb"
echo "=========================================="
echo "Checking GPU Configuration..."

# Show current CUDA_VISIBLE_DEVICES setting
if [ -z "${CUDA_VISIBLE_DEVICES}" ]; then
    echo "CUDA_VISIBLE_DEVICES: Not set (all GPUs visible)"
else
    echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
    echo "NOTE: Physical GPUs ${CUDA_VISIBLE_DEVICES} will appear as logical GPUs 0,1 in the script"
fi

echo "Script will use GPU indices: ${GPUS}"
echo "Output Directory: ${OUTPUT_DIR}"
echo "Batch Size: ${BATCH_SIZE} per GPU (total: $((BATCH_SIZE * 2)))"
echo "Wandb Project: ${WANDB_PROJECT}"
echo "Wandb Run: ${WANDB_RUN_NAME}"
echo "Random Seed: ${SEED}"
echo "Statistical Efficiency Normalization: ${NORMALIZE_EFFICIENCY}"
echo "=========================================="
echo ""

# Create output directory
mkdir -p ${OUTPUT_DIR}

# Check if wandb is installed
if ! python -c "import wandb" 2>/dev/null; then
    echo "Error: wandb not installed. Installing now..."
    pip install wandb
fi

# Check if nvidia-ml-py3 is installed
if ! python -c "import pynvml" 2>/dev/null; then
    echo "Warning: nvidia-ml-py3 not installed. Installing now..."
    pip install nvidia-ml-py3
fi

# Run training
python -u train_ddp_wandb.py \
    --graph_dir ${GRAPH_DIR} \
    --output_dir ${OUTPUT_DIR} \
    --batch_size ${BATCH_SIZE} \
    --lr ${LEARNING_RATE} \
    --epochs ${EPOCHS} \
    --patience ${PATIENCE} \
    ${NORMALIZE_EFFICIENCY} \
    --hidden_dim ${HIDDEN_DIM} \
    --num_layers ${NUM_LAYERS} \
    --num_heads ${NUM_HEADS} \
    --dropout ${DROPOUT} \
    --weight_decay 1e-4 \
    --pct_start 0.1 \
    --wandb_project ${WANDB_PROJECT} \
    --wandb_run_name ${WANDB_RUN_NAME} \
    --seed ${SEED} | tee -a ${OUTPUT_DIR}/output_baseline_2_gpus.log

echo ""
echo "=========================================="
echo "Training Complete!"
echo "Results saved to: ${OUTPUT_DIR}"
echo "=========================================="

