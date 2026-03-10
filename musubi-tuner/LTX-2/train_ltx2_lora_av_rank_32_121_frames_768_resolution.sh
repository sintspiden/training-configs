#!/usr/bin/env bash
set -euo pipefail

# LTX-2 VIDEO-only LoHA low-VRAM (16GB) training helper
# 1) Cache latents (video)
# 2) Cache text encoder outputs
# 3) Train LoRA

#######################################
# CONFIG (EDIT THESE)
#######################################
DATASET_CONFIG="dataset_hondo_v1.toml"
LTX2_CHECKPOINT="/home/me/claude_sandbox/models/ltx-2-19b-dev.safetensors"
GEMMA_ROOT="/home/me/claude_sandbox/models/gemma"
OUTPUT_DIR="output"
OUTPUT_NAME="ltx2_hondo_v1"

MAX_TRAIN_STEPS=5000
SAVE_EVERY_N_STEPS=250
LTX_2_MODE=av

NETWORK_DIM=32
NETWORK_ALPHA=32

BLOCKS_TO_SWAP=35
VAE_CHUNK_SIZE=16
#######################################

export HF_HUB_CACHE="/home/me/claude_sandbox/.hf_cache"
export HF_HOME="/home/me/claude_sandbox/.hf_cache"
mkdir -p "$HF_HUB_CACHE"

. venv/bin/activate

if [[ ! -f "$DATASET_CONFIG" ]]; then
  echo "ERROR: dataset config not found: $DATASET_CONFIG"
  exit 1
fi

if [[ ! -f "$LTX2_CHECKPOINT" ]]; then
  echo "ERROR: ltx2 checkpoint not found: $LTX2_CHECKPOINT"
  exit 1
fi

if [[ ! -d "$GEMMA_ROOT" ]]; then
  echo "ERROR: gemma root not found: $GEMMA_ROOT"
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "==> [1/3] Caching latents (video mode)"
python ltx2_cache_latents.py \
  --dataset_config "$DATASET_CONFIG" \
  --ltx2_checkpoint "$LTX2_CHECKPOINT" \
  --device cuda \
  --vae_dtype bf16 \
  --ltx2_mode "$LTX_2_MODE" \
  --vae_chunk_size "$VAE_CHUNK_SIZE"

echo "==> [2/3] Caching text encoder outputs"
python ltx2_cache_text_encoder_outputs.py \
  --dataset_config "$DATASET_CONFIG" \
  --ltx2_checkpoint "$LTX2_CHECKPOINT" \
  --gemma_root "$GEMMA_ROOT" \
  --gemma_load_in_4bit \
  --device cuda \
  --mixed_precision bf16 \
  --ltx2_mode "$LTX_2_MODE" \
  --batch_size 1

echo "==> [3/3] Training (LoRA + AdamW8Bit, video mode, sampling disabled)"

  accelerate launch --num_cpu_threads_per_process 1 --mixed_precision bf16 ltx2_train_network.py \
  --mixed_precision bf16 \
  --dataset_config "$DATASET_CONFIG" \
  --ltx2_checkpoint "$LTX2_CHECKPOINT" \
  --ltx2_mode "$LTX_2_MODE" \
  --gemma_load_in_4bit \
  --gemma_root "$GEMMA_ROOT" \
  --fp8_base \
  --fp8_scaled \
  --blocks_to_swap "$BLOCKS_TO_SWAP" \
  --gradient_checkpointing \
  --sdpa \
  --network_module networks.lora_ltx2 \
  --network_dim "$NETWORK_DIM" \
  --network_alpha "$NETWORK_ALPHA" \
  --max_train_steps "$MAX_TRAIN_STEPS" \
  --save_every_n_steps "$SAVE_EVERY_N_STEPS" \
  --optimizer_type AdamW8bit \
  --optimizer_args "weight_decay=0.0001" \
  --learning_rate 1e-4 \
  --output_dir "$OUTPUT_DIR" \
  --output_name "$OUTPUT_NAME"

echo "Done."
