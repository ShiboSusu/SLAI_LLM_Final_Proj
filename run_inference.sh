#!/bin/bash

# Simple wrapper for inference using the best model (Transformer Improved)
# Usage: ./run_inference.sh "Your Chinese sentence here"

SENTENCE="$1"

if [ -z "$SENTENCE" ]; then
    echo "Usage: ./run_inference.sh \"Chinese sentence\""
    echo "Example: ./run_inference.sh \"会议强调了人工智能的重要性。\""
    exit 1
fi

python inference.py \
    --model_type transformer \
    --checkpoint trans_improved.pt \
    --tokenizers trans_improved_tokenizers.pt \
    --norm_type rmsnorm \
    --emb_dim 256 \
    --hid_dim 1024 \
    --n_layers 4 \
    --nhead 8 \
    --sentence "$SENTENCE"
