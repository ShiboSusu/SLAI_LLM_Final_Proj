#!/bin/bash
# Quick training script with improved settings
# Focus on getting better results quickly

set -e

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate nlp

# Use 100k dataset for better vocabulary coverage
TRAIN_PATH="/250010108/nlp/dataset/AP0004_Midterm&Final_translation_dataset_zh_en/train_100k.jsonl"
VALID_PATH="/250010108/nlp/dataset/AP0004_Midterm&Final_translation_dataset_zh_en/valid.jsonl"
TEST_PATH="/250010108/nlp/dataset/AP0004_Midterm&Final_translation_dataset_zh_en/test.jsonl"

echo "========================================="
echo "Quick Retraining with Improved Settings"
echo "========================================="
echo ""

# Train RNN with dot-product attention (best performing so far)
echo "[1/3] Training RNN with dot-product attention (100k dataset)..."
python train.py \
    --model_type rnn \
    --train_path $TRAIN_PATH \
    --valid_path $VALID_PATH \
    --epochs 20 \
    --batch_size 64 \
    --learning_rate 0.001 \
    --emb_dim 256 \
    --hid_dim 512 \
    --n_layers 2 \
    --dropout 0.3 \
    --rnn_cell GRU \
    --attn_type dot \
    --teacher_forcing_ratio 0.5 \
    --patience 5 \
    --save_path rnn_dot_improved.pt

echo ""
echo "[2/3] Training Transformer (100k dataset)..."
python train.py \
    --model_type transformer \
    --train_path $TRAIN_PATH \
    --valid_path $VALID_PATH \
    --epochs 20 \
    --batch_size 64 \
    --learning_rate 0.0005 \
    --emb_dim 256 \
    --hid_dim 1024 \
    --n_layers 4 \
    --nhead 8 \
    --dropout 0.1 \
    --norm_type layernorm \
    --pos_type absolute \
    --patience 5 \
    --save_path trans_improved.pt

echo ""
echo "[3/3] Fine-tuning T5..."
python t5_finetune.py

echo ""
echo "Training complete! Evaluating models..."
echo ""

# Evaluate RNN
python comprehensive_evaluate.py \
    --model_type rnn \
    --checkpoint rnn_dot_improved.pt \
    --tokenizers rnn_dot_improved_tokenizers.pt \
    --test_path $TEST_PATH \
    --emb_dim 256 \
    --hid_dim 512 \
    --n_layers 2 \
    --dropout 0.3 \
    --rnn_cell GRU \
    --attn_type dot \
    --beam_sizes 1 5 \
    --save_samples

# Evaluate Transformer
python comprehensive_evaluate.py \
    --model_type transformer \
    --checkpoint trans_improved.pt \
    --tokenizers trans_improved_tokenizers.pt \
    --test_path $TEST_PATH \
    --emb_dim 256 \
    --hid_dim 1024 \
    --n_layers 4 \
    --nhead 8 \
    --dropout 0.1 \
    --norm_type layernorm \
    --pos_type absolute \
    --beam_sizes 1 5 \
    --save_samples

# Evaluate T5
python evaluate_t5.py \
    --model_path ./t5_nmt_model \
    --test_path $TEST_PATH

echo ""
echo "All done! Check the results."
