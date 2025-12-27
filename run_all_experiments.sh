#!/bin/bash
# Comprehensive experiment runner for NLP project
# This script runs all required experiments systematically

set -e  # Exit on error

# Activate conda environment
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate nlp

# Dataset paths
TRAIN_PATH="/250010108/nlp/dataset/AP0004_Midterm&Final_translation_dataset_zh_en/train_10k.jsonl"
VALID_PATH="/250010108/nlp/dataset/AP0004_Midterm&Final_translation_dataset_zh_en/valid.jsonl"
TEST_PATH="/250010108/nlp/dataset/AP0004_Midterm&Final_translation_dataset_zh_en/test.jsonl"

# Common hyperparameters
EPOCHS=15
BATCH_SIZE=32
EMB_DIM=256
HID_DIM=512
N_LAYERS=2
DROPOUT=0.2
LR=0.001
PATIENCE=3

echo "========================================="
echo "NLP Project Experiment Runner"
echo "========================================="
echo ""

# ==========================================
# RNN Experiments
# ==========================================
echo ">>> Phase 1: RNN Experiments"
echo ""

# RNN with different attention mechanisms
echo "[1/3] Training RNN with dot-product attention..."
python train.py \
    --model_type rnn \
    --train_path $TRAIN_PATH \
    --valid_path $VALID_PATH \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LR \
    --emb_dim $EMB_DIM \
    --hid_dim $HID_DIM \
    --n_layers $N_LAYERS \
    --dropout $DROPOUT \
    --rnn_cell GRU \
    --attn_type dot \
    --teacher_forcing_ratio 0.5 \
    --patience $PATIENCE \
    --save_path rnn_dot.pt

echo "[2/3] Training RNN with multiplicative attention..."
python train.py \
    --model_type rnn \
    --train_path $TRAIN_PATH \
    --valid_path $VALID_PATH \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LR \
    --emb_dim $EMB_DIM \
    --hid_dim $HID_DIM \
    --n_layers $N_LAYERS \
    --dropout $DROPOUT \
    --rnn_cell GRU \
    --attn_type multiplicative \
    --teacher_forcing_ratio 0.5 \
    --patience $PATIENCE \
    --save_path rnn_multi.pt

echo "[3/3] Training RNN with additive attention..."
python train.py \
    --model_type rnn \
    --train_path $TRAIN_PATH \
    --valid_path $VALID_PATH \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LR \
    --emb_dim $EMB_DIM \
    --hid_dim $HID_DIM \
    --n_layers $N_LAYERS \
    --dropout $DROPOUT \
    --rnn_cell GRU \
    --attn_type additive \
    --teacher_forcing_ratio 0.5 \
    --patience $PATIENCE \
    --save_path rnn_additive.pt

echo ""
echo ">>> RNN Training Complete!"
echo ""

# ==========================================
# Transformer Experiments
# ==========================================
echo ">>> Phase 2: Transformer Experiments"
echo ""

echo "[1/3] Training Transformer (baseline)..."
python train.py \
    --model_type transformer \
    --train_path $TRAIN_PATH \
    --valid_path $VALID_PATH \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LR \
    --emb_dim $EMB_DIM \
    --hid_dim $HID_DIM \
    --n_layers 4 \
    --nhead 8 \
    --dropout $DROPOUT \
    --norm_type layernorm \
    --pos_type absolute \
    --patience $PATIENCE \
    --save_path trans_base.pt

echo "[2/3] Training Transformer with RMSNorm..."
python train.py \
    --model_type transformer \
    --train_path $TRAIN_PATH \
    --valid_path $VALID_PATH \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LR \
    --emb_dim $EMB_DIM \
    --hid_dim $HID_DIM \
    --n_layers 4 \
    --nhead 8 \
    --dropout $DROPOUT \
    --norm_type rmsnorm \
    --pos_type absolute \
    --patience $PATIENCE \
    --save_path trans_rmsnorm.pt

echo "[3/3] Training Transformer with relative positional encoding..."
python train.py \
    --model_type transformer \
    --train_path $TRAIN_PATH \
    --valid_path $VALID_PATH \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LR \
    --emb_dim $EMB_DIM \
    --hid_dim $HID_DIM \
    --n_layers 4 \
    --nhead 8 \
    --dropout $DROPOUT \
    --norm_type layernorm \
    --pos_type relative \
    --patience $PATIENCE \
    --save_path trans_rel.pt

echo ""
echo ">>> Transformer Training Complete!"
echo ""

# ==========================================
# T5 Fine-tuning
# ==========================================
echo ">>> Phase 3: T5 Fine-tuning"
echo ""

echo "Fine-tuning T5-small..."
python t5_finetune.py

echo ""
echo ">>> T5 Fine-tuning Complete!"
echo ""

# ==========================================
# Evaluation
# ==========================================
echo ">>> Phase 4: Model Evaluation"
echo ""

# Evaluate RNN models
echo "Evaluating RNN (dot-product)..."
python comprehensive_evaluate.py \
    --model_type rnn \
    --checkpoint rnn_dot.pt \
    --tokenizers rnn_dot_tokenizers.pt \
    --test_path $TEST_PATH \
    --emb_dim $EMB_DIM \
    --hid_dim $HID_DIM \
    --n_layers $N_LAYERS \
    --dropout $DROPOUT \
    --rnn_cell GRU \
    --attn_type dot \
    --beam_sizes 1 3 5 \
    --save_samples

echo "Evaluating RNN (multiplicative)..."
python comprehensive_evaluate.py \
    --model_type rnn \
    --checkpoint rnn_multi.pt \
    --tokenizers rnn_multi_tokenizers.pt \
    --test_path $TEST_PATH \
    --emb_dim $EMB_DIM \
    --hid_dim $HID_DIM \
    --n_layers $N_LAYERS \
    --dropout $DROPOUT \
    --rnn_cell GRU \
    --attn_type multiplicative \
    --beam_sizes 1 3 5 \
    --save_samples

echo "Evaluating RNN (additive)..."
python comprehensive_evaluate.py \
    --model_type rnn \
    --checkpoint rnn_additive.pt \
    --tokenizers rnn_additive_tokenizers.pt \
    --test_path $TEST_PATH \
    --emb_dim $EMB_DIM \
    --hid_dim $HID_DIM \
    --n_layers $N_LAYERS \
    --dropout $DROPOUT \
    --rnn_cell GRU \
    --attn_type additive \
    --beam_sizes 1 3 5 \
    --save_samples

# Evaluate Transformer models
echo "Evaluating Transformer (baseline)..."
python comprehensive_evaluate.py \
    --model_type transformer \
    --checkpoint trans_base.pt \
    --tokenizers trans_base_tokenizers.pt \
    --test_path $TEST_PATH \
    --emb_dim $EMB_DIM \
    --hid_dim $HID_DIM \
    --n_layers 4 \
    --nhead 8 \
    --dropout $DROPOUT \
    --norm_type layernorm \
    --pos_type absolute \
    --beam_sizes 1 3 5 \
    --save_samples

echo "Evaluating Transformer (RMSNorm)..."
python comprehensive_evaluate.py \
    --model_type transformer \
    --checkpoint trans_rmsnorm.pt \
    --tokenizers trans_rmsnorm_tokenizers.pt \
    --test_path $TEST_PATH \
    --emb_dim $EMB_DIM \
    --hid_dim $HID_DIM \
    --n_layers 4 \
    --nhead 8 \
    --dropout $DROPOUT \
    --norm_type rmsnorm \
    --pos_type absolute \
    --beam_sizes 1 3 5 \
    --save_samples

echo "Evaluating Transformer (relative pos)..."
python comprehensive_evaluate.py \
    --model_type transformer \
    --checkpoint trans_rel.pt \
    --tokenizers trans_rel_tokenizers.pt \
    --test_path $TEST_PATH \
    --emb_dim $EMB_DIM \
    --hid_dim $HID_DIM \
    --n_layers 4 \
    --nhead 8 \
    --dropout $DROPOUT \
    --norm_type layernorm \
    --pos_type relative \
    --beam_sizes 1 3 5 \
    --save_samples

# Evaluate T5
echo "Evaluating T5..."
python evaluate_t5.py \
    --model_path ./t5_nmt_model \
    --test_path $TEST_PATH

echo ""
echo ">>> Evaluation Complete!"
echo ""

# ==========================================
# Analysis and Visualization
# ==========================================
echo ">>> Phase 5: Analysis and Visualization"
echo ""

python analyze_results.py

echo ""
echo "========================================="
echo "All experiments completed successfully!"
echo "========================================="
echo ""
echo "Results:"
echo "  - Model checkpoints: *.pt"
echo "  - Loss histories: *_loss.json"
echo "  - Evaluation results: *_evaluation_results.json"
echo "  - Sample translations: *_samples.txt"
echo "  - Visualizations: ./plots/"
echo "  - Summary: results_summary.md"
echo ""
