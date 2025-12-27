#!/bin/bash
# 准备模型文件用于分享

echo "=========================================="
echo "  准备模型文件用于分享"
echo "=========================================="
echo ""

# 创建models目录
mkdir -p models_for_sharing

echo "📦 正在准备最重要的模型文件..."
echo ""

# 复制最佳模型和tokenizers
echo "1. 复制最佳Transformer模型..."
cp trans_improved.pt models_for_sharing/
cp trans_improved_tokenizers.pt models_for_sharing/

echo "2. 复制最佳RNN模型..."
cp rnn_dot_improved.pt models_for_sharing/
cp rnn_dot_improved_tokenizers.pt models_for_sharing/

echo "3. 创建README..."
cat > models_for_sharing/README.txt << 'EOF'
NLP Chinese-English Translation - 训练好的模型

包含文件：
1. trans_improved.pt (216MB) - 最佳Transformer模型 (BLEU: 13.79)
2. trans_improved_tokenizers.pt (3.4MB) - Transformer tokenizers
3. rnn_dot_improved.pt (442MB) - 最佳RNN模型 (BLEU: 12.57)
4. rnn_dot_improved_tokenizers.pt (3.4MB) - RNN tokenizers

使用方法：
1. 将这些文件放到项目根目录
2. 运行推理：
   ./run_inference.sh "你的中文句子"

或手动运行：
   python inference.py \
     --model_type transformer \
     --checkpoint trans_improved.pt \
     --tokenizers trans_improved_tokenizers.pt \
     --sentence "你的句子" \
     --norm_type rmsnorm \
     --hid_dim 1024

项目GitHub: https://github.com/ShiboSusu/SLAI_LLM_Final_Proj
学号: 250010108
EOF

echo ""
echo "✅ 文件准备完成！"
echo ""
echo "📊 文件列表："
ls -lh models_for_sharing/
echo ""
echo "📦 总大小："
du -sh models_for_sharing/
echo ""
echo "=========================================="
echo "  下一步操作"
echo "=========================================="
echo ""
echo "方案A - Google Drive（推荐）："
echo "1. 访问 https://drive.google.com"
echo "2. 上传 models_for_sharing 文件夹"
echo "3. 右键 → 获取链接 → 设置为'任何人都可以查看'"
echo "4. 复制分享链接"
echo ""
echo "方案B - 压缩后上传："
echo "1. 运行: tar -czf models.tar.gz models_for_sharing/"
echo "2. 上传 models.tar.gz 到网盘"
echo "3. 分享链接"
echo ""
echo "方案C - Hugging Face（最专业）："
echo "1. 注册 https://huggingface.co"
echo "2. 查看 MODEL_SHARING_GUIDE.md 获取详细步骤"
echo ""
