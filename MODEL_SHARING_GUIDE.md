# 🗂️ 模型文件分享方案

## 问题说明

训练好的模型文件（.pt文件）太大，无法直接上传到GitHub：
- GitHub单文件限制：100 MB
- 您的模型文件大小：
  - `rnn_dot_improved.pt`: 442 MB
  - `trans_improved.pt`: 216 MB
  - `best_rnn_model.pt`: 91 MB
  - 其他模型文件：150-160 MB

## 🎯 推荐方案（按优先级）

### 方案1：使用 Hugging Face Hub（推荐⭐）

**优点**：
- ✅ 专为ML模型设计
- ✅ 免费无限存储
- ✅ 支持大文件
- ✅ 易于下载和分享
- ✅ 学术界广泛使用

**步骤**：

#### 1. 注册Hugging Face账号
访问：https://huggingface.co/join

#### 2. 创建新模型仓库
```bash
# 安装Hugging Face CLI
pip install huggingface_hub

# 登录（会提示输入token）
huggingface-cli login

# 创建仓库并上传
cd /250010108/nlp
huggingface-cli repo create nlp-translation-models --type model

# 上传模型文件
huggingface-cli upload ShiboSusu/nlp-translation-models \
  rnn_dot_improved.pt \
  trans_improved.pt \
  best_rnn_model.pt \
  rnn_dot_improved_tokenizers.pt \
  trans_improved_tokenizers.pt
```

#### 3. 在README中添加下载链接
```markdown
## 下载训练好的模型

模型文件托管在Hugging Face Hub：
https://huggingface.co/ShiboSusu/nlp-translation-models

下载命令：
\`\`\`bash
# 下载所有模型
huggingface-cli download ShiboSusu/nlp-translation-models

# 或下载特定模型
wget https://huggingface.co/ShiboSusu/nlp-translation-models/resolve/main/trans_improved.pt
\`\`\`
```

---

### 方案2：使用 Google Drive

**优点**：
- ✅ 简单易用
- ✅ 15GB免费存储
- ✅ 可以直接分享链接

**步骤**：

#### 1. 上传到Google Drive
1. 访问：https://drive.google.com
2. 创建文件夹：`NLP-Translation-Models`
3. 上传模型文件

#### 2. 获取分享链接
1. 右键点击文件 → "获取链接"
2. 设置为"任何人都可以查看"
3. 复制链接

#### 3. 在README中添加
```markdown
## 下载训练好的模型

### Google Drive下载链接：

- **最佳Transformer模型** (trans_improved.pt, 216MB)
  - [下载链接](https://drive.google.com/file/d/YOUR_FILE_ID/view?usp=sharing)
  
- **最佳RNN模型** (rnn_dot_improved.pt, 442MB)
  - [下载链接](https://drive.google.com/file/d/YOUR_FILE_ID/view?usp=sharing)

### 使用gdown下载（推荐）：
\`\`\`bash
pip install gdown

# 下载Transformer模型
gdown YOUR_FILE_ID -O trans_improved.pt

# 下载tokenizers
gdown YOUR_FILE_ID -O trans_improved_tokenizers.pt
\`\`\`
```

---

### 方案3：使用 Git LFS（Git Large File Storage）

**优点**：
- ✅ 集成在GitHub中
- ✅ 使用Git命令管理

**缺点**：
- ⚠️ 免费账户只有1GB存储和1GB/月带宽
- ⚠️ 超出需要付费

**步骤**：

```bash
# 安装Git LFS
sudo apt-get install git-lfs

# 初始化
cd /250010108/nlp
git lfs install

# 追踪.pt文件
git lfs track "*.pt"
git add .gitattributes

# 添加模型文件
git add trans_improved.pt rnn_dot_improved.pt
git commit -m "Add model files via Git LFS"
git push origin main
```

**注意**：由于您的模型文件总大小超过1GB，建议只上传最重要的1-2个模型。

---

### 方案4：使用百度网盘/阿里云盘（国内用户）

**优点**：
- ✅ 大容量免费存储
- ✅ 国内下载速度快

**步骤**：
1. 上传模型文件到网盘
2. 生成分享链接
3. 在README中添加链接和提取码

---

## 🎯 我的推荐

### 对于课程提交：

**选择方案1（Hugging Face）+ 方案2（Google Drive）**

原因：
1. **Hugging Face**：专业、学术界认可
2. **Google Drive**：备用方案，确保可访问性
3. 两者都免费且稳定

### 最小化方案（如果只想分享最重要的）

只上传这两个文件：
- `trans_improved.pt` (216MB) - 最佳模型
- `trans_improved_tokenizers.pt` (3.4MB) - 对应的tokenizer

这样总共约220MB，可以放在Google Drive或Hugging Face。

---

## 📝 快速实施指南

### 立即可用的方案（Google Drive）

1. **压缩重要模型**：
```bash
cd /250010108/nlp
tar -czf models.tar.gz trans_improved.pt trans_improved_tokenizers.pt
# 生成的压缩包约180MB
```

2. **上传到Google Drive**

3. **更新README**：
我可以帮您更新README.md，添加模型下载说明

### 想要更专业的方案（Hugging Face）

我可以帮您：
1. 生成Hugging Face上传脚本
2. 创建模型卡片（Model Card）
3. 更新README添加下载说明

---

## ❓ 您想选择哪个方案？

请告诉我您的选择，我可以帮您：

**A. Hugging Face方案**（推荐，最专业）
- 我会生成完整的上传脚本和说明

**B. Google Drive方案**（最简单）
- 我会帮您准备压缩包和更新README

**C. 两者都要**（最保险）
- 主要用Hugging Face，Google Drive作为备份

**D. 只在README中说明如何重新训练**
- 不分享模型文件，提供训练脚本

---

## 💡 临时解决方案

如果您现在就要提交，可以在README中添加：

```markdown
## 训练好的模型

由于模型文件较大（>100MB），无法直接上传到GitHub。

### 获取模型的方式：

1. **重新训练**（推荐用于学习）：
   \`\`\`bash
   bash quick_retrain.sh
   \`\`\`

2. **联系获取**：
   - 邮箱：[您的邮箱]
   - 或通过课程平台联系

3. **模型文件列表**：
   - trans_improved.pt (216MB) - 最佳Transformer模型
   - rnn_dot_improved.pt (442MB) - 最佳RNN模型
   - 对应的tokenizer文件
```

这样至少说明了情况，评分老师可以理解。
