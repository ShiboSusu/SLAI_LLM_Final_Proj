# 🔑 如何获取GitHub Personal Access Token

## 问题
您刚才尝试推送时输入了GitHub密码，但GitHub现在要求使用Personal Access Token而不是密码。

## 解决方案：获取Personal Access Token

### 步骤1：访问Token设置页面
打开浏览器，访问：
**https://github.com/settings/tokens**

或者：
1. 登录GitHub
2. 点击右上角头像 → Settings
3. 左侧菜单滚动到底部 → Developer settings
4. 点击 Personal access tokens → Tokens (classic)

### 步骤2：生成新Token
1. 点击 **"Generate new token"** → **"Generate new token (classic)"**
2. 填写信息：
   - **Note（备注）**: `NLP Project Upload`
   - **Expiration（过期时间）**: 选择 `90 days` 或 `No expiration`
   - **Select scopes（权限范围）**: 
     - ✅ 勾选 **`repo`** （这会自动勾选所有repo相关权限）
     - 这是唯一需要的权限

3. 滚动到底部，点击 **"Generate token"**

### 步骤3：复制Token
⚠️ **重要**：Token只会显示一次！

1. 页面会显示一个以 `ghp_` 开头的长字符串
2. 点击复制按钮或手动选择复制
3. **立即保存到安全的地方**（比如密码管理器）

示例Token格式：
```
ghp_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

### 步骤4：使用Token推送

现在运行推送命令：

```bash
cd /250010108/nlp
git push -u origin main
```

当提示输入凭据时：
- **Username**: `ShiboSusu`
- **Password**: 粘贴您刚才复制的Token（以 `ghp_` 开头）

## 快速推送命令

```bash
cd /250010108/nlp
git push -u origin main
```

## 常见问题

### Q: Token在哪里输入？
A: 当运行 `git push` 命令时，系统会提示您输入用户名和密码。在密码处粘贴Token。

### Q: 我输错了怎么办？
A: 没关系，重新运行 `git push` 命令即可。

### Q: Token丢失了怎么办？
A: 重新生成一个新的Token，旧的会自动失效。

### Q: 可以保存Token避免每次输入吗？
A: 可以，运行以下命令：
```bash
git config --global credential.helper store
```
下次输入Token后会被保存。

## 推送成功后

访问您的仓库：
**https://github.com/ShiboSusu/SLAI_LLM_Final_Proj**

您应该能看到所有代码文件！

---

**准备好了吗？** 
1. 获取Token：https://github.com/settings/tokens
2. 运行：`git push -u origin main`
3. 输入用户名和Token
