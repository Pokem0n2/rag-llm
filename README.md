# RAG-LLM 建筑工程规范知识问答系统

基于混合检索（bge-m3 + BM25 + RRF + bge-reranker-v2-m3）+ 在线大语言模型的 RAG 问答工具，专为建筑工程规范（GB/JGJ）场景设计。

## 功能特性

- **混合检索引擎**：bge-m3 稠密向量 + jieba/BM25 稀疏关键词 + RRF 融合 + bge-reranker-v2-m3 精排
- **流式回答**：SSE 流式推送，实时显示检索进度和生成内容
- **Markdown + LaTeX 渲染**：支持公式、表格、代码块的富文本展示
- **文件名-内容绑定**：每个段落的嵌入向量包含文件名前缀，可通过规范编号（如 GB50205）精准检索
- **索引持久化**：首次构建后缓存到磁盘，重启时秒级加载，无需重复编码
- **一键启动**：双击桌面快捷方式或运行 `start.sh`，自动构建索引并打开浏览器
- **可配置 LLM**：通过 `model-config.json` 切换任意 OpenAI-compatible API（MiniMax、GLM、DeepSeek 等）
- **文档管理**：Web UI 内置 Add/Manage 面板，支持批量添加和删除知识库文件

## 项目结构

```
RAG-LLM/
├── start.sh                  # 一键启动脚本
├── model-config.json         # LLM 模型配置（模型名 + API Key + 端点）
├── datasets-lib/             # 知识库目录（放入 .txt/.md/.csv 文件）
├── .cache/                   # 索引缓存（首次启动自动生成）
│   ├── manifest.json         #   文件指纹（检测变更）
│   ├── chunks.pkl            #   分段元数据
│   ├── embeddings.npy        #   bge-m3 向量矩阵
│   └── bm25_tokenized.pkl    #   BM25 分词数据
└── app/
    ├── server.py             # FastAPI 后端（SSE 流式 + 文件管理 API）
    ├── rag_engine.py         # RAG 引擎（检索 + 精排 + 持久化）
    └── templates/
        └── index.html        # 前端 UI（Markdown + LaTeX 渲染）
```

## 系统要求

- **Python 3.10+**
- **NVIDIA GPU**（推荐，bge-m3 和 reranker 使用 GPU 加速；CPU 也可运行但速度较慢）
- **CUDA Toolkit**（GPU 模式）
- **约 4GB 显存**（bge-m3 ~2.5GB + reranker ~568MB）

## 安装

### 1. 克隆仓库

```bash
git clone https://github.com/Pokem0n2/rag-llm.git
cd rag-llm
```

### 2. 安装 Python 依赖

```bash
pip install fastapi uvicorn httpx python-multipart       # Web 服务
pip install sentence-transformers faiss-cpu              # 向量检索
pip install rank_bm25 jieba                              # 关键词检索
pip install torch                                        # 深度学习框架
```

### 3. 下载模型

系统使用以下 HuggingFace 模型（首次启动自动下载，也可手动预下载）：

| 模型 | 用途 | 参数量 | HuggingFace 链接 |
|------|------|--------|-----------------|
| **BAAI/bge-m3** | 多语言稠密向量编码 | ~568M | [下载](https://huggingface.co/BAAI/bge-m3) |
| **BAAI/bge-reranker-v2-m3** | 交叉编码器精排 | ~568M | [下载](https://huggingface.co/BAAI/bge-reranker-v2-m3) |

手动下载方法：

```bash
# 方式一：使用 huggingface-cli
pip install huggingface_hub
huggingface-cli download BAAI/bge-m3
huggingface-cli download BAAI/bge-reranker-v2-m3

# 方式二：使用 git-lfs
git lfs install
git clone https://huggingface.co/BAAI/bge-m3
git clone https://huggingface.co/BAAI/bge-reranker-v2-m3
```

模型默认缓存到 `~/.cache/huggingface/hub/`。如需离线使用，设置环境变量：

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

### 4. 配置 LLM

编辑 `model-config.json`，填入你的 API 信息：

```json
{
  "model": "MiniMax-M3",
  "api_key": "你的API Key",
  "base_url": "https://api.minimaxi.com/v1/chat/completions"
}
```

支持任何 OpenAI-compatible API，例如：

| 提供商 | model 示例 | base_url |
|--------|-----------|----------|
| MiniMax | `MiniMax-M3` | `https://api.minimaxi.com/v1/chat/completions` |
| 智谱 AI (GLM) | `glm-4-plus` | `https://open.bigmodel.cn/api/paas/v4/chat/completions` |
| DeepSeek | `deepseek-chat` | `https://api.deepseek.com/v1/chat/completions` |
| OpenAI | `gpt-4o` | `https://api.openai.com/v1/chat/completions` |

### 5. 添加知识库文件

将 `.txt`、`.md`、`.csv` 文件放入 `datasets-lib/` 目录，或通过 Web UI 的 **Add** 按钮上传。

> **提示**：建议文件名包含规范编号（如 `GB50300-2013.txt`），系统会将文件名编入每个段落的向量中，用户通过规范号提问即可精准检索。

## 使用

### 一键启动

```bash
chmod +x start.sh
./start.sh
```

启动后：
1. 首次启动：自动加载模型 + 构建索引（约 3-5 分钟，取决于知识库大小）
2. 后续启动：从缓存加载索引（约 20 秒）
3. 浏览器自动打开 `http://localhost:8507`

### Web UI 操作

- **输入框**：输入问题，点击 Send 或按 Enter 发送
- **回答区**：实时显示流式回答，支持 Markdown 和 LaTeX 渲染
- **进度条**：显示检索→生成→完成各阶段状态和耗时
- **Add 按钮**：批量上传 `.txt/.md/.csv` 文件到知识库
- **Manage 按钮**：查看/删除知识库中的文件

### 检索流程

```
用户问题
  │
  ├─ bge-m3 稠密检索 → Top 20 候选
  ├─ jieba + BM25 稀疏检索 → Top 20 候选
  │
  ├─ RRF 融合排序 → 去重合并
  │
  ├─ bge-reranker-v2-m3 精排 → Top 5
  │
  └─ 拼接上下文 → LLM 生成回答（流式）
```

## 索引管理

| 场景 | 行为 |
|------|------|
| 首次启动 | 全量编码所有段落，保存缓存到 `.cache/` |
| 文件未变化的常规重启 | 从缓存秒级加载 |
| 通过 Add/Manage 增删文件 | 自动全量重建索引 + 更新缓存 |
| 删除 `.cache/` 目录 | 下次启动触发全量重建 |

## License

MIT
