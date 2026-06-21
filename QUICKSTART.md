# 快速入门指南

> 本指南帮助你在 5 分钟内启动 AI 记忆系统。详细功能说明请参考 [README.md](README.md)。

## 📦 安装

```bash
# 1. 克隆项目
git clone <repository-url>
cd ai-memory-system

# 2. 创建虚拟环境（使用系统 Python 3.10+）
python -m venv .venv

# 3. 激活虚拟环境
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

# 4. 安装依赖
pip install -r requirements.txt
```

> 嵌入模型已本地存储在 `models/` 目录下（默认使用 `paraphrase-multilingual-MiniLM-L12-v2` 多语言模型），无需从 HuggingFace 下载，启动后自动加载。

## 🚀 启动

### Web UI（推荐）

**Windows：** 双击 `run_web.bat`（批处理会自动使用 `.venv` 中的 Python）

**手动启动（确保 venv 已激活）：**
```bash
# 确保虚拟环境已激活
.venv\Scripts\activate   # Windows
# 或 source .venv/bin/activate  # Linux/Mac

python -m src.web.app
```

访问 http://localhost:8080 即可使用 Web 界面和 API 文档（http://localhost:8080/docs）。

### CLI 命令行

```bash
python -m src.workflow.cli --help
```

## 📖 基本操作

### 摄取内容

```bash
# 摄取文件
python -m src.workflow.cli ingest --file notes.txt --type text --tag AI

# 摄取 Markdown
python -m src.workflow.cli ingest --file doc.md --type markdown --tag research

# 直接输入文本
python -m src.workflow.cli ingest --content "你的笔记内容..." --type text --tag notes
```

### 搜索内容

```bash
# 混合搜索（推荐）
python -m src.workflow.cli search "机器学习" --hybrid --max-results 10 --rerank

# 语义搜索
python -m src.workflow.cli search "深度学习" --semantic

# 关键词搜索
python -m src.workflow.cli search "Python" --keyword

# 按标签过滤
python -m src.workflow.cli search "算法" --tag AI --tag research
```

### 关联发现

```bash
# 构建知识图谱
python -m src.workflow.cli associate --entity "Python" --entity "ML" --max-depth 2
```

### 系统管理

```bash
# 查看系统状态
python -m src.workflow.cli manage --type stats

# 备份数据
python -m src.workflow.cli manage --type backup --output backup.db
```

## 🤖 LLM 增强问答

本系统支持通过 **DeepSeek API** 对检索到的记忆进行智能问答增强。启用后，系统不再仅返回匹配结果，而是基于检索到的上下文生成自然语言回答，并标注信息来源。

### 配置 LLM

**方式一：环境变量（推荐）**
```bash
set DEEPSEEK_API_KEY=sk-your-api-key-here
```

**方式二：本地配置文件**
```bash
# 复制并编辑本地配置
cp config.yaml config.local.yaml
```

在 `config.local.yaml` 中设置：
```yaml
llm:
  enabled: true
  api_key: "sk-your-api-key-here"   # 填入你的 DeepSeek API Key
  # 以下可选覆盖默认值
  model: "deepseek-chat"             # 模型名称
  temperature: 0.7                   # 生成温度（0-1）
  max_tokens: 2048                   # 最大输出长度
```

> `api_key` 也可省略，仅设 `enabled: true`，系统会自动读取环境变量 `DEEPSEEK_API_KEY`。

### 使用 LLM 增强问答（Web UI）

启动 Web UI 后，在聊天界面发送消息。当 LLM 已启用时：
- 系统自动执行混合检索找到相关记忆
- 将检索结果构建为上下文 Prompt
- 调用 DeepSeek 生成自然语言回答
- 回答中标注信息来源索引

### 使用 LLM 增强问答（CLI）

```bash
# 智能问答模式（需要先启用 LLM）
python -m src.workflow.cli search "Transformer 的核心机制是什么？" --agent

# 带来源标记的问答
python -m src.workflow.cli search "我之前用过哪些 NLP 模型？" --agent --with-sources
```

### API 调用

```bash
# 通过 API 使用 LLM 增强回答
curl -X POST http://localhost:8080/api/chat/llm \
  -H "Content-Type: application/json" \
  -d '{"message": "Transformer 的核心机制是什么？"}'
```

## 📁 代码库上下文获取

系统能自动分析代码库结构，根据自然语言问题定位相关代码文件。

### 基本使用

启动 Web UI 后，在聊天中输入与代码相关的问题（包含"代码"、"函数"、"类"等关键词），系统会自动触发代码库上下文分析并返回相关文件信息。

### API 调用

```bash
# 获取代码库上下文
curl -X POST http://localhost:8080/api/codebase/context \
  -H "Content-Type: application/json" \
  -d '{"question": "检索模块的混合搜索在哪里实现？"}'
```

### Python 编程使用

```python
from src.codebase.indexer import CodebaseIndexer
from src.codebase.context import CodebaseContextRetriever

# 索引代码库
indexer = CodebaseIndexer("./src")
indexer.build_index()

# 获取代码上下文
retriever = CodebaseContextRetriever(indexer)
context = retriever.get_context_for_question("混合搜索的实现逻辑")

print(context)
```

## 🧪 评估测试

系统内置了一套 32 条测试用例的 7 维度 Rubric 评估体系，可自动对比 Baseline（纯检索）和 LLM 增强模式的表现。

### 运行评估

```bash
# LLM 模式（需要已配置 LLM）
.venv\Scripts\python.exe scripts\run_evaluation.py --mode llm

# Baseline 模式（仅检索，不调用 LLM）
.venv\Scripts\python.exe scripts\run_evaluation.py --mode baseline

# 对比模式（同时运行两种并对比）
.venv\Scripts\python.exe scripts\run_evaluation.py --mode compare
```

结果保存在 `data/eval_results/` 目录下的 JSON 文件中。

### 评估报告

项目的评估实验报告和完整设计报告位于 `memory-system-report/` 目录：

- `memory-system-report.html` — 系统设计报告（含 ECharts 可视化）
- `eval-report.html` — 评估实验报告（含雷达图、柱状图对比）
- `学号_姓名_Agent记忆系统大作业报告.pdf` — 主报告 PDF 版本
- `学号_姓名_评估实验报告.pdf` — 评估实验报告 PDF 版本

## ⚙️ 配置

```bash
# 复制默认配置，按需修改
cp config.yaml config.local.yaml
```

关键配置项：

```yaml
# 嵌入模型（本地模型路径，无需联网下载）
ingestion:
  embedder:
    provider: "sentence-transformers"
    model: "./models/paraphrase-multilingual-MiniLM-L12-v2"  # 多语言模型

# 存储路径
storage:
  vector_store:
    path: "./data/vectors"
  metadata_store:
    path: "./data/metadata.db"

# 检索参数
retrieval:
  recall:
    hybrid_weights: [0.5, 0.3, 0.2]   # 语义, 关键词, 时间权重
  reranking:
    enabled: true

# LLM 增强（可选，默认关闭）
llm:
  enabled: false                     # 设为 true 启用
  provider: "deepseek"
  api_key: "${DEEPSEEK_API_KEY}"     # 从环境变量读取
  model: "deepseek-chat"
  temperature: 0.7

# 代码库上下文（可选）
codebase:
  root_path: "./src"                 # 代码库根路径
  max_depth: 5
  max_context_tokens: 3000

# Web 服务
workflow:
  web:
    port: 8080
```

## 🔧 模型管理

```bash
# 查看本地已下载的模型
python downloadModels.py --local

# 查看可用模型列表
python downloadModels.py --list
```

> 默认使用本地模型 `./models/paraphrase-multilingual-MiniLM-L12-v2`（支持中文和英文），已预下载到本地，启动后自动加载。

## 🐛 常见问题

| 问题 | 解决方案 |
|------|---------|
| 模型无法加载 | 检查 `models/` 目录是否存在，路径是否与 `config.yaml` 一致 |
| LLM 连接失败 | 检查 `DEEPSEEK_API_KEY` 是否正确设置，网络是否能访问 api.deepseek.com |
| 代码库上下文为空 | 检查 `codebase.root_path` 是否指向正确的代码目录 |
| 内存不足 | 减小 `batch_size`（默认 32），或使用更小的嵌入模型 |
| 检索结果不理想 | 启用 `--rerank`，尝试 `--hybrid` 搜索，调整混合权重 |
| HuggingFace 连接超时 | 已设置 `HF_HUB_OFFLINE=1` 离线模式，模型从本地加载 |

## 📚 更多文档

- [README.md](README.md) - 完整项目说明
- [docs/architecture.md](docs/architecture.md) - 系统架构设计
- [docs/data_model.md](docs/data_model.md) - 数据模型设计
- [docs/retrieval_design.md](docs/retrieval_design.md) - 检索策略设计
- [docs/reliability_evaluation.md](docs/reliability_evaluation.md) - 可靠性评估方案