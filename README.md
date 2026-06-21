# AI-Native Personal Memory System

一个结合语义检索与 LLM 增强的个性化知识管理系统，用于存取日常学习与工作中接触的无结构化信息。

## 项目概述

本系统旨在创建一个 AI-native 的个人记忆系统，将无结构化信息转化为可检索、可关联、可深度问答的知识资产。系统核心能力包括：

- **多格式信息摄取**：支持文本、网页、Markdown、对话记录等多种格式的自动解析与分块
- **语义化存储**：基于 sentence-transformers 将内容转化为向量表示，存入 ChromaDB 向量数据库
- **智能检索**：融合语义向量、BM25 关键词、时间维度的混合检索策略，支持 Cross-Encoder 重排序
- **关联发现**：基于共现分析、语义聚类和知识图谱，自动发现信息之间的隐性关联
- **LLM 增强问答**：通过 DeepSeek API 实现检索增强生成（RAG），基于记忆上下文提供精准回答
- **代码库上下文获取**：自动索引代码库结构，定位相关模块，提供调用链分析与上下文压缩
- **Web UI & CLI**：提供直观的 Web 界面和灵活的命令行工具

## 技术架构

```
┌──────────────────────────────────────────────────────────────────┐
│                        应用层 (Web UI / CLI)                      │
├──────────────────────────────────────────────────────────────────┤
│  摄取层  │  检索层  │  关联层  │  评估层  │  管理层               │
├──────────────────────────────────────────────────────────────────┤
│                  语义层 (Embedding + ChromaDB)                    │
├──────────────────────────────────────────────────────────────────┤
│                  LLM 层 (DeepSeek API + RAG Agent)                │
├──────────────────────────────────────────────────────────────────┤
│              代码库上下文层 (索引器 + 调用链分析 + 上下文获取)      │
├──────────────────────────────────────────────────────────────────┤
│               存储层 (文档存储 + SQLite 元数据索引)                │
└──────────────────────────────────────────────────────────────────┘
```

## 项目结构

```
ai-memory-system/
├── src/                                # 源代码
│   ├── ingestion/                      # 信息摄取模块
│   │   ├── parsers.py                  # 多格式解析器（text/html/markdown/conversation）
│   │   ├── chunker.py                  # 语义分块（semantic/fixed/paragraph）
│   │   └── embedder.py                 # 向量化（sentence-transformers）
│   ├── storage/                        # 存储模块
│   │   ├── vector_store.py             # ChromaDB 向量数据库封装
│   │   └── metadata_store.py           # 元数据管理（SQLite）
│   ├── retrieval/                      # 检索模块
│   │   ├── semantic_search.py           # 语义检索
│   │   ├── hybrid_search.py            # 混合检索（向量 + 关键词 + 时间）
│   │   └── reranker.py                 # 结果重排序
│   ├── association/                    # 关联发现模块
│   │   └── graph_builder.py            # 知识图谱构建
│   ├── llm/                            # LLM 集成模块
│   │   ├── client.py                   # LLM 客户端（DeepSeek API 封装）
│   │   ├── memory_agent.py             # 记忆增强 Agent（RAG 问答）
│   │   └── prompts.py                  # Prompt 模板（问答/总结/意图分析/代码上下文）
│   ├── codebase/                       # 代码库上下文模块
│   │   ├── indexer.py                  # 代码库索引器（文件树/符号表/入口识别）
│   │   ├── context.py                  # 上下文获取器（定位/扩展/压缩）
│   │   ├── reader.py                   # 代码阅读器（读取/摘要/批量读取）
│   │   └── relationship.py             # 调用链分析（函数调用图）
│   ├── evaluation/                     # 评估模块
│   │   └── metrics.py                  # 评估指标
│   ├── web/                            # Web 界面
│   │   ├── app.py                      # FastAPI 后端
│   │   └── static/index.html           # 前端页面
│   └── workflow/                       # 工作流集成
│       ├── cli.py                      # 命令行入口
│       ├── ingestion_commands.py       # 摄取命令
│       ├── search_commands.py          # 搜索命令
│       ├── association_commands.py     # 关联命令
│       ├── evaluation_commands.py      # 评估命令
│       └── management_commands.py      # 管理命令
├── models/                             # 本地嵌入模型
│   ├── paraphrase-multilingual-MiniLM-L12-v2/  # 默认多语言模型（384维）
│   └── all-MiniLM-L6-v2/              # 英文轻量模型（384维）
├── docs/                               # 设计文档
│   ├── architecture.md                 # 系统架构设计
│   ├── data_model.md                   # 数据模型设计
│   ├── retrieval_design.md             # 检索策略设计
│   └── reliability_evaluation.md       # 可靠性评估方案
├── demo/                               # 演示案例
│   └── scenarios/
│       └── learning_notes.json         # 学习笔记管理场景
├── tests/                              # 测试用例
├── data/                               # 运行时数据（自动生成）
│   ├── vectors/                        # ChromaDB 向量数据
│   └── metadata.db                     # SQLite 元数据
├── benchmark.py                        # 性能基准测试
├── downloadModels.py                   # 模型管理工具
├── run_web.bat                         # Windows Web 启动脚本
├── config.yaml                         # 默认配置文件
├── config.local.yaml                   # 本地配置文件（不纳入版本控制）
├── requirements.txt                    # 依赖列表
└── README.md                           # 本文档
```

## 核心功能

### 1. 信息摄取

支持多种格式的内容导入，自动解析、分块和向量化：

```bash
# 摄取文本文件
python -m src.workflow.cli ingest --file notes.txt --type text --tag AI --tag "Machine Learning"

# 摄取 Markdown 文件
python -m src.workflow.cli ingest --file document.md --type markdown --tag research

# 摄取 HTML 网页
python -m src.workflow.cli ingest --file page.html --type html --tag webpage

# 直接输入内容
python -m src.workflow.cli ingest --content "这是关于 AI 记忆系统的笔记..." --type text --tag notes
```

### 2. 智能检索

提供多种检索策略，满足不同场景需求：

```bash
# 语义搜索 - 基于语义相似度
python -m src.workflow.cli search "机器学习算法" --semantic --max-results 10

# 关键词搜索 - 基于 BM25
python -m src.workflow.cli search "Python编程" --keyword --max-results 15

# 混合搜索 - 融合语义 + 关键词 + 时间（推荐）
python -m src.workflow.cli search "深度学习框架比较" --hybrid --max-results 10 --rerank

# 按标签过滤
python -m src.workflow.cli search "神经网络" --tag AI --tag research

# 按时间范围搜索
python -m src.workflow.cli search "项目计划" --time-range "2024-01-01,2024-12-31"
```

### 3. 关联发现

自动发现信息之间的隐性关联，构建知识图谱：

```bash
# 基于实体构建关联
python -m src.workflow.cli associate --entity "Python" --entity "Machine Learning" --max-depth 2

# 基于所有内容构建图谱
python -m src.workflow.cli associate --max-depth 3 --min-confidence 0.4 --output graph.json
```

### 4. LLM 增强问答

基于检索增强生成（RAG）范式，通过 LLM 提供智能问答：

```bash
# 使用记忆 Agent 回答问题（需配置 LLM）
python -m src.workflow.cli search "我之前学过哪些机器学习算法？" --agent

# 带来源标记的回答
python -m src.workflow.cli search "关于梯度下降的笔记" --agent --with-sources

# 纯检索模式（不使用 LLM）
python -m src.workflow.cli search "Transformer 架构" --hybrid --max-results 5
```

LLM 增强问答的工作流程：
1. 通过混合检索从记忆库中找到相关片段
2. 将检索结果构建为结构化的上下文
3. 调用 DeepSeek API 生成基于记忆上下文的精准回答
4. 返回回答文本并附上来源信息

> 注意：LLM 功能需要先配置 DeepSeek API Key（详见"快速开始 - 配置"章节）。

### 5. 代码库上下文获取

自动索引代码库结构，根据问题定位相关代码模块并提供上下文：

```python
from src.codebase import CodebaseIndexer, CodebaseContextRetriever

# 1. 构建代码库索引
indexer = CodebaseIndexer(root_path="./src")
indexer.build_index()

# 2. 创建上下文获取器
retriever = CodebaseContextRetriever(indexer)

# 3. 根据问题定位相关文件
files = retriever.locate_task("记忆系统的检索策略是如何实现的？")
# 返回: ["retrieval/hybrid_search.py", "retrieval/semantic_search.py", ...]

# 4. 扩展上下文（含调用链分析）
context = retriever.expand_context(files, depth=1)

# 5. 压缩上下文（保留关键结构，控制 token 数）
compressed = retriever.compress_context(combined_text, max_tokens=2000)
```

CLI 方式获取代码库上下文：

```bash
# 查看代码库结构概览
python -m src.workflow.cli codebase --info

# 搜索代码库相关问题
python -m src.workflow.cli codebase --query "嵌入模型是如何加载的？"

# 查看指定模块的调用关系
python -m src.workflow.cli codebase --module "src/ingestion/embedder.py" --relations
```

### 6. 性能评估

内置完整的评估体系，确保检索质量：

```bash
# 运行基准测试
python benchmark.py

# 通过 CLI 运行评估
python -m src.workflow.cli evaluate --type basic --k-values "5,10,20"
```

## 快速开始

### 环境要求

- Python 3.8+
- 4GB+ 内存（推荐 8GB）
- 约 500MB 磁盘空间（用于模型和数据）

### 安装步骤

1. **克隆项目**
```bash
git clone <repository-url>
cd ai-memory-system
```

2. **创建虚拟环境（推荐）**
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/Mac
source .venv/bin/activate
```

3. **安装依赖**
```bash
pip install -r requirements.txt
```

4. **下载嵌入模型**

默认使用 `paraphrase-multilingual-MiniLM-L12-v2` 多语言模型（支持中文），首次运行会自动下载。也可手动管理：

```bash
# 查看可用模型列表
python downloadModels.py --list

# 下载默认多语言模型
python downloadModels.py --download paraphrase-multilingual-MiniLM-L12-v2

# 下载中文专用模型
python downloadModels.py --download shibing624/text2vec-base-chinese

# 查看本地已下载模型
python downloadModels.py --list-local
```

5. **配置 LLM（可选，用于增强问答功能）**

LLM 功能默认关闭，如需使用需配置 DeepSeek API Key：

**方式一：设置环境变量**
```bash
# Windows (CMD)
set DEEPSEEK_API_KEY=your-api-key-here

# Windows (PowerShell)
$env:DEEPSEEK_API_KEY="your-api-key-here"

# Linux/Mac
export DEEPSEEK_API_KEY=your-api-key-here
```

**方式二：编辑 `config.local.yaml`**
```yaml
llm:
  enabled: true
  api_key: "your-api-key-here"    # 替换为你的 DeepSeek API Key
  provider: "deepseek"
  base_url: "https://api.deepseek.com"
  model: "deepseek-chat"
  temperature: 0.7
  max_tokens: 2048
```

6. **配置本地覆盖（可选）**
```bash
# 复制配置文件，按需修改
copy config.yaml config.local.yaml
```

### 启动方式

#### Web UI（推荐）

**Windows：** 双击 `run_web.bat` 或执行：
```bash
run_web.bat
```

**手动启动：**
```bash
python -m src.web.app
```

启动后访问：
- Web 界面：http://localhost:8080
- API 文档：http://localhost:8080/docs

#### CLI 命令行

```bash
# 查看帮助
python -m src.workflow.cli --help

# 摄取文件
python -m src.workflow.cli ingest --file notes.txt --type text --tag AI

# 语义搜索
python -m src.workflow.cli search "机器学习算法" --semantic

# 混合搜索（推荐）
python -m src.workflow.cli search "深度学习框架" --hybrid --max-results 10

# LLM 增强问答（需配置 API Key）
python -m src.workflow.cli search "我之前学过哪些算法？" --agent

# 查看系统状态
python -m src.workflow.cli manage --type stats
```

## 配置说明

核心配置项在 `config.yaml` 中，本地覆盖配置使用 `config.local.yaml`（不纳入版本控制）：

```yaml
# ==================== 嵌入模型配置 ====================
ingestion:
  embedder:
    provider: "sentence-transformers"     # 仅支持 sentence-transformers
    model: "./models/paraphrase-multilingual-MiniLM-L12-v2"  # 使用本地模型路径
    dimension: 384
    batch_size: 32

# ==================== 存储配置 ====================
storage:
  vector_store:
    type: "chroma"
    path: "./data/vectors"
    collection_name: "memory_vectors"
  metadata_store:
    type: "sqlite"
    path: "./data/metadata.db"

# ==================== 检索配置 ====================
retrieval:
  recall:
    vector_top_k: 50
    keyword_top_k: 30
    hybrid_weights: [0.5, 0.3, 0.2]    # 向量, 关键词, 时间
  reranking:
    enabled: true
    model: "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ==================== Web UI 配置 ====================
workflow:
  web:
    host: "0.0.0.0"
    port: 8080

# ==================== LLM 配置 ====================
llm:
  enabled: false                         # 默认关闭，启用需设置 api_key
  provider: "deepseek"
  api_key: "${DEEPSEEK_API_KEY}"         # 从环境变量读取
  base_url: "https://api.deepseek.com"
  model: "deepseek-chat"
  temperature: 0.7
  max_tokens: 2048

# ==================== 代码库上下文配置 ====================
codebase:
  root_path: "./src"
  max_depth: 5
  max_context_tokens: 3000
```

### 环境变量

| 变量名 | 说明 | 必需 |
|--------|------|------|
| `DEEPSEEK_API_KEY` | DeepSeek API Key，用于 LLM 增强问答 | 使用 LLM 时必需 |
| `HF_HUB_OFFLINE=1` | HuggingFace 离线模式，避免连接超时 | 可选 |
| `TRANSFORMERS_OFFLINE=1` | Transformers 离线模式 | 可选 |

## 模型管理

系统使用 sentence-transformers 嵌入模型，所有模型均在本地运行，无需联网调用外部 API。通过 `downloadModels.py` 管理模型：

```bash
# 查看所有可用模型（涵盖英文/中文/多语言）
python downloadModels.py --list

# 下载指定模型到本地 ./models/ 目录
python downloadModels.py --download paraphrase-multilingual-MiniLM-L12-v2

# 查看本地已下载模型
python downloadModels.py --list-local

# 删除指定模型
python downloadModels.py --remove <model-name>
```

> 系统默认使用 `./models/paraphrase-multilingual-MiniLM-L12-v2` 本地路径，直接从磁盘加载，无需从 HuggingFace 下载。

**可用模型（部分）：**

| 模型 | 语言 | 维度 | 大小 | 说明 |
|------|------|------|------|------|
| all-MiniLM-L6-v2 | 英文 | 384 | ~90MB | 轻量英文，速度快 |
| all-MiniLM-L12-v2 | 英文 | 384 | ~130MB | 英文精度更高 |
| all-mpnet-base-v2 | 英文 | 768 | ~420MB | 英文最佳质量 |
| **paraphrase-multilingual-MiniLM-L12-v2** | 多语言 | 384 | ~420MB | **默认模型**，支持中文 |
| paraphrase-multilingual-mpnet-base-v2 | 多语言 | 768 | ~970MB | 多语言最佳 |
| shibing624/text2vec-base-chinese | 中文 | 768 | ~400MB | 中文专用 |
| BAAI/bge-small-zh-v1.5 | 中文 | 512 | ~100MB | BGE 中文轻量 |

> 切换模型后需要清空向量数据库并重新摄取内容，因为不同模型的向量维度和语义空间不同。

## 技术选型

| 组件 | 选型 | 理由 |
|------|------|------|
| 嵌入模型 | sentence-transformers（本地运行） | 开源免费，本地运行，隐私保护 |
| 向量数据库 | ChromaDB | 本地优先，轻量级，无需额外服务 |
| 元数据存储 | SQLite | 零配置，单文件，可靠性高 |
| Web 框架 | FastAPI | 高性能，自动生成 API 文档 |
| 知识图谱 | NetworkX | 纯 Python，轻量级图算法库 |
| LLM 接口 | DeepSeek API | 高性价比，支持 OpenAI 兼容接口 |
| 代码库分析 | 自研索引器 + AST 分析 | 不依赖外部服务，完全本地化 |

## 开发指南

### 运行测试

```bash
# 运行所有测试
python -m pytest tests/

# 运行特定测试
python -m pytest tests/test_parsers.py
```

### 添加新解析器

```python
from src.ingestion.parsers import BaseParser

class MyParser(BaseParser):
    def can_handle(self, content_type: str) -> bool:
        return content_type == "my_format"

    def parse(self, content: str, metadata=None) -> dict:
        # 实现解析逻辑
        pass
```

### 代码规范

```bash
# 格式化
black src/ tests/

# 类型检查
mypy src/

# 代码检查
flake8 src/
```

## 常见问题

### 1. 模型下载失败

```bash
# 设置离线模式，确保模型已手动下载到 ./models/ 目录
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
python downloadModels.py --download paraphrase-multilingual-MiniLM-L12-v2
```

### 2. 内存不足

- 减小 `batch_size`（默认 32）
- 使用更小的模型（如 all-MiniLM-L6-v2，384 维）
- 减少 `vector_top_k` 值

### 3. 检索结果不理想

- 启用重排序：`--rerank`
- 尝试混合搜索：`--hybrid`
- 调整权重：`--semantic-weight 0.7 --keyword-weight 0.3`
- 检查标签过滤是否过于严格

### 4. LLM 问答不可用

- 确认已设置 `DEEPSEEK_API_KEY` 环境变量
- 确认 `config.local.yaml` 中 `llm.enabled: true`
- 确认本地网络可以访问 `https://api.deepseek.com`
- 未配置 LLM 时，系统会自动降级为纯检索模式

### 5. ChromaDB 相关问题

- 数据存储在 `data/vectors/` 目录
- 如需重置，删除该目录后重启系统即可自动重建

## 许可证

本项目采用 MIT 许可证 - 详见 LICENSE 文件