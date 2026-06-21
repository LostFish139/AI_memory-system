# 数据模型设计

## 核心数据模型

### 1. 记忆条目 (Memory Item)

```python
class MemoryItem:
    id: str                    # 唯一标识符 (UUID)
    content: str               # 原始内容
    content_type: str          # 内容类型 (text, html, markdown, conversation)
    embedding: List[float]     # 向量表示
    metadata: Metadata         # 元数据
    chunks: List[Chunk]        # 分块信息
    created_at: datetime       # 创建时间
    updated_at: datetime       # 更新时间
    version: int               # 版本号
    source: SourceInfo         # 来源信息
    tags: List[str]            # 标签
    relations: List[Relation]  # 关联关系
```

### 2. 元数据 (Metadata)

```python
class Metadata:
    title: str                 # 标题
    author: str                # 作者
    source_url: str            # 来源URL
    source_platform: str       # 来源平台
    language: str              # 语言
    importance: int            # 重要性 (1-5)
    topics: List[str]          # 主题标签
    entities: List[Entity]     # 实体识别结果
    summary: str               # 自动摘要
    word_count: int            # 字数统计
    reading_time: int          # 阅读时间（分钟）
```

### 3. 分块 (Chunk)

```python
class Chunk:
    id: str                    # 分块ID
    memory_id: str             # 所属记忆条目ID
    content: str               # 分块内容
    embedding: List[float]     # 分块向量
    start_pos: int             # 起始位置
    end_pos: int               # 结束位置
    chunk_type: str            # 分块类型 (semantic, fixed, paragraph)
    overlap_with: List[str]    # 与其他分块的重叠关系
```

### 4. 来源信息 (SourceInfo)

```python
class SourceInfo:
    type: str                  # 来源类型 (web, file, conversation, manual)
    name: str                  # 来源名称
    path: str                  # 文件路径或URL
    timestamp: datetime        # 原始创建时间
    user_context: str          # 用户当时的使用上下文
```

### 5. 实体 (Entity)

```python
class Entity:
    text: str                  # 实体文本
    label: str                 # 实体类型 (person, org, location, concept, method, tool)
    start_char: int            # 起始字符位置
    end_char: int              # 结束字符位置
    confidence: float          # 识别置信度
```

### 6. 关系 (Relation)

```python
class Relation:
    source_id: str             # 源记忆ID
    target_id: str             # 目标记忆ID
    relation_type: str         # 关系类型 (similar, temporal, causal, reference, uses, derived_from)
    strength: float            # 关系强度 (0-1)
    discovered_at: datetime    # 发现时间
    evidence: str              # 关系证据
```

### 7. LLM与Agent相关模型

```python
@dataclass
class AgentAnswer:
    answer: str            # LLM生成的回答文本
    sources: List[Dict]    # 来源信息列表（id, title, similarity, tags, created_at）
    context: str           # 检索到的上下文文本
    used_llm: bool         # 是否使用了LLM

@dataclass
class LLMConfig:
    api_key: str           # API密钥（默认从环境变量 DEEPSEEK_API_KEY 读取）
    base_url: str          # API基础URL（默认 https://api.deepseek.com）
    model: str             # 模型名称（默认 deepseek-chat）
    temperature: float     # 温度参数（默认 0.7）
    max_tokens: int        # 最大输出token数（默认 2048）
```

### 8. 代码库上下文相关模型

```python
class CodebaseIndex:
    file_tree: Dict        # 文件树结构
    symbol_table: Dict     # 符号表（函数/类→文件路径）
    module_summaries: Dict # 模块摘要
    entry_points: List     # 入口文件列表
    config_files: List     # 配置文件列表
    test_files: List       # 测试文件列表

class CallGraph:
    nodes: Set[str]        # 函数节点集合
    edges: Dict[str, Set]  # 调用关系边
    # get_callers(func_name) -> 调用方列表
    # get_callees(func_name) -> 被调用方列表
```

## 存储架构

系统采用三层存储架构，各层职责明确：

### 1. 向量存储 (ChromaDB)

向量数据统一由 ChromaDB 管理，存储在 `src/data/vectors/` 目录下。

```python
# ChromaDB 集合结构
collection = {
    "name": "memory_vectors",
    "metadata": {
        "description": "AI Memory System Vector Store"
    }
}

# 每个文档包含：
{
    "id": "mem_001_chunk_001",          # 分块唯一ID
    "embedding": [0.1, 0.2, ...],       # 向量表示
    "metadata": {
        "memory_id": "mem_001",         # 所属记忆条目
        "chunk_index": 0,               # 分块序号
        "content_type": "text",         # 内容类型
        "created_at": "2024-01-01",     # 创建时间
        "tags": ["AI", "study"],        # 标签
        "topics": ["machine learning"]  # 主题
    },
    "document": "分块内容..."            # 原始文本
}
```

**ChromaDB 的优势：**
- 本地持久化，无需额外服务
- 内置向量索引（HNSW），支持高效近似最近邻搜索
- 支持元数据过滤，实现多维度检索
- 自动管理向量索引的创建和更新

### 2. 元数据存储 (SQLite)

结构化元数据存储在 `src/data/metadata.db` 中，用于关键词搜索和精确查询。

```sql
-- 记忆条目主表
CREATE TABLE memory_items (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    content_type TEXT NOT NULL,
    metadata JSON,
    created_at TIMESTAMP NOT NULL,
    updated_at TIMESTAMP NOT NULL,
    version INTEGER NOT NULL,
    tags TEXT,              -- JSON 数组
    source_info JSON
);

-- 标签索引表
CREATE TABLE tags (
    id INTEGER PRIMARY KEY,
    tag_name TEXT NOT NULL UNIQUE,
    memory_count INTEGER DEFAULT 0
);

-- 记忆-标签关联表
CREATE TABLE memory_tags (
    memory_id TEXT NOT NULL,
    tag_name TEXT NOT NULL,
    PRIMARY KEY (memory_id, tag_name),
    FOREIGN KEY (memory_id) REFERENCES memory_items(id)
);

-- 关系表
CREATE TABLE relations (
    id INTEGER PRIMARY KEY,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation_type TEXT NOT NULL,
    strength REAL,
    discovered_at TIMESTAMP,
    evidence TEXT
);

-- 索引
CREATE INDEX idx_created_at ON memory_items(created_at);
CREATE INDEX idx_tag_name ON tags(tag_name);
```

### 3. 文档存储 (JSONL)

原始文档内容存储在 `data/documents.jsonl` 中，每行一个 JSON 对象：

```json
{
  "id": "mem_001",
  "content": "原始内容...",
  "content_type": "text",
  "metadata": {
    "title": "机器学习笔记",
    "author": "user",
    "topics": ["AI", "machine learning"]
  },
  "created_at": "2024-01-01T10:00:00Z",
  "tags": ["AI", "study"],
  "source": {
    "type": "file",
    "name": "notes.txt",
    "path": "/path/to/notes.txt"
  }
}
```

### 4. Prompt模板存储

Prompt 模板保存在代码中，通过配置文件控制 LLM 行为：

- **MEMORY_QA_PROMPT**：记忆问答模板，用于基于检索结果生成回答
- **MEMORY_SUMMARIZE_PROMPT**：记忆摘要模板，用于对记忆内容进行摘要
- **INTENT_ANALYSIS_PROMPT**：意图分析模板，用于分析用户查询的意图
- **CODE_CONTEXT_PROMPT**：代码上下文模板，用于代码库上下文分析

所有 Prompt 模板统一保存在 `src/llm/prompts.py` 中，通过 `config.yaml` 中的 LLM 配置控制模型行为。

## 存储层关系

```
                    ┌──────────────┐
                    │   JSONL 文档  │  原始内容持久化
                    │  documents   │
                    └──────┬───────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
    ┌─────────▼──────┐  ┌──▼──────────┐│
    │   ChromaDB     │  │   SQLite    ││
    │  向量 + 分块    │  │  元数据索引  ││
    │  语义检索       │  │  关键词检索  ││
    └────────────────┘  └─────────────┘│
                           ┌───────────▼──┐
                           │  NetworkX    │
                           │  知识图谱     │
                           │  关联关系     │
                           └──────────────┘
```

- **ChromaDB**：负责向量存储和语义检索，是检索的核心
- **SQLite**：负责元数据索引和关键词检索（BM25），支持精确过滤
- **JSONL**：原始文档的完整备份，用于数据恢复
- **NetworkX**：知识图谱的内存表示，关联发现的结果

## 数据验证

系统使用 Pydantic 进行数据验证：

```python
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime
import uuid

class MemoryItemSchema(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str = Field(..., min_length=1)
    content_type: str = Field(..., regex="^(text|html|markdown|conversation)$")
    embedding: Optional[List[float]]
    metadata: dict
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    version: int = Field(default=1)
    tags: List[str] = Field(default_factory=list)
```

## 数据备份与恢复

### 备份策略

```bash
# 通过 CLI 备份
python -m src.workflow.cli manage --type backup --output backup.db

# 手动备份：复制以下目录/文件
# - src/data/vectors/     (ChromaDB 向量数据)
# - src/data/metadata.db  (SQLite 元数据)
# - data/documents.jsonl  (原始文档)
```

### 恢复策略

1. 停止系统服务
2. 将备份文件复制回对应位置
3. 重启系统，ChromaDB 和 SQLite 会自动加载

## 配置数据结构

### LLM 配置

```yaml
llm:
  api_key: "${DEEPSEEK_API_KEY}"  # 从环境变量读取
  base_url: "https://api.deepseek.com"
  model: "deepseek-chat"
  temperature: 0.7
  max_tokens: 2048
```

### Codebase 配置

```yaml
codebase:
  index:
    watch_dirs:
      - "./src"
      - "./tests"
    file_extensions: [".py", ".js", ".ts", ".jsx", ".tsx", ".md"]
    exclude_dirs: ["node_modules", "__pycache__", ".git"]
  call_graph:
    enabled: true
    max_depth: 10
    include_external: false
```

以上配置对应 `config.yaml` 中的 llm 和 codebase 配置段，用于控制 LLM 调用和代码库索引行为。

## 数据迁移

### 模型切换迁移

切换嵌入模型时，由于向量维度和语义空间不同，需要：

1. 清空向量数据库：删除 `src/data/vectors/` 目录
2. 更新 `config.yaml` 中的模型配置
3. 重新摄取所有内容

```bash
# 切换到中文模型示例
python downloadModels.py --download shibing624/text2vec-base-chinese

# 修改 config.local.yaml
# model: "shibing624/text2vec-base-chinese"
# dimension: 768

# 清空旧向量数据
rm -rf src/data/vectors/

# 重新摄取内容
python -m src.workflow.cli ingest --file your_data.txt --type text
```
