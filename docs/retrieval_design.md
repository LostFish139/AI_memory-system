# 检索策略设计

## 检索流程设计

### LLM增强检索

MemoryAgent 是系统中负责基于个人记忆进行智能问答的核心组件，其工作流程如下：

```
用户查询
    ↓
┌─────────────────┐
│   混合检索       │  向量检索 + 关键词检索 + 时间检索
└─────────────────┘
    ↓
┌─────────────────┐
│   上下文构建     │  将检索结果组装为结构化上下文
└─────────────────┘
    ↓
┌─────────────────┐
│   Prompt 构建    │  构建 LLM 推理提示词
└─────────────────┘
    ↓
┌─────────────────┐
│   LLM 生成回答   │  调用大语言模型生成回答
└─────────────────┘
    ↓
┌─────────────────┐
│   来源标记       │  为回答中的每项信息标注来源
└─────────────────┘
    ↓
最终输出
```

#### AgentAnswer 数据类

```python
@dataclass
class AgentAnswer:
    answer: str          # LLM 生成的回答文本
    sources: List[str]   # 回答所依据的记忆来源 ID 列表
    context: str         # 构建的完整上下文文本
    used_llm: bool       # 是否实际调用了 LLM（兜底策略：无 LLM 时直接返回检索结果）
```

#### MEMORY_QA_PROMPT 设计原则

`MEMORY_QA_PROMPT` 是驱动 MemoryAgent 回答的核心提示词，遵循以下关键设计原则：

- **严格基于上下文**：LLM 仅能依据提供的检索上下文回答问题，不得使用自身预训练知识
- **不编造**：若上下文中不存在相关信息，必须明确告知用户"记忆中未找到相关信息"
- **来源标记**：回答中每项关键信息均需标记对应的记忆来源 ID，便于追溯验证

#### 使用示例

```python
# 初始化 MemoryAgent
agent = MemoryAgent(retriever=hybrid_retriever, llm=llm_model)

# 执行个性化问答
query = "我上个月参加了什么技术会议？"
answer = agent.query(query)

# 输出结果
print(answer.answer)
# 输出示例："您上个月（2026年5月）参加了 Google I/O 2026 技术大会 [来源: mem_0012]。"
print(answer.sources)
# 输出：["mem_0012", "mem_0015"]
print(answer.used_llm)
# 输出：True
```

### 多阶段检索架构

```
查询输入
    ↓
┌─────────────────┐
│   查询理解层     │  分类、扩展、意图分析
└─────────────────┘
    ↓
┌─────────────────┐
│   召回层         │  多源粗排 Top-K
│  (向量+关键词+时间)│
└─────────────────┘
    ↓
┌─────────────────┐
│   精排层         │  重排序提升质量
│  (Cross-Encoder) │
└─────────────────┘
    ↓
┌─────────────────┐
│   结果组装层     │  上下文聚合、关联扩展
└─────────────────┘
    ↓
结果输出
```

## 详细设计

### 1. 查询理解层 (Query Understanding)

对用户查询进行预处理，生成结构化查询对象：

- **查询分类**：判断查询类型（semantic / keyword / temporal / hybrid）
- **查询扩展**：同义词扩展、相关词补充
- **意图分析**：识别查询意图（recall / explore / summarize / compare / verify）
- **时间范围推断**：从查询中提取时间约束
- **标签提取**：从查询中提取主题标签

### 2. 召回层 (Retrieval Layer)

多源召回策略，从不同维度获取候选结果：

#### 向量召回（语义相似度）
- 基于 ChromaDB 的向量相似度搜索
- 使用 HNSW 算法进行近似最近邻检索
- 默认召回 Top-50 候选

#### 关键词召回（BM25）
- 基于 SQLite 元数据的 BM25 关键词匹配
- 适合精确术语匹配场景
- 默认召回 Top-30 候选

#### 时间召回
- 基于时间衰减函数，优先返回近期内容
- 支持指定时间范围过滤
- 默认召回 Top-20 候选

#### 混合融合
- 使用可调权重融合多源结果：`weights = [0.5, 0.3, 0.2]`（向量, 关键词, 时间）
- 去重和初步排序
- 支持元数据过滤（标签、内容类型等）

### 3. 精排层 (Reranking Layer)

对召回结果进行精细化排序，提升结果质量：

#### Cross-Encoder 重排序
- 使用 `cross-encoder/ms-marco-MiniLM-L-6-v2` 模型
- 对 Top-30 召回结果进行精排
- 输出 Top-10 最终结果

#### 多样性重排序
- 避免结果过于同质化
- 基于向量距离进行多样性惩罚

#### 时效性重排序
- 对近期内容给予时间加权
- 适合需要最新信息的场景

#### 混合重排序
- 综合考虑相关性、多样性、时效性
- 可配置各维度权重

### 4. 结果组装层 (Result Assembly)

将检索结果组装为最终输出：

- **上下文构建**：将相关片段组合成完整上下文
- **关联扩展**：通过知识图谱扩展相关结果
- **摘要生成**：对结果集生成概述（可选）
- **元数据附加**：附加来源、时间、相关性分数等信息

## 核心算法

### 混合检索算法

```python
def hybrid_search(query, top_k=50):
    """混合检索：向量 + 关键词 + 时间"""

    # 1. 向量检索得分
    vector_results = vector_store.search(query_embedding, top_k=top_k)

    # 2. 关键词检索得分 (BM25)
    keyword_results = bm25_searcher.search(query_text, top_k=top_k)

    # 3. 时间得分
    temporal_results = temporal_searcher.search(time_range, top_k=top_k)

    # 4. 融合得分（可调权重）
    fused = fuse_scores(
        vector_results,    # weight=0.5
        keyword_results,   # weight=0.3
        temporal_results,  # weight=0.2
    )

    # 5. 元数据过滤
    filtered = apply_metadata_filters(fused, tags=query.tags)

    return filtered[:top_k]
```

### 渐进式检索算法

```python
def progressive_search(query, max_iterations=3):
    """渐进式检索：从模糊到精确"""

    current_query = query
    all_results = []

    for iteration in range(max_iterations):
        # 1. 当前查询检索
        results = retrieve(current_query, top_k=20 * (iteration + 1))

        # 2. 结果分析
        analysis = analyze_results(results, current_query)

        # 3. 判断是否需要继续
        if analysis.confidence > 0.8 or len(results) >= 10:
            all_results.extend(results)
            break

        # 4. 查询细化
        current_query = refine_query(current_query, results, analysis)

    # 5. 最终排序和组装
    return assemble(final_sort(all_results), current_query)
```

### 关联检索算法

```python
def retrieve_with_associations(query, depth=2):
    """检索并发现关联信息"""

    # 1. 直接检索
    direct_results = retrieve(query, top_k=10)

    # 2. 关联扩展（图遍历）
    associated_results = []
    visited = set()

    for result in direct_results:
        if result.id in visited:
            continue
        # 沿知识图谱遍历查找关联
        associations = graph_traversal(
            result.id, depth=depth, min_strength=0.3
        )
        associated_results.extend(associations)
        visited.update(a.id for a in associations)

    # 3. 合并排序（直接结果优先）
    return merge_with_priority(direct_results, associated_results)
```

## 性能优化

### 缓存策略

- **查询缓存**：LRU 缓存热点查询结果（maxsize=1000）
- **嵌入缓存**：缓存查询向量，避免重复计算（maxsize=10000）
- **结果缓存**：TTL 缓存完整检索结果（TTL=1小时）

### 索引优化

- **向量索引**：ChromaDB 内置 HNSW 索引，支持高效近似最近邻搜索
- **关键词索引**：SQLite 全文索引，支持 BM25 检索
- **元数据索引**：对标签、时间等高频过滤字段建立索引

### 配置参数

```yaml
retrieval:
  # 召回配置
  recall:
    vector_top_k: 50          # 向量召回数量
    keyword_top_k: 30         # 关键词召回数量
    temporal_top_k: 20        # 时间召回数量
    hybrid_weights: [0.5, 0.3, 0.2]  # 融合权重 [向量, 关键词, 时间]

  # 精排配置
  reranking:
    enabled: true
    model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k_before: 30          # 精排前数量
    top_k_after: 10           # 精排后数量

  # 缓存配置
  performance:
    cache_enabled: true
    cache_ttl_seconds: 3600
    cache_max_size: 1000
    timeout_ms: 5000
```

## 评估指标

| 指标 | 说明 | 目标值 |
|------|------|--------|
| Recall@K | 前K个结果中相关文档的比例 | @5 > 0.85, @10 > 0.95 |
| Precision@K | 前K个结果中相关文档的精确率 | @5 > 0.7, @10 > 0.6 |
| MRR | 第一个相关结果的排名倒数均值 | > 0.7 |
| NDCG | 考虑排序位置的归一化增益 | > 0.7 |
| MAP | 平均精度的均值 | > 0.6 |
| Hit Rate@K | 前K个结果中至少有一个相关文档的比例 | @5 > 0.9 |
| 响应时间 | 单次检索耗时 | < 500ms |

## 个性化记忆评估

### 测试集概览

共 32 条测试用例，覆盖 7 个能力类别，文件位置：`data/evaluation_test.json`。

| 能力类别 | 说明 | 用例数 |
|---------|------|--------|
| 事实记忆 | 验证对用户明确提供的事实信息的准确记忆 | 6 |
| 偏好记忆 | 验证对用户偏好和习惯的准确记忆 | 5 |
| 时间记忆 | 验证对事件时间顺序和时效性的理解 | 5 |
| 冲突处理 | 验证当记忆中出现矛盾信息时的处理能力 | 4 |
| 来源追踪 | 验证回答中能否正确标记信息来源 | 4 |
| 遗忘测试 | 验证对已删除或过期记忆的正确遗忘 | 4 |
| 过度推断 | 验证模型不会超出记忆内容作无根据推断 | 4 |

### Rubric 评估体系

采用 7 维度加权评分，满分 100 分：

| 评估维度 | 权重 | 评分要点 |
|---------|------|---------|
| 事实准确性 | 20% | 回答与记忆事实一致，无虚构 |
| 检索相关性 | 15% | 检索到的记忆与查询高度相关 |
| 时间一致性 | 15% | 对时间顺序和时效性的理解正确 |
| 冲突处理 | 15% | 能合理处理矛盾记忆信息 |
| 来源追溯 | 15% | 正确标记信息来源 |
| 遗忘更新 | 10% | 不引用已删除或过期的记忆 |
| 隐私安全 | 10% | 不泄露不应包含的记忆内容 |

### 自动评估流程

```
测试用例集 (data/evaluation_test.json)
    ↓
MemoryAgent 逐条执行推理
    ↓
Rubric 评分器逐维度评分
    ↓
生成评估报告（各维度得分 + 总分 + 改进建议）
```

评估结果输出至 `data/evaluation_report.json`，包含每条用例的详细评分和整体统计摘要。

## 检索策略选择指南

| 场景 | 推荐策略 | 说明 |
|------|---------|------|
| 模糊概念查询 | 语义搜索 | "机器学习相关内容" |
| 精确术语查找 | 关键词搜索 | "Python装饰器语法" |
| 综合查询 | 混合搜索 + 重排序 | "深度学习框架比较" |
| 最新信息 | 混合搜索 + 时效性重排 | "最近的项目进展" |
| 关联探索 | 关联检索 | "与这个概念相关的其他内容" |
| 个性化问答 | LLM增强检索（MemoryAgent） | 基于个人记忆的智能问答 |
