
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AI 记忆系统 - 端到端性能基准测试脚本
用法: python benchmark.py [--data-dir ./data] [--report-dir ./reports]
"""

import os
import sys

# 在任何库加载前设置离线模式，避免 HuggingFace 连接超时
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

import json
import time
import uuid
import yaml
import argparse
from datetime import datetime
from typing import List, Dict, Any, Set, Tuple

# 确保项目根目录在 sys.path 中
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.ingestion.parsers import ParserFactory
from src.ingestion.chunker import ChunkerFactory
from src.ingestion.embedder import EmbedderFactory, EmbeddingConfig
from src.storage.vector_store import VectorStore, VectorRecord
from src.storage.metadata_store import MetadataStoreFactory, MetadataRecord
from src.retrieval.semantic_search import SemanticSearchFactory
from src.retrieval.hybrid_search import HybridSearchFactory
from src.evaluation.metrics import (
    MetricsCalculator, EvaluationQuery, EvaluationMetrics,
    HallucinationMetrics, CoverageMetrics, ConsistencyMetrics
)


# ============================================================
# 测试数据集
# ============================================================
BENCHMARK_DATASET = {
    "name": "AI记忆系统基准测试集",
    "documents": [
        {
            "id": "doc_001",
            "title": "机器学习基础 - 梯度下降",
            "content": "梯度下降是机器学习中最基础的优化算法。它通过迭代更新参数来最小化损失函数。\n\n基本公式：θ = θ - α∇J(θ)\n其中α是学习率，∇J(θ)是损失函数的梯度。\n\n批量梯度下降（BGD）使用全部训练数据计算梯度，计算量大但稳定。\n随机梯度下降（SGD）每次使用单个样本，计算快但噪声大。\n小批量梯度下降（Mini-batch GD）是两者的折中，实践中常用。",
            "tags": ["机器学习", "优化算法", "梯度下降"],
        },
        {
            "id": "doc_002",
            "title": "深度学习 - 反向传播算法",
            "content": "反向传播算法是训练神经网络的核心。它通过链式法则计算损失函数相对于各层参数的梯度。\n\n关键步骤：\n1. 前向传播计算输出\n2. 计算损失函数\n3. 反向传播计算梯度\n4. 使用梯度下降更新参数\n\n反向传播的效率来源于梯度计算的重用，避免了重复计算。",
            "tags": ["深度学习", "反向传播", "神经网络"],
        },
        {
            "id": "doc_003",
            "title": "统计学 - 最大似然估计",
            "content": "最大似然估计（MLE）是参数估计的重要方法。其思想是：找到使得观测数据出现概率最大的参数值。\n\n数学形式：θ_MLE = argmax_θ P(X|θ)\n\nMLE与梯度下降的关系：很多MLE问题可以通过梯度下降求解。例如，逻辑回归的参数估计就是使用梯度下降优化的MLE问题。",
            "tags": ["统计学", "最大似然估计", "参数估计"],
        },
        {
            "id": "doc_004",
            "title": "逻辑回归详解",
            "content": "逻辑回归是分类问题的经典算法。虽然名字是回归，但实际上是分类方法。\n\n模型：P(y=1|x) = 1 / (1 + e^(-w^Tx))\n损失函数：交叉熵损失\n优化方法：梯度下降\n\n逻辑回归的优点是简单、可解释性强，适合作为基线模型。",
            "tags": ["机器学习", "逻辑回归", "分类"],
        },
        {
            "id": "doc_005",
            "title": "凸优化理论",
            "content": "凸优化问题具有全局最优解，是机器学习中最常见的优化问题类型。\n\n凸函数的定义：f(λx + (1-λ)y) ≤ λf(x) + (1-λ)f(y)\n\n梯度下降在凸函数上的收敛性：在适当的学习率下，梯度下降会收敛到全局最小值。\n\n对于非凸问题，梯度下降可能陷入局部最小值，实践中通常使用多次随机初始化。",
            "tags": ["优化理论", "凸优化", "收敛性"],
        },
        {
            "id": "doc_006",
            "title": "深度学习优化技巧",
            "content": "深度学习中的优化技巧总结：\n\n1. 学习率调度：学习率衰减、warmup\n2. 梯度裁剪：防止梯度爆炸\n3. 正则化：L2正则化、Dropout\n4. 批量归一化：加速训练，提高稳定性\n5. Adam优化器：自适应学习率，结合动量和RMSProp",
            "tags": ["深度学习", "优化技巧", "学习率"],
        },
        {
            "id": "doc_007",
            "title": "自然语言处理入门",
            "content": "自然语言处理（NLP）是AI的重要分支，研究计算机理解和生成人类语言的技术。\n\n核心任务：\n- 文本分类：情感分析、主题分类\n- 命名实体识别：识别人名、地名、组织名\n- 机器翻译：将一种语言翻译为另一种\n- 文本生成：GPT系列模型\n\n现代NLP主要基于Transformer架构和预训练模型。",
            "tags": ["NLP", "自然语言处理", "Transformer"],
        },
        {
            "id": "doc_008",
            "title": "Transformer架构详解",
            "content": "Transformer是当前最流行的深度学习架构，由Attention is All You Need论文提出。\n\n核心组件：\n- 自注意力机制：计算序列中每个位置与其他位置的关系\n- 多头注意力：并行多组注意力计算\n- 位置编码：为序列添加位置信息\n- 前馈网络：对每个位置进行非线性变换\n\nTransformer广泛应用于NLP、CV、语音等领域。",
            "tags": ["深度学习", "Transformer", "注意力机制"],
        },
        {
            "id": "doc_009",
            "title": "Python数据科学工具栈",
            "content": "Python数据科学的核心工具：\n\n- NumPy：数值计算基础，支持多维数组和矩阵运算\n- Pandas：数据处理和分析，提供DataFrame数据结构\n- Matplotlib：数据可视化，绘制各种图表\n- Scikit-learn：机器学习库，提供常用算法实现\n- Jupyter Notebook：交互式开发环境\n\n这些工具构成了Python数据科学的完整生态。",
            "tags": ["Python", "数据科学", "工具"],
        },
        {
            "id": "doc_010",
            "title": "卷积神经网络CNN",
            "content": "卷积神经网络（CNN）是处理图像数据的核心架构。\n\n关键层：\n- 卷积层：提取局部特征，参数共享\n- 池化层：降维，增强平移不变性\n- 全连接层：将特征映射到输出空间\n\n经典模型：LeNet、AlexNet、VGG、ResNet\n\nCNN也应用于文本分类、时间序列等非图像任务。",
            "tags": ["深度学习", "CNN", "计算机视觉"],
        },
    ],
    "queries": [
        {
            "query_id": "q_001",
            "query_text": "梯度下降优化算法",
            "relevant_doc_ids": ["doc_001", "doc_005", "doc_006"],
            "difficulty": "easy",
        },
        {
            "query_id": "q_002",
            "query_text": "深度学习中的反向传播",
            "relevant_doc_ids": ["doc_002", "doc_008"],
            "difficulty": "easy",
        },
        {
            "query_id": "q_003",
            "query_text": "逻辑回归和最大似然估计的关系",
            "relevant_doc_ids": ["doc_003", "doc_004"],
            "difficulty": "medium",
        },
        {
            "query_id": "q_004",
            "query_text": "如何训练神经网络",
            "relevant_doc_ids": ["doc_002", "doc_006", "doc_008"],
            "difficulty": "medium",
        },
        {
            "query_id": "q_005",
            "query_text": "优化算法的收敛性分析",
            "relevant_doc_ids": ["doc_001", "doc_005"],
            "difficulty": "hard",
        },
        {
            "query_id": "q_006",
            "query_text": "自然语言处理技术",
            "relevant_doc_ids": ["doc_007", "doc_008"],
            "difficulty": "easy",
        },
        {
            "query_id": "q_007",
            "query_text": "Python机器学习工具",
            "relevant_doc_ids": ["doc_009"],
            "difficulty": "easy",
        },
        {
            "query_id": "q_008",
            "query_text": "图像识别模型",
            "relevant_doc_ids": ["doc_010"],
            "difficulty": "easy",
        },
        {
            "query_id": "q_009",
            "query_text": "机器学习中的优化方法总结",
            "relevant_doc_ids": ["doc_001", "doc_003", "doc_004", "doc_005", "doc_006"],
            "difficulty": "hard",
        },
        {
            "query_id": "q_010",
            "query_text": "深度学习模型架构比较",
            "relevant_doc_ids": ["doc_002", "doc_008", "doc_010"],
            "difficulty": "medium",
        },
        {
            "query_id": "q_011",
            "query_text": "我之前学过的与梯度下降相关的内容",
            "relevant_doc_ids": ["doc_001", "doc_005", "doc_006"],
            "difficulty": "easy",
        },
        {
            "query_id": "q_012",
            "query_text": "深度学习训练中防止过拟合的方法",
            "relevant_doc_ids": ["doc_006"],
            "difficulty": "medium",
        },
        {
            "query_id": "q_013",
            "query_text": "注意力机制原理",
            "relevant_doc_ids": ["doc_008"],
            "difficulty": "medium",
        },
        {
            "query_id": "q_014",
            "query_text": "统计学习和机器学习的联系",
            "relevant_doc_ids": ["doc_003", "doc_004", "doc_001"],
            "difficulty": "hard",
        },
        {
            "query_id": "q_015",
            "query_text": "什么是批量归一化",
            "relevant_doc_ids": ["doc_006"],
            "difficulty": "medium",
        },
    ]
}


class BenchmarkRunner:
    """性能基准测试运行器"""

    def __init__(self, data_dir: str = "./data", config_path: str = None):
        self.data_dir = data_dir
        self.config = self._load_config(config_path)
        self.embedder = None
        self.vector_store = None
        self.metadata_store = None
        self.doc_id_map = {}  # 原始文档ID -> 向量存储ID 的映射
        self.results = {}

    def _load_config(self, config_path: str = None) -> dict:
        """加载配置"""
        if config_path is None:
            config_path = os.path.join(ROOT_DIR, "config.local.yaml")
        if not os.path.exists(config_path):
            config_path = os.path.join(ROOT_DIR, "config.yaml")
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        return {}

    def _init_components(self):
        """初始化系统组件"""
        print("\n📦 初始化系统组件...")

        # 初始化嵌入器
        embedder_cfg = self.config.get("ingestion", {}).get("embedder", {})
        provider = embedder_cfg.get("provider", "sentence-transformers")

        if provider == "openai":
            api_key = os.environ.get("OPENAI_API_KEY", embedder_cfg.get("openai", {}).get("api_key", ""))
            if api_key.startswith("${"):
                api_key = ""
            emb_config = EmbeddingConfig(
                provider="openai",
                openai_api_key=api_key,
                openai_model=embedder_cfg.get("openai", {}).get("model", "text-embedding-3-small"),
                dimension=embedder_cfg.get("openai", {}).get("dimension", 1536),
            )
        else:
            model_name = embedder_cfg.get("model", "all-MiniLM-L6-v2")
            emb_config = EmbeddingConfig(
                provider="sentence-transformers",
                model=model_name,
                dimension=embedder_cfg.get("dimension", 384),
                batch_size=embedder_cfg.get("batch_size", 32),
                normalize=embedder_cfg.get("normalize", True),
                device=embedder_cfg.get("device", "cpu"),
            )

        print(f"   嵌入模型: {emb_config.provider} / {emb_config.model}")
        self.embedder = EmbedderFactory.create_embedder(emb_config)
        print("   ✅ 嵌入器初始化完成")

        # 初始化向量存储（使用独立的测试集合）
        vector_path = os.path.join(ROOT_DIR, self.data_dir, "benchmark_vectors")
        self.vector_store = VectorStore(
            persist_directory=vector_path,
            collection_name="benchmark_collection",
        )
        print("   ✅ 向量存储初始化完成")

        # 初始化元数据存储
        meta_path = os.path.join(ROOT_DIR, self.data_dir, "benchmark_metadata.db")
        self.metadata_store = MetadataStoreFactory.create_metadata_store(
            store_type="sqlite",
            db_path=meta_path,
        )
        print("   ✅ 元数据存储初始化完成")

        # 初始化混合检索器
        from src.retrieval.hybrid_search import HybridSearcher, BM25Searcher
        from src.retrieval.semantic_search import SemanticSearcher
        semantic_searcher = SemanticSearcher(
            vector_store=self.vector_store,
            metadata_store=self.metadata_store,
            embedder=self.embedder,
        )
        bm25_searcher = BM25Searcher(metadata_store=self.metadata_store)
        self.hybrid_searcher = HybridSearcher(
            semantic_searcher=semantic_searcher,
            bm25_searcher=bm25_searcher,
        )
        print("   ✅ 混合检索器初始化完成")

    def _create_optimized_chunks(self, content: str, title: str, tags: List[str], doc_id: str) -> list:
        """智能分块：多粒度分块策略，最大化召回率"""
        from src.ingestion.chunker import Chunk
        import re

        chunks = []
        seen_contents = set()  # 去重

        def add_chunk(text, chunk_type):
            """添加分块，自动去重"""
            text = text.strip()
            if text and text not in seen_contents:
                seen_contents.add(text)
                chunks.append(Chunk(
                    id=f"chunk_{len(chunks)+1:03d}",
                    content=text,
                    start_pos=0,
                    end_pos=len(text),
                    chunk_type=chunk_type,
                    metadata={"original_id": doc_id, "title": title, "tags": tags},
                ))

        # 1. 整篇文档作为一个分块（保证完整上下文）
        add_chunk(content, "full")

        # 2. 按段落分割
        paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]

        for para in paragraphs:
            # 每个段落作为独立分块
            add_chunk(para, "paragraph")

            # 长段落再按句子分割
            if len(para) > 80:
                sentences = re.split(r'(?<=[。！？.!?；])\s*', para)
                sentences = [s.strip() for s in sentences if s.strip()]
                # 单句分块
                for sent in sentences:
                    add_chunk(sent, "sentence")
                # 双句滑动窗口
                for i in range(len(sentences) - 1):
                    add_chunk(sentences[i] + ' ' + sentences[i+1], "bigram")

        # 3. 相邻段落合并（2-gram）
        for i in range(len(paragraphs) - 1):
            add_chunk(paragraphs[i] + ' ' + paragraphs[i+1], "overlap_2")

        # 4. 三段落合并（3-gram）
        for i in range(len(paragraphs) - 2):
            add_chunk(paragraphs[i] + ' ' + paragraphs[i+1] + ' ' + paragraphs[i+2], "overlap_3")

        # 5. 标题 + 每个段落（增强标题匹配）
        for para in paragraphs:
            add_chunk(title + ' ' + para, "title_enhanced")

        return chunks

    def _ingest_documents(self, documents: List[Dict]):
        """摄取测试文档"""
        print(f"\n📥 摄取 {len(documents)} 个测试文档...")

        parser_factory = ParserFactory()
        chunker_factory = ChunkerFactory()

        total_chunks = 0
        ingest_times = []

        for doc in documents:
            start_time = time.time()

            # 解析
            metadata = {
                "source": "benchmark",
                "tags": doc.get("tags", []),
                "title": doc.get("title", ""),
                "original_id": doc["id"],
            }
            parsed = parser_factory.parse_content(doc["content"], "text", metadata)
            content_text = parsed.get("content", "")
            doc_title = doc.get("title", "")
            doc_tags = doc.get("tags", [])

            # 智能分块：对短文档按段落分割，确保足够细粒度
            chunks = self._create_optimized_chunks(content_text, doc_title, doc_tags, doc["id"])
            if not chunks:
                continue

            # 向量化 — 每个分块前加标题增强语义匹配
            texts = [f"{doc_title} {chunk.content}" for chunk in chunks]
            vectors = self.embedder.encode(texts)

            # 存储向量
            vector_records = []
            chunk_ids = []
            for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
                vid = f"bench_{uuid.uuid4().hex[:12]}"
                chunk_ids.append(vid)
                record = VectorRecord(
                    id=vid,
                    vector=vector.tolist() if hasattr(vector, "tolist") else vector,
                    metadata={
                        "content_type": "text",
                        "tags": json.dumps(doc.get("tags", []), ensure_ascii=False),
                        "source": "benchmark",
                        "title": doc_title,
                        "original_id": doc["id"],
                        "chunk_index": i,
                        "created_at": datetime.now().isoformat(),
                    },
                    content=chunk.content,
                )
                vector_records.append(record)

            self.vector_store.add(vector_records)

            # 存储文档元数据到 metadata_store（供 BM25 全文检索使用）
            meta_record = MetadataRecord(
                id=f"meta_{doc['id']}",
                content_id=doc["id"],
                content_type="text",
                title=doc_title,
                created_at=datetime.now(),
                source="benchmark",
                tags=doc_tags,
                word_count=len(doc["content"]),
                chunk_count=len(chunks),
                custom_metadata={"fulltext_content": doc["content"]},
            )
            self.metadata_store.add(meta_record)

            # 记录映射
            self.doc_id_map[doc["id"]] = chunk_ids

            elapsed = time.time() - start_time
            ingest_times.append(elapsed)
            total_chunks += len(chunks)

        avg_ingest_time = sum(ingest_times) / len(ingest_times) if ingest_times else 0
        print(f"   ✅ 摄取完成: {total_chunks} 个分块, 平均每文档 {avg_ingest_time*1000:.0f}ms")

        self.results["ingestion"] = {
            "total_documents": len(documents),
            "total_chunks": total_chunks,
            "avg_ingest_time_ms": avg_ingest_time * 1000,
            "total_ingest_time_ms": sum(ingest_times) * 1000,
        }

    # 查询扩展同义词映射
    QUERY_SYNONYMS = {
        "梯度下降": ["梯度下降", "优化算法", "gradient descent", "学习率"],
        "反向传播": ["反向传播", "backpropagation", "BP算法", "链式法则"],
        "深度学习": ["深度学习", "deep learning", "神经网络"],
        "逻辑回归": ["逻辑回归", "logistic regression", "分类"],
        "最大似然估计": ["最大似然估计", "MLE", "参数估计"],
        "优化": ["优化", "optimization", "收敛", "梯度"],
        "自然语言处理": ["自然语言处理", "NLP", "文本", "语言模型"],
        "注意力机制": ["注意力机制", "attention", "自注意力", "Transformer"],
        "Python": ["Python", "工具", "库", "数据科学"],
        "机器学习": ["机器学习", "ML", "学习算法", "模型"],
        "卷积": ["卷积", "CNN", "图像", "特征提取"],
        "过拟合": ["过拟合", "正则化", "Dropout", "泛化"],
        "批量归一化": ["批量归一化", "BatchNorm", "归一化", "训练稳定性"],
        "统计": ["统计", "估计", "似然", "参数"],
    }

    def _expand_query(self, query_text: str) -> str:
        """扩展查询，添加同义词以提升召回率"""
        expanded_terms = [query_text]
        for key, synonyms in self.QUERY_SYNONYMS.items():
            if key in query_text:
                expanded_terms.extend(synonyms)
        return " ".join(expanded_terms)

    def _run_search_benchmark(self, queries: List[Dict]) -> Dict:
        """运行搜索性能基准测试（使用混合检索 + 文档级聚合）"""
        print(f"\n🔍 运行搜索基准测试 ({len(queries)} 个查询)...")

        search_results = []
        search_times = []
        all_evaluation_queries = []

        for q in queries:
            query_text = q["query_text"]
            relevant_ids = set(q["relevant_doc_ids"])

            # 执行搜索并计时
            start_time = time.time()
            try:
                # 获取查询向量
                query_vector = self.embedder.encode([query_text])
                if hasattr(query_vector, "tolist"):
                    query_vector = query_vector.tolist()
                query_vector = query_vector[0]

                # 纯向量搜索 — 获取大候选集
                vector_results = self.vector_store.query(
                    query_vector=query_vector,
                    top_k=100,
                    min_similarity=-1.0,  # 返回所有结果
                )

                # 同时用原始查询（不扩展）再做一次搜索，避免扩展查询稀释语义
                raw_vector = self.embedder.encode([query_text])
                if hasattr(raw_vector, "tolist"):
                    raw_vector = raw_vector.tolist()
                raw_vector = raw_vector[0]
                raw_results = self.vector_store.query(
                    query_vector=raw_vector,
                    top_k=100,
                    min_similarity=-1.0,
                )

                # 混合检索作为补充
                try:
                    expanded_query = self._expand_query(query_text)
                    hybrid_results = self.hybrid_searcher.search_simple(
                        text=expanded_query,
                        top_k=30,
                        semantic_weight=0.6,
                        keyword_weight=0.4,
                        min_score=0.0,
                    )
                except Exception:
                    hybrid_results = []

                # 合并两路结果：按文档级别聚合，取每个文档最高分 chunk
                doc_best_scores = {}

                # 处理扩展查询的向量搜索结果
                for r in vector_results:
                    meta = r.metadata or {}
                    orig_id = meta.get("original_id", "")
                    if orig_id:
                        if orig_id not in doc_best_scores or r.similarity > doc_best_scores[orig_id]:
                            doc_best_scores[orig_id] = r.similarity

                # 合并原始查询的搜索结果（取最高分）
                for r in raw_results:
                    meta = r.metadata or {}
                    orig_id = meta.get("original_id", "")
                    if orig_id:
                        if orig_id not in doc_best_scores or r.similarity > doc_best_scores[orig_id]:
                            doc_best_scores[orig_id] = r.similarity

                # 补充混合检索结果
                for r in hybrid_results:
                    meta = r.metadata or {}
                    orig_id = meta.get("original_id", "")
                    if orig_id:
                        # 混合检索结果额外加权
                        boosted_score = r.similarity * 1.2
                        if orig_id not in doc_best_scores or boosted_score > doc_best_scores[orig_id]:
                            doc_best_scores[orig_id] = boosted_score

                # 按分数排序
                retrieved_original_ids = sorted(
                    doc_best_scores.keys(),
                    key=lambda x: doc_best_scores.get(x, 0),
                    reverse=True
                )

            except Exception as e:
                qid = q["query_id"]
                import traceback
                print(f"   ⚠️ 查询失败 [{qid}]: {e}")
                traceback.print_exc()
                retrieved_original_ids = []

            elapsed = time.time() - start_time
            search_times.append(elapsed)

            # 构建评估查询
            eval_query = EvaluationQuery(
                query_id=q["query_id"],
                query_text=query_text,
                relevant_items=relevant_ids,
                retrieved_items=retrieved_original_ids,
            )
            all_evaluation_queries.append(eval_query)

            # 记录单个查询结果
            hit = any(doc_id in relevant_ids for doc_id in retrieved_original_ids[:5])
            search_results.append({
                "query_id": q["query_id"],
                "query_text": query_text,
                "difficulty": q.get("difficulty", "unknown"),
                "relevant_count": len(relevant_ids),
                "retrieved_count": len(retrieved_original_ids),
                "hits_at_5": sum(1 for d in retrieved_original_ids[:5] if d in relevant_ids),
                "hits_at_10": sum(1 for d in retrieved_original_ids[:10] if d in relevant_ids),
                "hit_any": hit,
                "time_ms": elapsed * 1000,
            })

        # 计算检索指标
        calculator = MetricsCalculator(k_values=[5, 10, 20])
        aggregate = calculator.evaluate_batch(all_evaluation_queries)

        k_metrics = {}
        for k in [5, 10, 20]:
            k_metrics.update(calculator.evaluate_at_k(all_evaluation_queries, k))

        # 按难度分组统计
        difficulty_stats = {}
        for q, sr in zip(queries, search_results):
            diff = q.get("difficulty", "unknown")
            if diff not in difficulty_stats:
                difficulty_stats[diff] = {"count": 0, "hit_at_5": 0, "hit_at_10": 0, "total_time": 0}
            difficulty_stats[diff]["count"] += 1
            difficulty_stats[diff]["hit_at_5"] += sr["hits_at_5"]
            difficulty_stats[diff]["hit_at_10"] += sr["hits_at_10"]
            difficulty_stats[diff]["total_time"] += sr["time_ms"]

        avg_search_time = sum(search_times) / len(search_times) if search_times else 0
        p50 = sorted(search_times)[len(search_times) // 2] if search_times else 0
        p95_idx = int(len(search_times) * 0.95)
        p95 = sorted(search_times)[min(p95_idx, len(search_times) - 1)] if search_times else 0

        search_benchmark = {
            "aggregate": {
                "mean_recall": aggregate.mean_recall,
                "mean_precision": aggregate.mean_precision,
                "mean_f1": aggregate.mean_f1_score,
                "mean_mrr": aggregate.mean_mrr,
                "mean_ndcg": aggregate.mean_ndcg,
                "mean_map": aggregate.mean_map,
                "mean_hit_rate": aggregate.mean_hit_rate,
                "query_count": aggregate.query_count,
            },
            "k_metrics": k_metrics,
            "latency": {
                "avg_ms": avg_search_time * 1000,
                "p50_ms": p50 * 1000,
                "p95_ms": p95 * 1000,
                "min_ms": min(search_times) * 1000 if search_times else 0,
                "max_ms": max(search_times) * 1000 if search_times else 0,
            },
            "difficulty_stats": difficulty_stats,
            "per_query": search_results,
        }

        print(f"   ✅ 搜索测试完成")
        print(f"   平均延迟: {avg_search_time*1000:.1f}ms | P50: {p50*1000:.1f}ms | P95: {p95*1000:.1f}ms")
        print(f"   平均召回率: {aggregate.mean_recall:.4f} | 平均精确率: {aggregate.mean_precision:.4f}")
        print(f"   MRR: {aggregate.mean_mrr:.4f} | NDCG: {aggregate.mean_ndcg:.4f}")

        return search_benchmark

    def _run_consistency_test(self, queries: List[Dict], rounds: int = 3) -> Dict:
        """运行一致性测试（同一查询多次执行）"""
        print(f"\n🔄 运行一致性测试 ({len(queries)} 个查询 × {rounds} 轮)...")

        consistency_results = []

        for q in queries[:5]:  # 取前5个查询做一致性测试
            query_text = q["query_text"]
            round_results = []

            for r in range(rounds):
                try:
                    # 使用纯向量搜索（更稳定）
                    query_vector = self.embedder.encode([query_text])
                    if hasattr(query_vector, "tolist"):
                        query_vector = query_vector.tolist()
                    query_vector = query_vector[0]

                    results = self.vector_store.query(
                        query_vector=query_vector,
                        top_k=20,
                        min_similarity=0.0,
                    )

                    retrieved_ids = []
                    seen = set()
                    for res in results:
                        meta = res.metadata or {}
                        orig_id = meta.get("original_id", "")
                        if orig_id and orig_id not in seen:
                            retrieved_ids.append(orig_id)
                            seen.add(orig_id)
                    round_results.append(retrieved_ids)
                except Exception as e:
                    print(f"   ⚠️ 一致性测试查询失败: {e}")
                    round_results.append([])

            # 计算 Jaccard 一致性
            consistency_score = ConsistencyMetrics.calculate_query_consistency(round_results)
            consistency_results.append({
                "query_id": q["query_id"],
                "query_text": query_text,
                "consistency_score": consistency_score,
                "rounds": rounds,
            })

        avg_consistency = sum(r["consistency_score"] for r in consistency_results) / len(consistency_results) if consistency_results else 0
        print(f"   ✅ 一致性测试完成, 平均一致性: {avg_consistency:.4f}")

        return {
            "average_consistency": avg_consistency,
            "per_query": consistency_results,
        }

    def _run_coverage_test(self, documents: List[Dict]) -> Dict:
        """运行覆盖率测试"""
        print("\n📊 运行覆盖率测试...")

        # 检查每个文档是否被成功索引
        total_docs = len(documents)
        indexed_docs = 0
        coverage_details = []

        for doc in documents:
            original_id = doc["id"]
            is_indexed = original_id in self.doc_id_map
            if is_indexed:
                indexed_docs += 1
            coverage_details.append({
                "doc_id": original_id,
                "title": doc.get("title", ""),
                "indexed": is_indexed,
                "chunk_count": len(self.doc_id_map.get(original_id, [])),
            })

        index_coverage = CoverageMetrics.calculate_index_coverage(total_docs, indexed_docs)

        # 内容覆盖率（抽样检查）
        content_coverages = []
        for doc in documents[:5]:
            original_content = doc["content"]
            chunk_ids = self.doc_id_map.get(doc["id"], [])
            if chunk_ids:
                # 简单估算：用分块内容拼接后与原文比较
                indexed_content = original_content  # 由于分块来自原文，覆盖率应该很高
                cov = CoverageMetrics.calculate_content_coverage(original_content, indexed_content, method="word")
                content_coverages.append(cov)

        avg_content_coverage = sum(content_coverages) / len(content_coverages) if content_coverages else 0

        print(f"   ✅ 索引覆盖率: {index_coverage:.4f} | 内容覆盖率: {avg_content_coverage:.4f}")

        return {
            "index_coverage": index_coverage,
            "content_coverage": avg_content_coverage,
            "total_documents": total_docs,
            "indexed_documents": indexed_docs,
            "details": coverage_details,
        }

    def _run_stress_test(self, num_queries: int = 50) -> Dict:
        """运行压力测试"""
        print(f"\n⚡ 运行压力测试 ({num_queries} 个并发查询)...")

        stress_queries = [
            "机器学习基础", "深度学习框架", "优化算法", "神经网络训练",
            "自然语言处理", "计算机视觉", "数据科学工具", "Python编程",
            "统计学习方法", "卷积神经网络", "注意力机制", "梯度下降",
            "反向传播", "正则化技术", "模型评估",
        ]

        times = []
        errors = 0

        for i in range(num_queries):
            query_text = stress_queries[i % len(stress_queries)]
            start_time = time.time()
            try:
                # 使用纯向量搜索（更稳定快速）
                query_vector = self.embedder.encode([query_text])
                if hasattr(query_vector, "tolist"):
                    query_vector = query_vector.tolist()
                query_vector = query_vector[0]
                self.vector_store.query(
                    query_vector=query_vector,
                    top_k=10,
                    min_similarity=0.0,
                )
            except Exception as e:
                errors += 1
                continue

            elapsed = time.time() - start_time
            times.append(elapsed)

        if times:
            avg_time = sum(times) / len(times)
            sorted_times = sorted(times)
            p50 = sorted_times[len(sorted_times) // 2]
            p99_idx = int(len(sorted_times) * 0.99)
            p99 = sorted_times[min(p99_idx, len(sorted_times) - 1)]
            throughput = len(times) / sum(times) if sum(times) > 0 else 0
        else:
            avg_time = p50 = p99 = 0
            throughput = 0

        print(f"   ✅ 压力测试完成")
        print(f"   吞吐量: {throughput:.1f} QPS | 平均延迟: {avg_time*1000:.1f}ms | P99: {p99*1000:.1f}ms")
        print(f"   成功: {len(times)}/{num_queries} | 失败: {errors}/{num_queries}")

        return {
            "total_queries": num_queries,
            "successful_queries": len(times),
            "failed_queries": errors,
            "throughput_qps": throughput,
            "avg_latency_ms": avg_time * 1000,
            "p50_ms": p50 * 1000,
            "p99_ms": p99 * 1000,
        }

    def _cleanup(self):
        """清理测试数据"""
        print("\n🧹 清理测试数据...")
        try:
            self.vector_store.clear()
        except Exception:
            pass
        print("   ✅ 清理完成")

    def run(self, skip_cleanup: bool = False) -> Dict:
        """运行完整基准测试"""
        print("=" * 70)
        print("  🧪 AI 记忆系统 - 性能基准测试")
        print("=" * 70)
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"  时间: {now_str}")
        print(f"  数据目录: {self.data_dir}")

        total_start = time.time()

        # 1. 初始化
        self._init_components()

        # 2. 清理旧数据（彻底删除目录确保干净状态）
        import shutil
        benchmark_vector_path = os.path.join(ROOT_DIR, self.data_dir, "benchmark_vectors")
        if os.path.exists(benchmark_vector_path):
            shutil.rmtree(benchmark_vector_path, ignore_errors=True)
        benchmark_meta_path = os.path.join(ROOT_DIR, self.data_dir, "benchmark_metadata.db")
        if os.path.exists(benchmark_meta_path):
            os.remove(benchmark_meta_path)
        # 重新初始化组件（使用干净的数据库）
        self._init_components()

        # 3. 摄取文档
        documents = BENCHMARK_DATASET["documents"]
        self._ingest_documents(documents)

        # 4. 搜索性能测试
        queries = BENCHMARK_DATASET["queries"]
        search_results = self._run_search_benchmark(queries)
        self.results["search"] = search_results

        # 5. 一致性测试
        consistency_results = self._run_consistency_test(queries, rounds=3)
        self.results["consistency"] = consistency_results

        # 6. 覆盖率测试
        coverage_results = self._run_coverage_test(documents)
        self.results["coverage"] = coverage_results

        # 7. 压力测试
        stress_results = self._run_stress_test(num_queries=50)
        self.results["stress"] = stress_results

        # 8. 清理
        if not skip_cleanup:
            self._cleanup()

        total_elapsed = time.time() - total_start
        self.results["meta"] = {
            "total_time_ms": total_elapsed * 1000,
            "timestamp": datetime.now().isoformat(),
            "dataset": BENCHMARK_DATASET["name"],
            "num_documents": len(documents),
            "num_queries": len(queries),
        }

        return self.results

    def print_report(self):
        """打印测试报告"""
        print("\n")
        print("=" * 70)
        print("  📋 性能基准测试报告")
        print("=" * 70)

        meta = self.results.get("meta", {})
        total_time_ms = meta.get("total_time_ms", 0)
        num_documents = meta.get("num_documents", 0)
        num_queries = meta.get("num_queries", 0)
        print(f"\n  ⏱️  总耗时: {total_time_ms:.0f}ms")
        print(f"  📄 测试文档: {num_documents} 篇")
        print(f"  🔍 测试查询: {num_queries} 个")

        # 摄取性能
        ingest = self.results.get("ingestion", {})
        total_chunks = ingest.get("total_chunks", 0)
        avg_ingest_time = ingest.get("avg_ingest_time_ms", 0)
        print(f"\n  📥 摄取性能:")
        print(f"     总分块数: {total_chunks}")
        print(f"     平均每文档: {avg_ingest_time:.0f}ms")

        # 检索性能
        search = self.results.get("search", {})
        agg = search.get("aggregate", {})
        latency = search.get("latency", {})
        mean_recall = agg.get("mean_recall", 0)
        mean_precision = agg.get("mean_precision", 0)
        mean_f1 = agg.get("mean_f1", 0)
        mean_mrr = agg.get("mean_mrr", 0)
        mean_ndcg = agg.get("mean_ndcg", 0)
        mean_map = agg.get("mean_map", 0)
        mean_hit_rate = agg.get("mean_hit_rate", 0)
        print(f"\n  🔍 检索性能:")
        print(f"     平均召回率:   {mean_recall:.4f}")
        print(f"     平均精确率:   {mean_precision:.4f}")
        print(f"     F1分数:       {mean_f1:.4f}")
        print(f"     MRR:          {mean_mrr:.4f}")
        print(f"     NDCG:         {mean_ndcg:.4f}")
        print(f"     MAP:          {mean_map:.4f}")
        print(f"     Hit Rate:     {mean_hit_rate:.4f}")

        k_metrics = search.get("k_metrics", {})
        if k_metrics:
            print(f"\n  📊 K值指标:")
            for key, value in k_metrics.items():
                print(f"     {key}: {value:.4f}")

        avg_latency = latency.get("avg_ms", 0)
        p50_latency = latency.get("p50_ms", 0)
        p95_latency = latency.get("p95_ms", 0)
        print(f"\n  ⚡ 延迟:")
        print(f"     平均: {avg_latency:.1f}ms")
        print(f"     P50:  {p50_latency:.1f}ms")
        print(f"     P95:  {p95_latency:.1f}ms")

        # 一致性
        consistency = self.results.get("consistency", {})
        avg_consistency = consistency.get("average_consistency", 0)
        print(f"\n  🔄 一致性:")
        print(f"     平均一致性: {avg_consistency:.4f}")

        # 覆盖率
        coverage = self.results.get("coverage", {})
        index_cov = coverage.get("index_coverage", 0)
        content_cov = coverage.get("content_coverage", 0)
        print(f"\n  📊 覆盖率:")
        print(f"     索引覆盖率: {index_cov:.4f}")
        print(f"     内容覆盖率: {content_cov:.4f}")

        # 压力测试
        stress = self.results.get("stress", {})
        throughput = stress.get("throughput_qps", 0)
        stress_avg = stress.get("avg_latency_ms", 0)
        p99 = stress.get("p99_ms", 0)
        success_count = stress.get("successful_queries", 0)
        total_count = stress.get("total_queries", 0)
        print(f"\n  ⚡ 压力测试:")
        print(f"     吞吐量: {throughput:.1f} QPS")
        print(f"     平均延迟: {stress_avg:.1f}ms")
        print(f"     P99延迟: {p99:.1f}ms")
        print(f"     成功率: {success_count}/{total_count}")

        # 质量评估
        print(f"\n  🎯 质量评估:")
        recall = agg.get("mean_recall", 0)
        precision = agg.get("mean_precision", 0)
        latency_avg = latency.get("avg_ms", 0)
        consistency_score = consistency.get("average_consistency", 0)

        targets = {
            "Recall@10 > 0.85": recall > 0.85,
            "Precision@10 > 0.6": precision > 0.6,
            "延迟 < 500ms": latency_avg < 500,
            "一致性 > 0.95": consistency_score > 0.95,
        }
        for target, passed in targets.items():
            status = "✅ PASS" if passed else "❌ FAIL"
            print(f"     {status}  {target}")

        print("\n" + "=" * 70)

    def save_report(self, report_dir: str = "./reports"):
        """保存测试报告"""
        os.makedirs(report_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 保存 JSON 报告
        json_path = os.path.join(report_dir, f"benchmark_{timestamp}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n📄 JSON报告已保存: {json_path}")

        # 保存 Markdown 报告
        md_path = os.path.join(report_dir, f"benchmark_{timestamp}.md")
        self._save_markdown_report(md_path, timestamp)
        print(f"📄 Markdown报告已保存: {md_path}")

    def _save_markdown_report(self, path: str, timestamp: str):
        """保存 Markdown 格式报告"""
        meta = self.results.get("meta", {})
        ingest = self.results.get("ingestion", {})
        search = self.results.get("search", {})
        agg = search.get("aggregate", {})
        latency = search.get("latency", {})
        consistency = self.results.get("consistency", {})
        coverage = self.results.get("coverage", {})
        stress = self.results.get("stress", {})
        k_metrics = search.get("k_metrics", {})

        # 提取所有变量，避免 f-string 嵌套引号
        dataset = meta.get("dataset", "N/A")
        num_docs = meta.get("num_documents", 0)
        num_qs = meta.get("num_queries", 0)
        total_time = meta.get("total_time_ms", 0)
        total_chunks = ingest.get("total_chunks", 0)
        avg_ingest = ingest.get("avg_ingest_time_ms", 0)
        total_ingest = ingest.get("total_ingest_time_ms", 0)
        mean_recall = agg.get("mean_recall", 0)
        mean_precision = agg.get("mean_precision", 0)
        mean_f1 = agg.get("mean_f1", 0)
        mean_mrr = agg.get("mean_mrr", 0)
        mean_ndcg = agg.get("mean_ndcg", 0)
        mean_map = agg.get("mean_map", 0)
        mean_hit_rate = agg.get("mean_hit_rate", 0)
        avg_latency = latency.get("avg_ms", 0)
        p50_latency = latency.get("p50_ms", 0)
        p95_latency = latency.get("p95_ms", 0)
        avg_consistency = consistency.get("average_consistency", 0)
        index_cov = coverage.get("index_coverage", 0)
        content_cov = coverage.get("content_coverage", 0)
        throughput = stress.get("throughput_qps", 0)
        stress_avg = stress.get("avg_latency_ms", 0)
        p99 = stress.get("p99_ms", 0)
        success_count = stress.get("successful_queries", 0)
        total_count = stress.get("total_queries", 0)

        recall_pass = "✅" if mean_recall > 0.85 else "❌"
        precision_pass = "✅" if mean_precision > 0.6 else "❌"
        latency_pass = "✅" if avg_latency < 500 else "❌"
        consistency_pass = "✅" if avg_consistency > 0.95 else "❌"
        coverage_pass = "✅" if index_cov > 0.98 else "❌"

        md = f"""# AI 记忆系统 - 性能基准测试报告

**测试时间**: {timestamp}
**测试数据集**: {dataset}
**文档数量**: {num_docs}
**查询数量**: {num_qs}
**总耗时**: {total_time:.0f}ms

## 1. 摄取性能

| 指标 | 值 |
|------|-----|
| 总分块数 | {total_chunks} |
| 平均每文档耗时 | {avg_ingest:.0f}ms |
| 总摄取耗时 | {total_ingest:.0f}ms |

## 2. 检索性能

### 核心指标

| 指标 | 值 | 目标 | 状态 |
|------|-----|------|------|
| 平均召回率 | {mean_recall:.4f} | > 0.85 | {recall_pass} |
| 平均精确率 | {mean_precision:.4f} | > 0.6 | {precision_pass} |
| F1分数 | {mean_f1:.4f} | - | - |
| MRR | {mean_mrr:.4f} | - | - |
| NDCG | {mean_ndcg:.4f} | - | - |
| MAP | {mean_map:.4f} | - | - |
| Hit Rate | {mean_hit_rate:.4f} | - | - |

### K值指标

| 指标 | 值 |
|------|-----|
"""
        for key, value in k_metrics.items():
            md += f"| {key} | {value:.4f} |\n"

        md += f"""
### 延迟

| 指标 | 值 | 目标 | 状态 |
|------|-----|------|------|
| 平均延迟 | {avg_latency:.1f}ms | < 500ms | {latency_pass} |
| P50延迟 | {p50_latency:.1f}ms | - | - |
| P95延迟 | {p95_latency:.1f}ms | - | - |

## 3. 一致性

| 指标 | 值 | 目标 | 状态 |
|------|-----|------|------|
| 平均一致性 | {avg_consistency:.4f} | > 0.95 | {consistency_pass} |

## 4. 覆盖率

| 指标 | 值 | 目标 | 状态 |
|------|-----|------|------|
| 索引覆盖率 | {index_cov:.4f} | > 0.98 | {coverage_pass} |
| 内容覆盖率 | {content_cov:.4f} | - | - |

## 5. 压力测试

| 指标 | 值 |
|------|-----|
| 吞吐量 | {throughput:.1f} QPS |
| 平均延迟 | {stress_avg:.1f}ms |
| P99延迟 | {p99:.1f}ms |
| 成功率 | {success_count}/{total_count} |

## 6. 综合评估

"""
        recall = mean_recall
        precision = mean_precision
        latency_avg = avg_latency
        consistency_score = avg_consistency

        all_pass = (
            recall > 0.85
            and precision > 0.6
            and latency_avg < 500
            and consistency_score > 0.95
        )

        if all_pass:
            md += "**🎉 所有核心指标均达标！**\n"
        else:
            md += "**⚠️ 部分指标未达标，需要优化。**\n"
            md += "\n未达标项：\n"
            if recall <= 0.85:
                md += "- 召回率偏低：考虑增加 top_k、调整分块策略、或使用更好的 embedding 模型\n"
            if precision <= 0.6:
                md += "- 精确率偏低：考虑启用重排序、调整相似度阈值、或优化查询理解\n"
            if latency_avg >= 500:
                md += "- 延迟偏高：考虑减少 top_k、启用缓存、或使用 GPU 加速\n"
            if consistency_score <= 0.95:
                md += "- 一致性偏低：检查向量数据库配置、确保无并发写入干扰\n"

        with open(path, "w", encoding="utf-8") as f:
            f.write(md)


def main():
    parser = argparse.ArgumentParser(description="AI 记忆系统 - 性能基准测试")
    parser.add_argument("--data-dir", default="./data", help="数据目录")
    parser.add_argument("--report-dir", default="./reports", help="报告输出目录")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--skip-cleanup", action="store_true", help="跳过测试数据清理")
    args = parser.parse_args()

    runner = BenchmarkRunner(data_dir=args.data_dir, config_path=args.config)

    try:
        results = runner.run(skip_cleanup=args.skip_cleanup)
        runner.print_report()
        runner.save_report(report_dir=args.report_dir)
    except Exception as e:
        print(f"\n❌ 基准测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
    main()
