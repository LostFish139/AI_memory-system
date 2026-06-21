# 结果重排序模块
"""
Cross-encoder 重排序和多种重排序策略实现
"""

from typing import List, Dict, Any, Optional
import numpy as np
from dataclasses import dataclass
from abc import ABC, abstractmethod
from collections import defaultdict
import math

from .semantic_search import SearchResult

@dataclass
class RerankQuery:
    """重排序查询数据类"""
    query_text: str
    results: List[SearchResult]
    top_k: Optional[int] = None
    method: str = "cross_encoder"  # cross_encoder, diversity, recency, hybrid

@dataclass
class RankedResult:
    """重排序结果数据类"""
    result: SearchResult
    original_score: float
    reranked_score: float
    score_components: Dict[str, float]  # 分数组成明细


class BaseReranker(ABC):
    """基础重排序器抽象类"""

    @abstractmethod
    def rerank(self, query: RerankQuery) -> List[SearchResult]:
        """重排序主逻辑"""
        pass

    @abstractmethod
    def calculate_score(self, query_text: str, result: SearchResult) -> float:
        """计算单个结果的重排序分数"""
        pass


class CrossEncoderReranker(BaseReranker):
    """Cross-Encoder 重排序器
    使用预训练的 cross-encoder 模型进行精排
    """

    def __init__(self,
                 model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 device: str = "cpu",
                 batch_size: int = 32):
        """
        初始化 Cross-Encoder 重排序器

        Args:
            model_name: 模型名称
            device: 设备 (cpu, cuda)
            batch_size: 批处理大小
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.model = None
        self.tokenizer = None

        self._load_model()

    def _load_model(self):
        """加载模型"""
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_name, device=self.device)
        except ImportError:
            raise ImportError("CrossEncoder 需要安装 sentence-transformers: pip install sentence-transformers")
        except Exception as e:
            raise RuntimeError(f"加载模型失败: {e}")

    def calculate_score(self, query_text: str, result: SearchResult) -> float:
        """
        计算 cross-encoder 分数

        Args:
            query_text: 查询文本
            result: 搜索结果

        Returns:
            重排序分数
        """
        if not self.model:
            return result.similarity

        # 构建输入对
        text_a = query_text
        text_b = result.content or ""

        if not text_b:
            return result.similarity

        try:
            # 计算分数
            score = self.model.predict([(text_a, text_b)])[0]
            return float(score)
        except Exception:
            return result.similarity

    def rerank(self, query: RerankQuery) -> List[SearchResult]:
        """
        Cross-encoder 重排序

        Args:
            query: 重排序查询

        Returns:
            重排序后的结果
        """
        if not self.model or not query.results:
            return query.results

        # 准备输入对
        pairs = []
        for result in query.results:
            text_b = result.content or ""
            if text_b:
                pairs.append((query.query_text, text_b))
            else:
                pairs.append((query.query_text, result.title or ""))

        # 分批计算分数
        all_scores = []
        for i in range(0, len(pairs), self.batch_size):
            batch_pairs = pairs[i:i + self.batch_size]
            try:
                batch_scores = self.model.predict(batch_pairs)
                all_scores.extend(batch_scores)
            except Exception as e:
                # 如果批处理失败，逐个计算
                for pair in batch_pairs:
                    try:
                        score = self.model.predict([pair])[0]
                        all_scores.append(score)
                    except:
                        all_scores.append(0.0)

        # 更新结果分数并排序
        reranked_results = []
        for result, new_score in zip(query.results, all_scores):
            # 创建新的结果对象，保留原始信息
            reranked_result = SearchResult(
                id=result.id,
                content_id=result.content_id,
                title=result.title,
                similarity=float(new_score),
                distance=result.distance,
                metadata=result.metadata,
                content=result.content,
                chunk_info=result.chunk_info,
                source=result.source,
                created_at=result.created_at,
                tags=result.tags
            )
            reranked_results.append(reranked_result)

        # 按新分数排序
        reranked_results.sort(key=lambda x: x.similarity, reverse=True)

        # 限制返回数量
        if query.top_k:
            reranked_results = reranked_results[:query.top_k]

        return reranked_results


class DiversityReranker(BaseReranker):
    """多样性重排序器
    使用 MMR (Maximal Marginal Relevance) 算法提高结果多样性
    """

    def __init__(self,
                 diversity_lambda: float = 0.5,
                 similarity_threshold: float = 0.8):
        """
        初始化多样性重排序器

        Args:
            diversity_lambda: 多样性权重 (0-1)，越大越注重多样性
            similarity_threshold: 相似度阈值，超过则认为结果相似
        """
        self.diversity_lambda = diversity_lambda
        self.similarity_threshold = similarity_threshold

    def calculate_score(self, query_text: str, result: SearchResult) -> float:
        """多样性重排序器不使用单独的分数计算"""
        return result.similarity

    def rerank(self, query: RerankQuery) -> List[SearchResult]:
        """
        MMR 多样性重排序

        Args:
            query: 重排序查询

        Returns:
            重排序后的结果
        """
        if not query.results:
            return []

        # 如果结果数量小于等于 top_k，直接返回
        if query.top_k and len(query.results) <= query.top_k:
            return query.results

        # 使用 MMR 算法
        selected_results = []
        remaining_results = query.results.copy()

        # 选择第一个结果（分数最高的）
        if remaining_results:
            selected_results.append(remaining_results.pop(0))

        # 迭代选择结果
        while remaining_results and (not query.top_k or len(selected_results) < query.top_k):
            best_score = -1
            best_index = -1

            for i, candidate in enumerate(remaining_results):
                # 计算 MMR 分数
                relevance_score = candidate.similarity

                # 计算与已选结果的最大相似度
                max_similarity = 0.0
                for selected in selected_results:
                    # 使用向量相似度（如果有）
                    if candidate.distance is not None and selected.distance is not None:
                        # 近似计算相似度
                        similarity = 1.0 - abs(candidate.distance - selected.distance)
                        max_similarity = max(max_similarity, similarity)
                    else:
                        # 使用元数据相似度
                        max_similarity = max(max_similarity, self._calculate_metadata_similarity(candidate, selected))

                # MMR 分数
                mmr_score = (
                    self.diversity_lambda * relevance_score -
                    (1 - self.diversity_lambda) * max_similarity
                )

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_index = i

            if best_index >= 0:
                selected_results.append(remaining_results.pop(best_index))

        return selected_results

    def _calculate_metadata_similarity(self,
                                     result1: SearchResult,
                                     result2: SearchResult) -> float:
        """
        计算元数据相似度

        Args:
            result1: 结果1
            result2: 结果2

        Returns:
            相似度分数
        """
        similarity = 0.0

        # 标签相似度
        if result1.tags and result2.tags:
            common_tags = set(result1.tags) & set(result2.tags)
            similarity += len(common_tags) / max(len(set(result1.tags) | set(result2.tags)), 1) * 0.3

        # 内容类型相似度
        if result1.metadata and result2.metadata:
            if result1.metadata.get('content_type') == result2.metadata.get('content_type'):
                similarity += 0.3

        # 来源相似度
        if result1.source and result2.source:
            if result1.source == result2.source:
                similarity += 0.4

        return similarity


class RecencyReranker(BaseReranker):
    """时间重排序器
    根据文档的发布时间调整排序
    """

    def __init__(self,
                 time_decay_factor: float = 0.1,
                 reference_date: Optional[Any] = None):
        """
        初始化时间重排序器

        Args:
            time_decay_factor: 时间衰减因子，越大越重视新鲜度
            reference_date: 参考日期（默认为当前时间）
        """
        self.time_decay_factor = time_decay_factor
        self.reference_date = reference_date

    def calculate_score(self, query_text: str, result: SearchResult) -> float:
        """时间重排序器不使用单独的分数计算"""
        return result.similarity

    def rerank(self, query: RerankQuery) -> List[SearchResult]:
        """
        时间重排序

        Args:
            query: 重排序查询

        Returns:
            重排序后的结果
        """
        from datetime import datetime

        if not query.results:
            return []

        reference_date = self.reference_date or datetime.now()

        # 计算每个结果的时间分数
        reranked_results = []
        for result in query.results:
            # 获取创建时间
            created_at = result.created_at
            if not created_at:
                # 如果没有创建时间，使用最低时间分数
                time_score = 0.0
            else:
                # 计算时间差（天）
                time_diff = (reference_date - created_at).total_seconds() / (24 * 3600)
                # 计算时间衰减分数
                time_score = math.exp(-self.time_decay_factor * time_diff)

            # 融合原始分数和时间分数
            final_score = result.similarity * (1.0 + time_score * 0.3)  # 时间因素占30%

            # 创建新的结果对象
            reranked_result = SearchResult(
                id=result.id,
                content_id=result.content_id,
                title=result.title,
                similarity=final_score,
                distance=result.distance,
                metadata=result.metadata,
                content=result.content,
                chunk_info=result.chunk_info,
                source=result.source,
                created_at=result.created_at,
                tags=result.tags
            )
            reranked_results.append(reranked_result)

        # 按新分数排序
        reranked_results.sort(key=lambda x: x.similarity, reverse=True)

        # 限制返回数量
        if query.top_k:
            reranked_results = reranked_results[:query.top_k]

        return reranked_results


class HybridReranker(BaseReranker):
    """混合重排序器
    组合多种重排序策略
    """

    def __init__(self,
                 rerankers: List[BaseReranker],
                 weights: Optional[List[float]] = None):
        """
        初始化混合重排序器

        Args:
            rerankers: 重排序器列表
            weights: 权重列表（和应为1.0）
        """
        self.rerankers = rerankers
        self.weights = weights or [1.0 / len(rerankers)] * len(rerankers)

        if len(self.rerankers) != len(self.weights):
            raise ValueError("重排序器和权重的数量必须相同")

        # 归一化权重
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]

    def calculate_score(self, query_text: str, result: SearchResult) -> float:
        """混合重排序器不使用单独的分数计算"""
        return result.similarity

    def rerank(self, query: RerankQuery) -> List[SearchResult]:
        """
        混合重排序

        Args:
            query: 重排序查询

        Returns:
            重排序后的结果
        """
        if not query.results:
            return []

        # 为每个重排序器计算分数
        all_scores = []
        for reranker, weight in zip(self.rerankers, self.weights):
            # 获取重排序结果
            reranked = reranker.rerank(RerankQuery(
                query_text=query.query_text,
                results=query.results,
                top_k=None  # 不限制数量，获取所有分数
            ))

            # 构建内容ID到分数的映射
            score_map = {result.content_id: result.similarity for result in reranked}
            all_scores.append((score_map, weight))

        # 融合分数
        fused_scores = defaultdict(float)
        for score_map, weight in all_scores:
            for content_id, score in score_map.items():
                fused_scores[content_id] += score * weight

        # 更新结果分数
        reranked_results = []
        for result in query.results:
            new_score = fused_scores.get(result.content_id, result.similarity)
            reranked_result = SearchResult(
                id=result.id,
                content_id=result.content_id,
                title=result.title,
                similarity=new_score,
                distance=result.distance,
                metadata=result.metadata,
                content=result.content,
                chunk_info=result.chunk_info,
                source=result.source,
                created_at=result.created_at,
                tags=result.tags
            )
            reranked_results.append(reranked_result)

        # 按新分数排序
        reranked_results.sort(key=lambda x: x.similarity, reverse=True)

        # 限制返回数量
        if query.top_k:
            reranked_results = reranked_results[:query.top_k]

        return reranked_results


class RerankerFactory:
    """重排序器工厂"""

    @staticmethod
    def create_reranker(
        method: str = "cross_encoder",
        config: Optional[Dict[str, Any]] = None
    ) -> BaseReranker:
        """
        创建重排序器

        Args:
            method: 重排序方法 (cross_encoder, diversity, recency, hybrid)
            config: 配置参数

        Returns:
            重排序器实例
        """
        config = config or {}

        if method == "cross_encoder":
            return CrossEncoderReranker(
                model_name=config.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
                device=config.get("device", "cpu"),
                batch_size=config.get("batch_size", 32)
            )
        elif method == "diversity":
            return DiversityReranker(
                diversity_lambda=config.get("diversity_lambda", 0.5),
                similarity_threshold=config.get("similarity_threshold", 0.8)
            )
        elif method == "recency":
            return RecencyReranker(
                time_decay_factor=config.get("time_decay_factor", 0.1)
            )
        elif method == "hybrid":
            # 创建多个重排序器
            rerankers = []
            weights = config.get("weights", [0.4, 0.3, 0.3])

            # Cross-encoder
            if config.get("use_cross_encoder", True):
                rerankers.append(RerankerFactory.create_reranker("cross_encoder"))

            # Diversity
            if config.get("use_diversity", True):
                rerankers.append(RerankerFactory.create_reranker("diversity"))

            # Recency
            if config.get("use_recency", True):
                rerankers.append(RerankerFactory.create_reranker("recency"))

            return HybridReranker(rerankers=rerankers, weights=weights)
        else:
            raise ValueError(f"不支持的重排序方法: {method}")

    @staticmethod
    def create_rerank_pipeline(
        methods: List[str],
        configs: Optional[List[Dict[str, Any]]] = None
    ) -> List[BaseReranker]:
        """
        创建重排序流水线

        Args:
            methods: 方法列表
            configs: 配置列表

        Returns:
            重排序器列表
        """
        configs = configs or [{} for _ in methods]

        rerankers = []
        for method, config in zip(methods, configs):
            reranker = RerankerFactory.create_reranker(method, config)
            rerankers.append(reranker)

        return rerankers

    @staticmethod
    def apply_pipeline(
        query_text: str,
        results: List[SearchResult],
        rerankers: List[BaseReranker],
        top_k: Optional[int] = None
    ) -> List[SearchResult]:
        """
        应用重排序流水线

        Args:
            query_text: 查询文本
            results: 初始结果
            rerankers: 重排序器列表
            top_k: 返回数量限制

        Returns:
            最终重排序结果
        """
        current_results = results

        for reranker in rerankers:
            query = RerankQuery(
                query_text=query_text,
                results=current_results,
                top_k=top_k
            )
            current_results = reranker.rerank(query)

        return current_results