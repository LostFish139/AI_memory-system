# 评估指标模块
"""
核心评估指标计算
包括召回率、精确率、MRR、NDCG等
"""

from typing import List, Dict, Any, Set, Tuple
from dataclasses import dataclass
import math
from collections import defaultdict
import numpy as np
import re

@dataclass
class EvaluationQuery:
    """评估查询数据类"""
    query_id: str
    query_text: str
    relevant_items: Set[str]  # 相关项ID集合
    retrieved_items: List[str]  # 检索到的项ID列表（按排名）

@dataclass
class EvaluationMetrics:
    """评估指标数据类"""
    query_id: str
    recall: float
    precision: float
    f1_score: float
    mrr: float
    ndcg: float
    map_score: float  # Mean Average Precision
    hit_rate: float  # Hit Rate@K
    average_precision: float

@dataclass
class AggregateMetrics:
    """聚合指标数据类"""
    mean_recall: float
    mean_precision: float
    mean_f1_score: float
    mean_mrr: float
    mean_ndcg: float
    mean_map: float
    mean_hit_rate: float
    query_count: int
    metrics_by_query: Dict[str, EvaluationMetrics]


class MetricsCalculator:
    """指标计算器"""

    def __init__(self, k_values: List[int] = None):
        """
        初始化指标计算器

        Args:
            k_values: K值列表（用于@K指标），默认为[5, 10, 20]
        """
        self.k_values = k_values or [5, 10, 20]

    def evaluate(self, query: EvaluationQuery) -> EvaluationMetrics:
        """
        评估单个查询

        Args:
            query: 评估查询

        Returns:
            评估指标
        """
        if not query.relevant_items:
            return self._empty_metrics(query.query_id)

        # 计算基础指标
        recall = self._calculate_recall(query.relevant_items, query.retrieved_items)
        precision = self._calculate_precision(query.relevant_items, query.retrieved_items)
        f1_score = self._calculate_f1(recall, precision)

        # 计算排序指标
        mrr = self._calculate_mrr(query.relevant_items, query.retrieved_items)
        ndcg = self._calculate_ndcg(query.relevant_items, query.retrieved_items)
        average_precision = self._calculate_average_precision(query.relevant_items, query.retrieved_items)

        # 计算 Hit Rate
        hit_rate = self._calculate_hit_rate(query.relevant_items, query.retrieved_items, k=self.k_values[0] if self.k_values else 10)

        # 计算 MAP（这里使用当前查询的AP）
        map_score = average_precision

        return EvaluationMetrics(
            query_id=query.query_id,
            recall=recall,
            precision=precision,
            f1_score=f1_score,
            mrr=mrr,
            ndcg=ndcg,
            map_score=map_score,
            hit_rate=hit_rate,
            average_precision=average_precision
        )

    def evaluate_batch(self, queries: List[EvaluationQuery]) -> AggregateMetrics:
        """
        评估批量查询

        Args:
            queries: 评估查询列表

        Returns:
            聚合指标
        """
        if not queries:
            return self._empty_aggregate_metrics()

        metrics_list = []
        for query in queries:
            metrics = self.evaluate(query)
            metrics_list.append(metrics)

        # 计算平均值
        mean_recall = sum(m.recall for m in metrics_list) / len(metrics_list)
        mean_precision = sum(m.precision for m in metrics_list) / len(metrics_list)
        mean_f1_score = sum(m.f1_score for m in metrics_list) / len(metrics_list)
        mean_mrr = sum(m.mrr for m in metrics_list) / len(metrics_list)
        mean_ndcg = sum(m.ndcg for m in metrics_list) / len(metrics_list)
        mean_map = sum(m.map_score for m in metrics_list) / len(metrics_list)
        mean_hit_rate = sum(m.hit_rate for m in metrics_list) / len(metrics_list)

        # 构建按查询的指标字典
        metrics_by_query = {m.query_id: m for m in metrics_list}

        return AggregateMetrics(
            mean_recall=mean_recall,
            mean_precision=mean_precision,
            mean_f1_score=mean_f1_score,
            mean_mrr=mean_mrr,
            mean_ndcg=mean_ndcg,
            mean_map=mean_map,
            mean_hit_rate=mean_hit_rate,
            query_count=len(queries),
            metrics_by_query=metrics_by_query
        )

    def evaluate_at_k(self,
                     queries: List[EvaluationQuery],
                     k: int) -> Dict[str, float]:
        """
        评估特定K值的指标

        Args:
            queries: 评估查询列表
            k: K值

        Returns:
            指标字典
        """
        recall_list = []
        precision_list = []
        hit_rate_list = []

        for query in queries:
            # 限制检索结果为前K个
            retrieved_at_k = query.retrieved_items[:k]

            recall = self._calculate_recall(query.relevant_items, retrieved_at_k)
            precision = self._calculate_precision(query.relevant_items, retrieved_at_k)
            hit_rate = self._calculate_hit_rate(query.relevant_items, retrieved_at_k, k)

            recall_list.append(recall)
            precision_list.append(precision)
            hit_rate_list.append(hit_rate)

        return {
            f'recall@{k}': sum(recall_list) / len(recall_list) if recall_list else 0.0,
            f'precision@{k}': sum(precision_list) / len(precision_list) if precision_list else 0.0,
            f'hit_rate@{k}': sum(hit_rate_list) / len(hit_rate_list) if hit_rate_list else 0.0
        }

    def _calculate_recall(self,
                         relevant_items: Set[str],
                         retrieved_items: List[str]) -> float:
        """
        计算召回率

        Args:
            relevant_items: 相关项集合
            retrieved_items: 检索到的项列表

        Returns:
            召回率
        """
        if not relevant_items:
            return 0.0

        relevant_retrieved = len(set(retrieved_items) & relevant_items)
        return relevant_retrieved / len(relevant_items)

    def _calculate_precision(self,
                            relevant_items: Set[str],
                            retrieved_items: List[str]) -> float:
        """
        计算精确率

        Args:
            relevant_items: 相关项集合
            retrieved_items: 检索到的项列表

        Returns:
            精确率
        """
        if not retrieved_items:
            return 0.0

        relevant_retrieved = len(set(retrieved_items) & relevant_items)
        return relevant_retrieved / len(retrieved_items)

    def _calculate_f1(self, recall: float, precision: float) -> float:
        """
        计算F1分数

        Args:
            recall: 召回率
            precision: 精确率

        Returns:
            F1分数
        """
        if recall + precision == 0:
            return 0.0
        return 2 * recall * precision / (recall + precision)

    def _calculate_mrr(self,
                      relevant_items: Set[str],
                      retrieved_items: List[str]) -> float:
        """
        计算MRR（Mean Reciprocal Rank）

        Args:
            relevant_items: 相关项集合
            retrieved_items: 检索到的项列表

        Returns:
            MRR
        """
        if not relevant_items or not retrieved_items:
            return 0.0

        for i, item in enumerate(retrieved_items):
            if item in relevant_items:
                return 1.0 / (i + 1)

        return 0.0

    def _calculate_ndcg(self,
                       relevant_items: Set[str],
                       retrieved_items: List[str]) -> float:
        """
        计算NDCG（Normalized Discounted Cumulative Gain）

        Args:
            relevant_items: 相关项集合
            retrieved_items: 检索到的项列表

        Returns:
            NDCG
        """
        if not relevant_items:
            return 0.0

        # 计算DCG
        dcg = 0.0
        for i, item in enumerate(retrieved_items):
            if item in relevant_items:
                # 相关度为1
                dcg += 1.0 / math.log2(i + 2)  # i+2 因为i从0开始

        # 计算IDCG（理想情况下的DCG）
        ideal_retrieved = sorted(relevant_items, key=lambda x: 1, reverse=True)
        idcg = 0.0
        for i, item in enumerate(ideal_retrieved):
            idcg += 1.0 / math.log2(i + 2)

        if idcg == 0:
            return 0.0

        return dcg / idcg

    def _calculate_average_precision(self,
                                    relevant_items: Set[str],
                                    retrieved_items: List[str]) -> float:
        """
        计算平均精度（Average Precision）

        Args:
            relevant_items: 相关项集合
            retrieved_items: 检索到的项列表

        Returns:
            AP
        """
        if not relevant_items or not retrieved_items:
            return 0.0

        relevant_count = 0
        precision_sum = 0.0

        for i, item in enumerate(retrieved_items):
            if item in relevant_items:
                relevant_count += 1
                precision_at_k = relevant_count / (i + 1)
                precision_sum += precision_at_k

        if relevant_count == 0:
            return 0.0

        return precision_sum / len(relevant_items)

    def _calculate_hit_rate(self,
                           relevant_items: Set[str],
                           retrieved_items: List[str],
                           k: int) -> float:
        """
        计算Hit Rate@K

        Args:
            relevant_items: 相关项集合
            retrieved_items: 检索到的项列表
            k: K值

        Returns:
            Hit Rate
        """
        if not relevant_items:
            return 0.0

        retrieved_at_k = retrieved_items[:k]
        hit = any(item in relevant_items for item in retrieved_at_k)
        return 1.0 if hit else 0.0

    def _empty_metrics(self, query_id: str) -> EvaluationMetrics:
        """空指标"""
        return EvaluationMetrics(
            query_id=query_id,
            recall=0.0,
            precision=0.0,
            f1_score=0.0,
            mrr=0.0,
            ndcg=0.0,
            map_score=0.0,
            hit_rate=0.0,
            average_precision=0.0
        )

    def _empty_aggregate_metrics(self) -> AggregateMetrics:
        """空聚合指标"""
        return AggregateMetrics(
            mean_recall=0.0,
            mean_precision=0.0,
            mean_f1_score=0.0,
            mean_mrr=0.0,
            mean_ndcg=0.0,
            mean_map=0.0,
            mean_hit_rate=0.0,
            query_count=0,
            metrics_by_query={}
        )


class HallucinationMetrics:
    """幻觉率评估指标"""

    @staticmethod
    def calculate_factual_consistency_score(
        generated_text: str,
        source_texts: List[str],
        threshold: float = 0.8
    ) -> float:
        """
        计算事实一致性分数

        Args:
            generated_text: 生成的文本
            source_texts: 源文本列表
            threshold: 相似度阈值

        Returns:
            一致性分数
        """
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

            # 编码生成文本
            gen_embedding = model.encode([generated_text])[0]

            # 编码源文本
            source_embeddings = model.encode(source_texts)

            # 计算相似度
            similarities = []
            for src_embedding in source_embeddings:
                similarity = np.dot(gen_embedding, src_embedding) / (
                    np.linalg.norm(gen_embedding) * np.linalg.norm(src_embedding)
                )
                similarities.append(similarity)

            # 计算一致性分数
            consistency_score = sum(1 for sim in similarities if sim >= threshold) / len(similarities)
            return consistency_score

        except ImportError:
            raise ImportError("需要安装 sentence-transformers: pip install sentence-transformers")
        except Exception as e:
            print(f"计算事实一致性分数时出错: {e}")
            return 0.0

    @staticmethod
    def detect_contradictions(generated_facts: List[str],
                             source_facts: List[str]) -> List[Tuple[str, str, float]]:
        """
        检测矛盾

        Args:
            generated_facts: 生成的事实
            source_facts: 源事实

        Returns:
            (生成事实, 源事实, 矛盾分数) 列表
        """
        contradictions = []

        for gen_fact in generated_facts:
            for src_fact in source_facts:
                # 简单的矛盾检测（基于关键词）
                if HallucinationMetrics._is_contradiction(gen_fact, src_fact):
                    contradictions.append((gen_fact, src_fact, 1.0))

        return contradictions

    @staticmethod
    def _is_contradiction(text1: str, text2: str) -> bool:
        """
        判断两个文本是否矛盾

        Args:
            text1: 文本1
            text2: 文本2

        Returns:
            是否矛盾
        """
        # 简单的矛盾检测规则
        negation_words = ['不', '没', '无', '未', 'no', 'not', 'never', 'none']

        text1_lower = text1.lower()
        text2_lower = text2.lower()

        # 检查是否包含否定词
        has_negation1 = any(word in text1_lower for word in negation_words)
        has_negation2 = any(word in text2_lower for word in negation_words)

        # 如果一个有否定词一个没有，且包含相似的关键词，可能是矛盾
        if has_negation1 != has_negation2:
            # 提取关键词（简化版）
            keywords1 = set(re.findall(r'\b\w+\b', text1_lower))
            keywords2 = set(re.findall(r'\b\w+\b', text2_lower))
            common_keywords = keywords1 & keywords2

            if len(common_keywords) > 3:  # 有多个共同关键词
                return True

        return False


class CoverageMetrics:
    """覆盖率评估指标"""

    @staticmethod
    def calculate_index_coverage(total_documents: int,
                                indexed_documents: int) -> float:
        """
        计算索引覆盖率

        Args:
            total_documents: 总文档数
            indexed_documents: 已索引文档数

        Returns:
            覆盖率
        """
        if total_documents == 0:
            return 0.0
        return indexed_documents / total_documents

    @staticmethod
    def calculate_content_coverage(original_content: str,
                                  indexed_content: str,
                                  method: str = "word") -> float:
        """
        计算内容覆盖率

        Args:
            original_content: 原始内容
            indexed_content: 索引内容
            method: 计算方法 (word, sentence, paragraph)

        Returns:
            覆盖率
        """
        if not original_content:
            return 0.0

        if method == "word":
            original_words = set(original_content.split())
            indexed_words = set(indexed_content.split())
        elif method == "sentence":
            import re
            original_sentences = set(re.split(r'[.!?。！？]+', original_content))
            indexed_sentences = set(re.split(r'[.!?。！？]+', indexed_content))
            # 过滤空句子
            original_sentences = {s.strip() for s in original_sentences if s.strip()}
            indexed_sentences = {s.strip() for s in indexed_sentences if s.strip()}
        else:
            return 0.0

        if not original_words:
            return 0.0

        covered = len(original_words & indexed_words)
        return covered / len(original_words)


class ConsistencyMetrics:
    """一致性评估指标"""

    @staticmethod
    def calculate_query_consistency(
        query_results: List[List[str]],
        similarity_threshold: float = 0.9
    ) -> float:
        """
        计算查询结果一致性

        Args:
            query_results: 多次查询的结果列表
            similarity_threshold: 相似度阈值

        Returns:
            一致性分数
        """
        if not query_results or len(query_results) < 2:
            return 1.0

        # 计算结果之间的相似度
        total_similarity = 0.0
        comparison_count = 0

        for i in range(len(query_results)):
            for j in range(i + 1, len(query_results)):
                similarity = ConsistencyMetrics._calculate_result_similarity(
                    query_results[i], query_results[j]
                )
                total_similarity += similarity
                comparison_count += 1

        if comparison_count == 0:
            return 1.0

        avg_similarity = total_similarity / comparison_count
        return avg_similarity

    @staticmethod
    def _calculate_result_similarity(results1: List[str],
                                   results2: List[str]) -> float:
        """
        计算两个结果列表的相似度

        Args:
            results1: 结果列表1
            results2: 结果列表2

        Returns:
            相似度
        """
        # 使用Jaccard相似度
        set1 = set(results1)
        set2 = set(results2)
        intersection = len(set1 & set2)
        union = len(set1 | set2)

        if union == 0:
            return 1.0

        return intersection / union


class MetricsFactory:
    """指标工厂"""

    @staticmethod
    def create_metrics_calculator(k_values: List[int] = None) -> MetricsCalculator:
        """
        创建指标计算器

        Args:
            k_values: K值列表

        Returns:
            指标计算器实例
        """
        return MetricsCalculator(k_values=k_values)

    @staticmethod
    def create_evaluation_query(
        query_id: str,
        query_text: str,
        relevant_items: List[str],
        retrieved_items: List[str]
    ) -> EvaluationQuery:
        """
        创建评估查询

        Args:
            query_id: 查询ID
            query_text: 查询文本
            relevant_items: 相关项ID列表
            retrieved_items: 检索到的项ID列表

        Returns:
            评估查询实例
        """
        return EvaluationQuery(
            query_id=query_id,
            query_text=query_text,
            relevant_items=set(relevant_items),
            retrieved_items=retrieved_items
        )