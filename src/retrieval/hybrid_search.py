# 混合检索模块
"""
结合语义向量和关键词的混合检索实现
支持 BM25 关键词检索 + 向量检索的融合
"""

from typing import List, Dict, Any, Optional, Tuple
import math
from collections import Counter
import re
from dataclasses import dataclass
from datetime import datetime

from .semantic_search import SemanticSearcher, SearchQuery, SearchResult
from ..storage.metadata_store import MetadataStore

@dataclass
class BM25Query:
    """BM25 查询数据类"""
    query_text: str
    top_k: int = 10
    filter_metadata: Optional[Dict[str, Any]] = None
    k1: float = 1.5
    b: float = 0.75

@dataclass
class HybridSearchQuery:
    """混合搜索查询数据类"""
    query_text: str
    top_k: int = 10
    semantic_weight: float = 0.7
    keyword_weight: float = 0.3
    filter_metadata: Optional[Dict[str, Any]] = None
    min_score: float = 0.0
    include_content: bool = True
    rerank: bool = True


class BM25Searcher:
    """BM25 关键词检索器"""

    def __init__(self, metadata_store: MetadataStore):
        """
        初始化 BM25 检索器

        Args:
            metadata_store: 元数据存储
        """
        self.metadata_store = metadata_store
        self.doc_freq = {}  # 文档频率
        self.avg_doc_length = 0.0
        self.total_docs = 0
        self.doc_lengths = {}  # 文档长度缓存

        # 初始化统计信息
        self._init_statistics()

    def _init_statistics(self):
        """初始化统计信息"""
        # 获取所有文档的统计信息
        stats = self.metadata_store.get_stats()
        self.total_docs = stats.get('total_records', 0)

        if self.total_docs > 0:
            self.avg_doc_length = stats.get('average_words_per_record', 0)

    def _tokenize(self, text: str) -> List[str]:
        """
        分词（支持中文）

        Args:
            text: 文本

        Returns:
            词列表
        """
        # 转换为小写
        text = text.lower()
        # 移除标点符号
        text = re.sub(r'[^\w\s]', ' ', text)

        # 尝试使用 jieba 分词（对中文效果更好）
        try:
            import jieba
            tokens = list(jieba.cut(text))
        except ImportError:
            # jieba 不可用时，使用字符级 bigram 作为中文分词的替代
            tokens = text.split()
            # 对中文字符做 bigram 补充
            chinese_chars = re.findall(r'[一-鿿]+', text)
            for segment in chinese_chars:
                # 添加单字
                for ch in segment:
                    if ch.strip():
                        tokens.append(ch)
                # 添加 bigram
                for j in range(len(segment) - 1):
                    bigram = segment[j:j+2]
                    if bigram.strip():
                        tokens.append(bigram)
                # 添加 trigram
                for j in range(len(segment) - 2):
                    trigram = segment[j:j+3]
                    if trigram.strip():
                        tokens.append(trigram)

        # 移除停用词
        stop_words = {
            # 英文停用词
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
            # 中文停用词
            '的', '了', '是', '在', '和', '与', '也', '都', '就', '而', '及', '其', '或',
            '这', '那', '有', '被', '从', '把', '让', '向', '于', '上', '下', '中',
        }
        tokens = [token for token in tokens if token not in stop_words and len(token.strip()) > 0]
        return tokens

    def _get_doc_length(self, content_id: str) -> int:
        """
        获取文档长度

        Args:
            content_id: 内容ID

        Returns:
            文档长度
        """
        if content_id in self.doc_lengths:
            return self.doc_lengths[content_id]

        # 从元数据获取
        metadata = self.metadata_store.get(content_id)
        if metadata and metadata.word_count:
            length = metadata.word_count
        else:
            # 默认为平均长度
            length = int(self.avg_doc_length)

        self.doc_lengths[content_id] = length
        return length

    def _calculate_doc_freq(self, tokens: List[str]) -> Dict[str, int]:
        """
        计算查询词的文档频率

        Args:
            tokens: 查询词列表

        Returns:
            词到文档频率的映射
        """
        doc_freq = {}

        # 从元数据获取包含这些词的文档
        for token in set(tokens):
            # 简单实现：使用 LIKE 查询
            results = self.metadata_store.fulltext_search(token, limit=1000)
            doc_freq[token] = len(results)

        return doc_freq

    def _calculate_bm25_score(self,
                             query_tokens: List[str],
                             doc_tokens: List[str],
                             doc_id: str,
                             doc_freq: Dict[str, int]) -> float:
        """
        计算 BM25 分数

        Args:
            query_tokens: 查询词列表
            doc_tokens: 文档词列表
            doc_id: 文档ID
            doc_freq: 文档频率

        Returns:
            BM25 分数
        """
        if self.total_docs == 0 or self.avg_doc_length == 0:
            return 0.0

        # 计算词频
        doc_counter = Counter(doc_tokens)
        doc_length = self._get_doc_length(doc_id)

        # BM25 参数
        k1 = 1.5
        b = 0.75

        score = 0.0

        for token in query_tokens:
            # 计算 IDF
            df = doc_freq.get(token, 0)
            if df == 0:
                continue

            idf = math.log((self.total_docs - df + 0.5) / (df + 0.5) + 1.0)

            # 计算 TF
            tf = doc_counter.get(token, 0)

            # 计算 BM25 分数
            tf_component = tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_length / self.avg_doc_length))
            score += idf * tf_component

        return score

    def search(self, query: BM25Query) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        执行 BM25 搜索

        Args:
            query: BM25 查询

        Returns:
            (content_id, 分数, 元数据) 列表
        """
        # 分词
        query_tokens = self._tokenize(query.query_text)

        if not query_tokens:
            return []

        # 计算文档频率
        doc_freq = self._calculate_doc_freq(query_tokens)

        # 获取候选文档
        candidate_docs = set()

        # 使用全文搜索获取候选文档
        for token in query_tokens:
            results = self.metadata_store.fulltext_search(token, limit=100)
            for result in results:
                candidate_docs.add(result.content_id)

        # 计算每个文档的 BM25 分数
        scored_docs = []

        for content_id in candidate_docs:
            # 获取文档内容
            metadata = self.metadata_store.get(content_id)
            if not metadata:
                continue

            # 构建文档文本
            doc_text = f"{metadata.title} {metadata.custom_metadata.get('fulltext_content', '') if metadata.custom_metadata else ''}"
            doc_tokens = self._tokenize(doc_text)

            # 计算分数
            score = self._calculate_bm25_score(
                query_tokens, doc_tokens, content_id, doc_freq
            )

            if score > 0:
                scored_docs.append((content_id, score, {
                    'title': metadata.title,
                    'content_type': metadata.content_type,
                    'created_at': metadata.created_at,
                    'source': metadata.source,
                    'tags': metadata.tags
                }))

        # 按分数排序
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        return scored_docs[:query.top_k]


class HybridSearcher:
    """混合检索器"""

    def __init__(self,
                 semantic_searcher: SemanticSearcher,
                 bm25_searcher: BM25Searcher):
        """
        初始化混合检索器

        Args:
            semantic_searcher: 语义检索器
            bm25_searcher: BM25 检索器
        """
        self.semantic_searcher = semantic_searcher
        self.bm25_searcher = bm25_searcher

    def search(self, query: HybridSearchQuery) -> List[SearchResult]:
        """
        执行混合搜索

        Args:
            query: 混合搜索查询

        Returns:
            搜索结果列表
        """
        # 1. 执行语义搜索
        semantic_results = self._execute_semantic_search(query)

        # 2. 执行关键词搜索
        keyword_results = self._execute_keyword_search(query)

        # 3. 融合结果
        fused_results = self._fuse_results(
            semantic_results,
            keyword_results,
            query.semantic_weight,
            query.keyword_weight
        )

        # 4. 过滤低分结果
        filtered_results = [
            result for result in fused_results
            if result.similarity >= query.min_score
        ]

        # 5. 重排序（如果需要）
        if query.rerank:
            final_results = self._rerank_results(filtered_results, query.query_text)
        else:
            final_results = filtered_results

        return final_results[:query.top_k]

    def search_simple(self,
                     text: str,
                     top_k: int = 10,
                     semantic_weight: float = 0.7,
                     keyword_weight: float = 0.3,
                     min_score: float = 0.0) -> List[SearchResult]:
        """
        简单混合搜索

        Args:
            text: 搜索文本
            top_k: 返回结果数量
            semantic_weight: 语义权重
            keyword_weight: 关键词权重
            min_score: 最低分数

        Returns:
            搜索结果列表
        """
        query = HybridSearchQuery(
            query_text=text,
            top_k=top_k,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
            min_score=min_score,
            include_content=True,
            rerank=True
        )
        return self.search(query)

    def search_with_filters(self,
                           text: str,
                           filters: Dict[str, Any],
                           top_k: int = 10,
                           semantic_weight: float = 0.7,
                           keyword_weight: float = 0.3) -> List[SearchResult]:
        """
        带过滤条件的混合搜索

        Args:
            text: 搜索文本
            filters: 过滤条件
            top_k: 返回结果数量
            semantic_weight: 语义权重
            keyword_weight: 关键词权重

        Returns:
            搜索结果列表
        """
        query = HybridSearchQuery(
            query_text=text,
            top_k=top_k,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
            filter_metadata=filters,
            include_content=True,
            rerank=True
        )
        return self.search(query)

    def _execute_semantic_search(self, query: HybridSearchQuery) -> List[SearchResult]:
        """
        执行语义搜索

        Args:
            query: 混合搜索查询

        Returns:
            语义搜索结果
        """
        semantic_query = SearchQuery(
            query_text=query.query_text,
            top_k=query.top_k * 2,  # 获取更多结果用于融合
            filter_metadata=query.filter_metadata,
            min_similarity=0.0,
            include_content=query.include_content
        )
        return self.semantic_searcher.search(semantic_query)

    def _execute_keyword_search(self, query: HybridSearchQuery) -> List[SearchResult]:
        """
        执行关键词搜索

        Args:
            query: 混合搜索查询

        Returns:
            关键词搜索结果
        """
        from .semantic_search import SearchResult

        # 执行 BM25 搜索
        bm25_query = BM25Query(
            query_text=query.query_text,
            top_k=query.top_k * 2,  # 获取更多结果用于融合
            filter_metadata=query.filter_metadata
        )

        bm25_results = self.bm25_searcher.search(bm25_query)

        # 转换为 SearchResult 格式
        keyword_results = []
        for content_id, score, metadata in bm25_results:
            # 获取完整内容
            full_metadata = self.semantic_searcher.metadata_store.get(content_id)
            content = None
            if full_metadata and full_metadata.custom_metadata:
                content = full_metadata.custom_metadata.get('fulltext_content')

            # 标准化分数到 [0, 1] 范围（使用 min-max 归一化）
            # 收集所有分数后统一归一化
            normalized_score = score  # 先保留原始分数，后面统一归一化

            # 确保 metadata 中包含 original_id（BM25 的 content_id 就是文档ID）
            kw_metadata = dict(metadata)
            kw_metadata['original_id'] = content_id

            keyword_result = SearchResult(
                id=content_id,
                content_id=content_id,
                title=metadata.get('title', ''),
                similarity=normalized_score,
                metadata=kw_metadata,
                content=content,
                source=metadata.get('source'),
                created_at=metadata.get('created_at'),
                tags=metadata.get('tags')
            )
            keyword_results.append(keyword_result)

        # 对 BM25 分数做 min-max 归一化到 [0, 1]
        if keyword_results:
            scores = [r.similarity for r in keyword_results]
            min_score = min(scores)
            max_score = max(scores)
            score_range = max_score - min_score
            if score_range > 0:
                for r in keyword_results:
                    r.similarity = (r.similarity - min_score) / score_range
            else:
                # 所有分数相同，统一设为 0.5
                for r in keyword_results:
                    r.similarity = 0.5

        return keyword_results

    def _fuse_results(self,
                     semantic_results: List[SearchResult],
                     keyword_results: List[SearchResult],
                     semantic_weight: float,
                     keyword_weight: float) -> List[SearchResult]:
        """
        融合语义和关键词搜索结果（使用 RRF + 加权混合策略）

        Args:
            semantic_results: 语义搜索结果
            keyword_results: 关键词搜索结果
            semantic_weight: 语义权重
            keyword_weight: 关键词权重

        Returns:
            融合后的结果
        """
        # 创建内容ID到结果的映射
        semantic_map = {result.content_id: result for result in semantic_results}
        keyword_map = {result.content_id: result for result in keyword_results}

        # 获取所有唯一的内容ID
        all_content_ids = set(semantic_map.keys()) | set(keyword_map.keys())

        # RRF (Reciprocal Rank Fusion) 参数
        rrf_k = 60

        # 计算每个结果的 RRF 分数
        rrf_scores = {}
        for rank, result in enumerate(semantic_results):
            cid = result.content_id
            rrf_scores[cid] = rrf_scores.get(cid, 0) + semantic_weight / (rrf_k + rank + 1)

        for rank, result in enumerate(keyword_results):
            cid = result.content_id
            rrf_scores[cid] = rrf_scores.get(cid, 0) + keyword_weight / (rrf_k + rank + 1)

        # 同时计算加权分数作为补充
        fused_results = []

        for content_id in all_content_ids:
            semantic_result = semantic_map.get(content_id)
            keyword_result = keyword_map.get(content_id)

            # 使用 RRF 分数作为主要分数
            rrf_score = rrf_scores.get(content_id, 0)

            # 计算加权分数作为辅助
            if semantic_result and keyword_result:
                weighted_score = (
                    semantic_weight * semantic_result.similarity +
                    keyword_weight * keyword_result.similarity
                )
                fused_result = self._merge_results(semantic_result, keyword_result, weighted_score)
            elif semantic_result:
                weighted_score = semantic_weight * semantic_result.similarity
                fused_result = self._update_result_score(semantic_result, weighted_score)
            else:
                weighted_score = keyword_weight * keyword_result.similarity
                fused_result = self._update_result_score(keyword_result, weighted_score)

            # 综合分数：RRF 分数 + 加权分数的加权和
            # RRF 分数归一化到 [0, 1] 范围
            max_rrf = max(rrf_scores.values()) if rrf_scores else 1.0
            normalized_rrf = rrf_score / max_rrf if max_rrf > 0 else 0.0

            # 综合分数：70% RRF + 30% 加权分数
            fused_result.similarity = 0.7 * normalized_rrf + 0.3 * fused_result.similarity

            fused_results.append(fused_result)

        # 按融合分数排序
        fused_results.sort(key=lambda x: x.similarity, reverse=True)

        return fused_results

    def _merge_results(self,
                      semantic_result: SearchResult,
                      keyword_result: SearchResult,
                      fused_score: float) -> SearchResult:
        """
        合并两个结果

        Args:
            semantic_result: 语义搜索结果
            keyword_result: 关键词搜索结果
            fused_score: 融合分数

        Returns:
            合并后的结果
        """
        # 优先使用语义结果的字段，但合并内容
        merged_content = semantic_result.content or keyword_result.content

        return SearchResult(
            id=semantic_result.id,
            content_id=semantic_result.content_id,
            title=semantic_result.title,
            similarity=fused_score,
            distance=semantic_result.distance,
            metadata={**semantic_result.metadata, **keyword_result.metadata},
            content=merged_content,
            chunk_info=semantic_result.chunk_info or keyword_result.chunk_info,
            source=semantic_result.source or keyword_result.source,
            created_at=semantic_result.created_at or keyword_result.created_at,
            tags=semantic_result.tags or keyword_result.tags
        )

    def _update_result_score(self,
                           result: SearchResult,
                           new_score: float) -> SearchResult:
        """
        更新结果分数

        Args:
            result: 搜索结果
            new_score: 新分数

        Returns:
            更新后的结果
        """
        return SearchResult(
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

    def _rerank_results(self,
                       results: List[SearchResult],
                       query_text: str) -> List[SearchResult]:
        """
        重排序结果（简单实现，可以使用更复杂的算法）

        Args:
            results: 搜索结果
            query_text: 查询文本

        Returns:
            重排序后的结果
        """
        # 简单重排序：考虑标题匹配度
        query_words = set(query_text.lower().split())

        def calculate_title_bonus(result: SearchResult) -> float:
            """计算标题匹配加分"""
            if not result.title:
                return 0.0

            title_words = set(result.title.lower().split())
            common_words = query_words & title_words

            # 标题匹配度
            title_match_ratio = len(common_words) / len(query_words) if query_words else 0

            # 完全匹配额外加分
            if query_text.lower() in result.title.lower():
                title_match_ratio += 0.3

            return title_match_ratio * 0.2  # 标题匹配占20%的权重

        # 计算每个结果的加分
        for result in results:
            title_bonus = calculate_title_bonus(result)
            # 更新分数
            result.similarity += title_bonus
            # 确保分数在合理范围内
            result.similarity = min(result.similarity, 1.0)

        # 重新排序
        results.sort(key=lambda x: x.similarity, reverse=True)

        return results


class HybridSearchFactory:
    """混合搜索工厂"""

    @staticmethod
    def create_hybrid_searcher(
        semantic_searcher: Optional[SemanticSearcher] = None,
        bm25_searcher: Optional[BM25Searcher] = None,
        vector_store_config: Optional[Dict[str, Any]] = None,
        metadata_store_config: Optional[Dict[str, Any]] = None,
        embedder_config: Optional[Dict[str, Any]] = None
    ) -> HybridSearcher:
        """
        创建混合检索器

        Args:
            semantic_searcher: 语义检索器（如果提供，则不使用config）
            bm25_searcher: BM25 检索器（如果提供，则不使用config）
            vector_store_config: 向量存储配置
            metadata_store_config: 元数据存储配置
            embedder_config: 嵌入器配置

        Returns:
            混合检索器实例
        """
        from ..retrieval.semantic_search import SemanticSearchFactory

        # 创建或获取语义检索器
        if semantic_searcher is None:
            semantic_searcher = SemanticSearchFactory.create_semantic_searcher(
                vector_store_config=vector_store_config,
                metadata_store_config=metadata_store_config,
                embedder_config=embedder_config
            )

        # 创建或获取 BM25 检索器
        if bm25_searcher is None:
            from ..storage.metadata_store import MetadataStoreFactory

            ms_config = metadata_store_config or {
                "store_type": "sqlite",
                "db_path": "./data/metadata.db"
            }
            metadata_store = MetadataStoreFactory.create_metadata_store(**ms_config)
            bm25_searcher = BM25Searcher(metadata_store=metadata_store)

        return HybridSearcher(
            semantic_searcher=semantic_searcher,
            bm25_searcher=bm25_searcher
        )