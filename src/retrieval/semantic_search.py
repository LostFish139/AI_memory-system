# 语义检索模块
"""
基于向量相似度的语义检索实现
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from dataclasses import dataclass
from datetime import datetime

from ..storage.vector_store import VectorStore, QueryResult
from ..storage.metadata_store import MetadataStore, MetadataRecord
from ..ingestion.embedder import BaseEmbedder as Embedder

@dataclass
class SearchQuery:
    """搜索查询数据类"""
    query_text: str
    query_vector: Optional[List[float]] = None
    top_k: int = 10
    filter_metadata: Optional[Dict[str, Any]] = None
    min_similarity: float = 0.0
    include_content: bool = True

@dataclass
class SearchResult:
    """搜索结果数据类"""
    id: str
    content_id: str
    title: str
    similarity: float
    distance: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None
    content: Optional[str] = None
    chunk_info: Optional[Dict[str, Any]] = None
    source: Optional[str] = None
    created_at: Optional[datetime] = None
    tags: Optional[List[str]] = None

class SemanticSearcher:
    """语义检索器"""

    def __init__(self,
                 vector_store: VectorStore,
                 metadata_store: MetadataStore,
                 embedder: Embedder):
        """
        初始化语义检索器

        Args:
            vector_store: 向量存储
            metadata_store: 元数据存储
            embedder: 嵌入器
        """
        self.vector_store = vector_store
        self.metadata_store = metadata_store
        self.embedder = embedder

    def search(self, query: SearchQuery) -> List[SearchResult]:
        """
        执行语义搜索

        Args:
            query: 搜索查询

        Returns:
            搜索结果列表
        """
        # 1. 获取查询向量
        query_vector = query.query_vector
        if query_vector is None:
            query_vector = self.embedder.encode(query.query_text)
            # encode() 返回 (1, dim) 或 (n, dim) 的数组，取第一个
            if hasattr(query_vector, "shape") and len(query_vector.shape) == 2:
                query_vector = query_vector[0]
            if hasattr(query_vector, "tolist"):
                query_vector = query_vector.tolist()

        # 2. 向量相似度搜索
        vector_results = self.vector_store.query(
            query_vector=query_vector,
            top_k=query.top_k * 2,  # 获取更多结果用于过滤和重排序
            filter_metadata=query.filter_metadata,
            include_distances=True,
            include_documents=query.include_content
        )

        # 3. 过滤低相似度结果
        filtered_results = [
            result for result in vector_results
            if result.similarity >= query.min_similarity
        ]

        # 4. 获取元数据
        enriched_results = self._enrich_results(filtered_results)

        # 5. 按相似度排序并限制数量
        sorted_results = sorted(
            enriched_results,
            key=lambda x: x.similarity,
            reverse=True
        )[:query.top_k]

        return sorted_results

    def search_by_text(self,
                      text: str,
                      top_k: int = 10,
                      filter_metadata: Optional[Dict[str, Any]] = None,
                      min_similarity: float = 0.0,
                      include_content: bool = True) -> List[SearchResult]:
        """
        根据文本搜索

        Args:
            text: 搜索文本
            top_k: 返回结果数量
            filter_metadata: 元数据过滤条件
            min_similarity: 最小相似度
            include_content: 是否包含内容

        Returns:
            搜索结果列表
        """
        query = SearchQuery(
            query_text=text,
            top_k=top_k,
            filter_metadata=filter_metadata,
            min_similarity=min_similarity,
            include_content=include_content
        )
        return self.search(query)

    def search_by_vector(self,
                        vector: List[float],
                        top_k: int = 10,
                        filter_metadata: Optional[Dict[str, Any]] = None,
                        min_similarity: float = 0.0,
                        include_content: bool = True) -> List[SearchResult]:
        """
        根据向量搜索

        Args:
            vector: 查询向量
            top_k: 返回结果数量
            filter_metadata: 元数据过滤条件
            min_similarity: 最小相似度
            include_content: 是否包含内容

        Returns:
            搜索结果列表
        """
        query = SearchQuery(
            query_text="",
            query_vector=vector,
            top_k=top_k,
            filter_metadata=filter_metadata,
            min_similarity=min_similarity,
            include_content=include_content
        )
        return self.search(query)

    def search_by_time_range(self,
                           text: str,
                           start_date: datetime,
                           end_date: datetime,
                           top_k: int = 10,
                           min_similarity: float = 0.0) -> List[SearchResult]:
        """
        在时间范围内搜索

        Args:
            text: 搜索文本
            start_date: 开始日期
            end_date: 结束日期
            top_k: 返回结果数量
            min_similarity: 最小相似度

        Returns:
            搜索结果列表
        """
        # 构建时间过滤条件
        filter_metadata = {
            "created_at": {
                "$gte": start_date.isoformat(),
                "$lte": end_date.isoformat()
            }
        }

        return self.search_by_text(
            text=text,
            top_k=top_k,
            filter_metadata=filter_metadata,
            min_similarity=min_similarity
        )

    def search_by_tags(self,
                      text: str,
                      tags: List[str],
                      top_k: int = 10,
                      min_similarity: float = 0.0,
                      tag_operator: str = "AND") -> List[SearchResult]:
        """
        根据标签搜索

        Args:
            text: 搜索文本
            tags: 标签列表
            top_k: 返回结果数量
            min_similarity: 最小相似度
            tag_operator: 标签操作符 (AND, OR)

        Returns:
            搜索结果列表
        """
        # 获取标签匹配的元数据记录
        if tag_operator.upper() == "AND":
            tag_records = self.metadata_store.search_by_tags(tags, operator="AND")
        else:
            tag_records = self.metadata_store.search_by_tags(tags, operator="OR")

        if not tag_records:
            return []

        # 提取content_id用于向量搜索过滤
        content_ids = [record.content_id for record in tag_records]

        # 执行向量搜索，限制结果为指定content_id
        results = self.search_by_text(
            text=text,
            top_k=top_k * len(content_ids),  # 扩大搜索范围
            min_similarity=min_similarity,
            include_content=True
        )

        # 过滤结果，只保留匹配标签的content_id
        filtered_results = [
            result for result in results
            if result.content_id in content_ids
        ]

        return filtered_results[:top_k]

    def search_by_content_type(self,
                             text: str,
                             content_type: str,
                             top_k: int = 10,
                             min_similarity: float = 0.0) -> List[SearchResult]:
        """
        根据内容类型搜索

        Args:
            text: 搜索文本
            content_type: 内容类型
            top_k: 返回结果数量
            min_similarity: 最小相似度

        Returns:
            搜索结果列表
        """
        # 构建内容类型过滤条件
        filter_metadata = {"content_type": content_type}

        return self.search_by_text(
            text=text,
            top_k=top_k,
            filter_metadata=filter_metadata,
            min_similarity=min_similarity
        )

    def find_related(self,
                    content_id: str,
                    top_k: int = 10,
                    min_similarity: float = 0.7) -> List[SearchResult]:
        """
        查找相关内容

        Args:
            content_id: 内容ID
            top_k: 返回结果数量
            min_similarity: 最小相似度

        Returns:
            相关结果列表
        """
        # 获取目标内容的向量
        records = self.vector_store.get(ids=[content_id])

        if not records:
            return []

        # 使用目标向量搜索相似内容
        target_vector = records[0].vector

        query = SearchQuery(
            query_text="",
            query_vector=target_vector,
            top_k=top_k + 1,  # +1 包含自身
            min_similarity=min_similarity,
            include_content=True
        )

        results = self.search(query)

        # 过滤掉自身
        filtered_results = [
            result for result in results
            if result.content_id != content_id
        ]

        return filtered_results[:top_k]

    def search_with_highlights(self,
                             text: str,
                             top_k: int = 10,
                             highlight_window: int = 200) -> List[SearchResult]:
        """
        搜索并高亮关键词

        Args:
            text: 搜索文本
            top_k: 返回结果数量
            highlight_window: 高亮窗口大小

        Returns:
            搜索结果列表（包含高亮）
        """
        results = self.search_by_text(
            text=text,
            top_k=top_k,
            include_content=True
        )

        # 为每个结果添加高亮
        for result in results:
            if result.content and text:
                result.chunk_info = self._create_highlight(
                    content=result.content,
                    query=text,
                    window_size=highlight_window
                )

        return results

    def _enrich_results(self, vector_results: List[QueryResult]) -> List[SearchResult]:
        """
        丰富结果，添加元数据

        Args:
            vector_results: 向量搜索结果

        Returns:
            丰富的搜索结果
        """
        if not vector_results:
            return []

        # 获取content_id列表
        content_ids = [result.id for result in vector_results]

        # 批量获取元数据
        metadata_records = self.metadata_store.get_by_ids(
            [result.metadata.get('content_id', result.id) for result in vector_results]
        )

        # 构建content_id到元数据的映射
        metadata_map = {
            record.content_id: record
            for record in metadata_records
        }

        # 丰富结果
        enriched_results = []
        for vector_result in vector_results:
            content_id = vector_result.metadata.get('content_id', vector_result.id)
            original_id = vector_result.metadata.get('original_id', content_id)
            metadata = metadata_map.get(content_id) or metadata_map.get(original_id)

            # 保留向量存储中的所有原始元数据，避免丢失 original_id 等关键字段
            merged_metadata = dict(vector_result.metadata or {})

            if metadata:
                content_id = original_id  # 使用 original_id 作为 content_id
                merged_metadata.update({
                    'content_type': metadata.content_type,
                    'source': metadata.source,
                    'author': metadata.author,
                    'word_count': metadata.word_count,
                    'chunk_count': metadata.chunk_count,
                    'version': metadata.version,
                })
                title = metadata.title
                source = metadata.source
                created_at = metadata.created_at
                tags = metadata.tags
            else:
                title = vector_result.metadata.get('title', '')
                source = vector_result.metadata.get('source')
                created_at = None
                tags = None

            search_result = SearchResult(
                id=vector_result.id,
                content_id=content_id,
                title=title,
                similarity=vector_result.similarity,
                distance=vector_result.distance,
                metadata=merged_metadata,
                content=vector_result.content,
                source=source,
                created_at=created_at,
                tags=tags
            )
            enriched_results.append(search_result)

        return enriched_results

    def _create_highlight(self,
                         content: str,
                         query: str,
                         window_size: int = 200) -> Dict[str, Any]:
        """
        创建高亮信息

        Args:
            content: 内容文本
            query: 查询文本
            window_size: 窗口大小

        Returns:
            高亮信息字典
        """
        # 简单的关键词匹配高亮
        import re

        # 转义查询文本中的特殊字符
        escaped_query = re.escape(query.lower())

        # 查找匹配位置
        content_lower = content.lower()
        matches = list(re.finditer(escaped_query, content_lower))

        if not matches:
            return {'highlighted_text': content[:window_size] + '...' if len(content) > window_size else content}

        # 获取第一个匹配的上下文
        first_match = matches[0]
        start_pos = first_match.start()
        end_pos = first_match.end()

        # 计算上下文窗口
        context_start = max(0, start_pos - window_size // 2)
        context_end = min(len(content), end_pos + window_size // 2)

        # 提取上下文
        before_text = content[context_start:start_pos]
        match_text = content[start_pos:end_pos]
        after_text = content[end_pos:context_end]

        # 构建高亮文本
        highlighted_text = f"{before_text}[{match_text}]{after_text}"
        if context_start > 0:
            highlighted_text = "..." + highlighted_text
        if context_end < len(content):
            highlighted_text = highlighted_text + "..."

        return {
            'highlighted_text': highlighted_text,
            'match_positions': [(m.start(), m.end()) for m in matches],
            'total_matches': len(matches)
        }

    def get_search_stats(self) -> Dict[str, Any]:
        """
        获取搜索统计信息

        Returns:
            统计信息字典
        """
        vector_stats = self.vector_store.get_collection_stats()
        metadata_stats = self.metadata_store.get_stats()

        return {
            'vector_store': vector_stats,
            'metadata_store': metadata_stats,
            'total_indexed_items': vector_stats.get('count', 0)
        }


class SemanticSearchFactory:
    """语义搜索工厂"""

    @staticmethod
    def create_semantic_searcher(
        vector_store: Optional[VectorStore] = None,
        metadata_store: Optional[MetadataStore] = None,
        embedder: Optional[Embedder] = None,
        vector_store_config: Optional[Dict[str, Any]] = None,
        metadata_store_config: Optional[Dict[str, Any]] = None,
        embedder_config: Optional[Dict[str, Any]] = None
    ) -> SemanticSearcher:
        """
        创建语义检索器

        Args:
            vector_store: 向量存储（如果提供，则不使用config）
            metadata_store: 元数据存储（如果提供，则不使用config）
            embedder: 嵌入器（如果提供，则不使用config）
            vector_store_config: 向量存储配置
            metadata_store_config: 元数据存储配置
            embedder_config: 嵌入器配置

        Returns:
            语义检索器实例
        """
        from ..storage.vector_store import VectorStoreFactory
        from ..storage.metadata_store import MetadataStoreFactory

        # 创建或获取向量存储
        if vector_store is None:
            vs_config = vector_store_config or {
                "store_type": "chroma",
                "persist_directory": "./data/vector_db",
                "collection_name": "memory_collection"
            }
            vector_store = VectorStoreFactory.create_vector_store(**vs_config)

        # 创建或获取元数据存储
        if metadata_store is None:
            ms_config = metadata_store_config or {
                "store_type": "sqlite",
                "db_path": "./data/metadata.db"
            }
            metadata_store = MetadataStoreFactory.create_metadata_store(**ms_config)

        # 创建或获取嵌入器
        if embedder is None:
            from ..ingestion.embedder import BaseEmbedder as EmbedderFactory
            embedder_config = embedder_config or {
                "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                "device": "cpu"
            }
            embedder = EmbedderFactory.create_embedder(**embedder_config)

        return SemanticSearcher(
            vector_store=vector_store,
            metadata_store=metadata_store,
            embedder=embedder
        )