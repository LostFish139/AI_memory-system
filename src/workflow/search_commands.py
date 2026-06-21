# 搜索命令处理器模块
"""
处理搜索系统中的内容的命令
"""

import argparse
import sys
from typing import Dict, Any, List, Optional
from datetime import datetime

from ..retrieval.semantic_search import SemanticSearchFactory
from ..retrieval.hybrid_search import HybridSearchFactory
from ..retrieval.reranker import RerankerFactory

from ..storage.vector_store import VectorStoreFactory
from ..storage.metadata_store import MetadataStoreFactory


class SearchCommandProcessor:
    """搜索命令处理器"""

    def __init__(self):
        """初始化搜索命令处理器"""
        pass

    def process(self, args: argparse.Namespace) -> int:
        """
        处理搜索命令

        Args:
            args: 命令行参数

        Returns:
            退出码（0表示成功）
        """
        try:
            # 1. 准备搜索
            query_text = args.query
            max_results = args.max_results

            # 2. 创建搜索器
            if args.semantic:
                searcher = self._create_semantic_searcher(args)
            elif args.keyword:
                searcher = self._create_keyword_searcher(args)
            else:  # hybrid (default)
                searcher = self._create_hybrid_searcher(args)

            if not searcher:
                print("错误: 创建搜索器失败", file=sys.stderr)
                return 1

            # 3. 构建过滤条件
            filters = self._build_filters(args)

            # 4. 执行搜索
            search_results = searcher.search_simple(
                text=query_text,
                top_k=max_results,
                **filters
            )

            # 5. 应用重排序
            if args.rerank:
                reranker = self._create_reranker(args)
                if reranker:
                    from ..evaluation.metrics import RerankQuery
                    rerank_query = RerankQuery(
                        query_text=query_text,
                        results=search_results,
                        top_k=max_results
                    )
                    search_results = reranker.rerank(rerank_query)

            # 6. 输出结果
            self._output_results(args, search_results, query_text)

            return 0

        except Exception as e:
            print(f"搜索错误: {e}", file=sys.stderr)
            if args.verbose:
                import traceback
                traceback.print_exc(file=sys.stderr)
            return 1

    def _create_semantic_searcher(self, args: argparse.Namespace):
        """创建语义检索器"""
        try:
            data_dir = getattr(args, 'data_dir', './data')
            persist_directory = f"{data_dir}/vector_db"
            db_path = f"{data_dir}/metadata.db"

            return SemanticSearchFactory.create_semantic_searcher(
                vector_store_config={
                    "store_type": "chroma",
                    "persist_directory": persist_directory,
                    "collection_name": "memory_collection"
                },
                metadata_store_config={
                    "store_type": "sqlite",
                    "db_path": db_path
                },
                embedder_config={
                    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                    "device": "cpu"
                }
            )
        except Exception as e:
            print(f"创建语义检索器错误: {e}", file=sys.stderr)
            return None

    def _create_keyword_searcher(self, args: argparse.Namespace):
        """创建关键词检索器"""
        # 这里我们使用混合检索器来获取BM25结果
        try:
            from ..retrieval.hybrid_search import BM25Searcher
            from ..storage.metadata_store import MetadataStoreFactory

            data_dir = getattr(args, 'data_dir', './data')
            db_path = f"{data_dir}/metadata.db"

            metadata_store = MetadataStoreFactory.create_metadata_store(
                store_type="sqlite",
                db_path=db_path
            )

            return BM25Searcher(metadata_store=metadata_store)
        except Exception as e:
            print(f"创建关键词检索器错误: {e}", file=sys.stderr)
            return None

    def _create_hybrid_searcher(self, args: argparse.Namespace):
        """创建混合检索器"""
        try:
            data_dir = getattr(args, 'data_dir', './data')
            persist_directory = f"{data_dir}/vector_db"
            db_path = f"{data_dir}/metadata.db"

            return HybridSearchFactory.create_hybrid_searcher(
                vector_store_config={
                    "store_type": "chroma",
                    "persist_directory": persist_directory,
                    "collection_name": "memory_collection"
                },
                metadata_store_config={
                    "store_type": "sqlite",
                    "db_path": db_path
                },
                embedder_config={
                    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                    "device": "cpu"
                }
            )
        except Exception as e:
            print(f"创建混合检索器错误: {e}", file=sys.stderr)
            return None

    def _build_filters(self, args: argparse.Namespace) -> Dict[str, Any]:
        """
        构建过滤条件

        Args:
            args: 命令行参数

        Returns:
            过滤条件字典
        """
        filters = {}

        # 内容类型过滤
        if hasattr(args, 'type') and args.type:
            filters['content_type'] = args.type

        # 标签过滤
        if hasattr(args, 'tag') and args.tag:
            filters['tags'] = args.tag

        # 时间范围过滤（简化处理）
        if hasattr(args, 'time_range') and args.time_range:
            # 假设时间范围格式为 "start_date,end_date"（ISO格式）
            try:
                start_str, end_str = args.time_range.split(',')
                start_date = datetime.fromisoformat(start_str)
                end_date = datetime.fromisoformat(end_str)
                filters['start_date'] = start_date
                filters['end_date'] = end_date
            except:
                print(f"警告: 时间范围格式错误，忽略时间过滤", file=sys.stderr)

        # 语义权重和关键词权重（仅用于混合搜索）
        if hasattr(args, 'semantic_weight') and hasattr(args, 'keyword_weight'):
            filters['semantic_weight'] = args.semantic_weight
            filters['keyword_weight'] = args.keyword_weight

        return filters

    def _create_reranker(self, args: argparse.Namespace):
        """创建重排序器"""
        try:
            method = args.rerank_method
            return RerankerFactory.create_reranker(method=method)
        except Exception as e:
            print(f"创建重排序器错误: {e}", file=sys.stderr)
            return None

    def _output_results(self,
                       args: argparse.Namespace,
                       search_results: List,
                       query_text: str):
        """
        输出搜索结果

        Args:
            args: 命令行参数
            search_results: 搜索结果
            query_text: 查询文本
        """
        if not search_results:
            print(f"没有找到与 '{query_text}' 相关的结果")
            return

        print(f"找到 {len(search_results)} 个结果 (查询: '{query_text}'):")
        print("=" * 80)

        for i, result in enumerate(search_results, 1):
            print(f"\n{i}. {result.title}")
            print(f"   相似度: {result.similarity:.4f}")
            if result.source:
                print(f"   来源: {result.source}")
            if result.created_at:
                print(f"   创建时间: {result.created_at}")
            if result.tags:
                print(f"   标签: {', '.join(result.tags)}")
            if result.content:
                # 显示摘要（前200个字符）
                summary = result.content[:200]
                if len(result.content) > 200:
                    summary += "..."
                print(f"   内容: {summary}")
            if result.chunk_info:
                highlighted = result.chunk_info.get('highlighted_text', '')
                if highlighted:
                    print(f"   高亮: {highlighted}")

        print("\n" + "=" * 80)
        print(f"显示前 {len(search_results)} 个结果 (共 {len(search_results)} 个)")