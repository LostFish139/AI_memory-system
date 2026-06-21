# 摄取命令处理器模块
"""
处理内容摄取到系统的命令
"""

import argparse
import sys
from typing import Dict, Any, List, Optional
from datetime import datetime

from ..ingestion.parsers import ParserFactory
from ..ingestion.chunker import ChunkerFactory
from ..ingestion.embedder import EmbedderFactory

from ..storage.vector_store import VectorStoreFactory
from ..storage.metadata_store import MetadataStoreFactory

from ..storage.metadata_store import MetadataRecord


class IngestionCommandProcessor:
    """摄取命令处理器"""

    def __init__(self):
        """初始化摄取命令处理器"""
        self.parser_factory = ParserFactory()
        self.chunker_factory = ChunkerFactory()
        self.embedder_factory = EmbedderFactory()

    def process(self, args: argparse.Namespace) -> int:
        """
        处理摄取命令

        Args:
            args: 命令行参数

        Returns:
            退出码（0表示成功）
        """
        try:
            # 1. 获取内容
            content = self._get_content(args)
            if not content:
                print("错误: 没有提供内容", file=sys.stderr)
                return 1

            # 2. 获取内容类型
            content_type = self._detect_content_type(args, content)

            # 3. 解析内容
            parsed_content = self._parse_content(content, content_type, args)

            if not parsed_content:
                print("错误: 内容解析失败", file=sys.stderr)
                return 1

            # 4. 分块内容
            chunks = self._chunk_content(parsed_content, args)

            # 5. 生成向量嵌入
            embeddings = self._generate_embeddings(chunks)

            # 6. 存储到向量数据库
            vector_store = self._get_vector_store(args)
            vector_records = self._create_vector_records(chunks, embeddings)
            vector_store.add(vector_records)

            # 7. 存储元数据
            metadata_store = self._get_metadata_store(args)
            metadata_records = self._create_metadata_records(parsed_content, chunks, args)
            metadata_store.batch_add(metadata_records)

            # 8. 输出结果
            self._output_results(args, parsed_content, chunks, embeddings)

            print(f"成功摄取 {len(chunks)} 个分块")
            return 0

        except Exception as e:
            print(f"摄取错误: {e}", file=sys.stderr)
            if args.verbose:
                import traceback
                traceback.print_exc(file=sys.stderr)
            return 1

    def _get_content(self, args: argparse.Namespace) -> Optional[str]:
        """
        获取内容

        Args:
            args: 命令行参数

        Returns:
            内容字符串
        """
        # 从文件读取
        if args.file:
            try:
                with open(args.file, 'r', encoding='utf-8') as f:
                    return f.read()
            except Exception as e:
                print(f"读取文件错误: {e}", file=sys.stderr)
                return None

        # 直接内容
        elif args.content:
            return args.content

        # 从标准输入
        elif args.stdin:
            try:
                return sys.stdin.read()
            except Exception as e:
                print(f"读取标准输入错误: {e}", file=sys.stderr)
                return None

        return None

    def _detect_content_type(self, args: argparse.Namespace, content: str) -> str:
        """
        检测内容类型

        Args:
            args: 命令行参数
            content: 内容字符串

        Returns:
            内容类型
        """
        # 使用用户指定的类型
        if args.type:
            return args.type

        # 自动检测
        return self.parser_factory.detect_content_type(content)

    def _parse_content(self,
                      content: str,
                      content_type: str,
                      args: argparse.Namespace) -> Optional[Dict[str, Any]]:
        """
        解析内容

        Args:
            content: 内容字符串
            content_type: 内容类型
            args: 命令行参数

        Returns:
            解析后的内容字典
        """
        try:
            # 构建元数据
            metadata = {
                'source': args.source,
                'source_url': args.source_url,
                'author': args.author,
                'tags': args.tag or [],
                'created_at': datetime.now().isoformat()
            }

            # 解析内容
            return self.parser_factory.parse_content(content, content_type, metadata)
        except Exception as e:
            print(f"解析错误: {e}", file=sys.stderr)
            return None

    def _chunk_content(self,
                      parsed_content: Dict[str, Any],
                      args: argparse.Namespace) -> List:
        """
        分块内容

        Args:
            parsed_content: 解析后的内容
            args: 命令行参数

        Returns:
            分块列表
        """
        try:
            # 获取分块器
            chunker = self.chunker_factory.get_chunker(args.chunker)

            # 配置分块器
            if args.chunker == "semantic":
                chunker = self.chunker_factory.get_chunker("semantic")
                chunker.max_chunk_size = args.max_chunk_size
                chunker.min_chunk_size = args.min_chunk_size
                chunker.overlap_size = args.overlap_size
            elif args.chunker == "fixed":
                chunker = self.chunker_factory.get_chunker("fixed")
                chunker.chunk_size = args.max_chunk_size
                chunker.overlap_size = args.overlap_size

            # 分块内容
            content = parsed_content.get('content', '')
            chunks = chunker.chunk(content, parsed_content.get('metadata', {}))

            return chunks
        except Exception as e:
            print(f"分块错误: {e}", file=sys.stderr)
            return []

    def _generate_embeddings(self, chunks: List) -> List[List[float]]:
        """
        生成向量嵌入

        Args:
            chunks: 分块列表

        Returns:
            嵌入向量列表
        """
        try:
            # 获取嵌入器
            embedder = self.embedder_factory.create_embedder()

            # 生成嵌入
            embeddings = []
            for chunk in chunks:
                embedding = embedder.embed(chunk.content)
                embeddings.append(embedding)

            return embeddings
        except Exception as e:
            print(f"嵌入生成错误: {e}", file=sys.stderr)
            return []

    def _get_vector_store(self, args: argparse.Namespace):
        """获取向量存储"""
        try:
            data_dir = getattr(args, 'data_dir', './data')
            persist_directory = f"{data_dir}/vector_db"

            return VectorStoreFactory.create_vector_store(
                store_type="chroma",
                persist_directory=persist_directory,
                collection_name="memory_collection"
            )
        except Exception as e:
            print(f"创建向量存储错误: {e}", file=sys.stderr)
            return None

    def _get_metadata_store(self, args: argparse.Namespace):
        """获取元数据存储"""
        try:
            data_dir = getattr(args, 'data_dir', './data')
            db_path = f"{data_dir}/metadata.db"

            return MetadataStoreFactory.create_metadata_store(
                store_type="sqlite",
                db_path=db_path
            )
        except Exception as e:
            print(f"创建元数据存储错误: {e}", file=sys.stderr)
            return None

    def _create_vector_records(self,
                              chunks: List,
                              embeddings: List[List[float]]) -> List:
        """
        创建向量记录

        Args:
            chunks: 分块列表
            embeddings: 嵌入向量列表

        Returns:
            向量记录列表
        """
        records = []

        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            if not embedding:
                continue

            record = {
                'id': f"vec_{chunk.id}_{datetime.now().timestamp()}",
                'vector': embedding,
                'metadata': {
                    'content_id': chunk.id,
                    'chunk_type': chunk.chunk_type,
                    'word_count': len(chunk.content.split()),
                    'created_at': datetime.now().isoformat(),
                    'original_metadata': chunk.metadata or {}
                },
                'content': chunk.content
            }

            # 转换为 VectorRecord 对象
            from ..storage.vector_store import VectorRecord
            vector_record = VectorRecord(
                id=record['id'],
                vector=record['vector'],
                metadata=record['metadata'],
                content=record['content']
            )

            records.append(vector_record)

        return records

    def _create_metadata_records(self,
                                parsed_content: Dict[str, Any],
                                chunks: List,
                                args: argparse.Namespace) -> List[MetadataRecord]:
        """
        创建元数据记录

        Args:
            parsed_content: 解析后的内容
            chunks: 分块列表
            args: 命令行参数

        Returns:
            元数据记录列表
        """
        records = []

        # 构建基础元数据
        base_metadata = {
            'content_type': parsed_content.get('type', args.type),
            'title': parsed_content.get('title', ''),
            'source': args.source,
            'source_url': args.source_url,
            'author': args.author,
            'tags': args.tag or [],
            'word_count': parsed_content.get('metadata', {}).get('word_count', 0),
            'chunk_count': len(chunks)
        }

        # 创建主记录
        main_record = MetadataRecord(
            id=f"meta_main_{datetime.now().timestamp()}",
            content_id=f"content_main_{datetime.now().timestamp()}",
            content_type=base_metadata['content_type'],
            title=base_metadata['title'],
            created_at=datetime.now(),
            source=base_metadata['source'],
            source_url=base_metadata['source_url'],
            author=base_metadata['author'],
            tags=base_metadata['tags'],
            word_count=base_metadata['word_count'],
            chunk_count=base_metadata['chunk_count']
        )

        records.append(main_record)

        # 为每个分块创建元数据记录
        for i, chunk in enumerate(chunks):
            chunk_record = MetadataRecord(
                id=f"meta_chunk_{chunk.id}_{datetime.now().timestamp()}",
                content_id=chunk.id,
                content_type=f"{base_metadata['content_type']}_chunk",
                title=f"{base_metadata['title']} - 分块 {i+1}",
                created_at=datetime.now(),
                source=base_metadata['source'],
                tags=base_metadata['tags'],
                word_count=len(chunk.content.split()),
                chunk_count=1,
                parent_id=main_record.content_id
            )

            records.append(chunk_record)

        return records

    def _output_results(self,
                       args: argparse.Namespace,
                       parsed_content: Dict[str, Any],
                       chunks: List,
                       embeddings: List[List[float]]):
        """
        输出结果

        Args:
            args: 命令行参数
            parsed_content: 解析后的内容
            chunks: 分块列表
            embeddings: 嵌入向量列表
        """
        if args.verbose:
            print(f"解析结果:")
            print(f"  标题: {parsed_content.get('title', '无')}")
            print(f"  类型: {parsed_content.get('type', '未知')}")
            print(f"  词数: {parsed_content.get('metadata', {}).get('word_count', 0)}")
            print(f"  分块数: {len(chunks)}")
            print(f"  嵌入数: {len(embeddings)}")

            # 显示前几个分块
            for i, chunk in enumerate(chunks[:3]):
                print(f"\n分块 {i+1}:")
                print(f"  类型: {chunk.chunk_type}")
                print(f"  词数: {len(chunk.content.split())}")
                print(f"  内容: {chunk.content[:100]}...")

            if len(chunks) > 3:
                print(f"\n... 还有 {len(chunks) - 3} 个分块未显示")