# 向量数据库封装模块
"""
ChromaDB 向量数据库封装
支持语义存储和相似度检索
"""

import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional, Union
import numpy as np
from datetime import datetime
import json
import os
from dataclasses import dataclass

@dataclass
class VectorRecord:
    """向量记录数据类"""
    id: str
    vector: List[float]
    metadata: Dict[str, Any]
    content: Optional[str] = None

@dataclass
class QueryResult:
    """查询结果数据类"""
    id: str
    similarity: float
    metadata: Dict[str, Any]
    content: Optional[str] = None
    distance: Optional[float] = None

class VectorStore:
    """向量数据库封装类"""

    def __init__(self,
                 persist_directory: str = "./data/vector_db",
                 collection_name: str = "memory_collection",
                 embedding_function: Optional[Any] = None):
        """
        初始化向量数据库

        Args:
            persist_directory: 持久化目录
            collection_name: 集合名称
            embedding_function: 嵌入函数，如果为None则使用默认
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        # 确保目录存在
        os.makedirs(persist_directory, exist_ok=True)

        # 初始化 ChromaDB 客户端
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )

        # 获取或创建集合（使用余弦距离度量）
        # 先检查现有集合的度量方式，如果不匹配则重建
        try:
            existing = self.client.get_collection(name=collection_name)
            existing_metadata = existing.metadata or {}
            if existing_metadata.get("hnsw:space") != "cosine":
                # 旧集合使用L2距离，需要删除重建
                print(f"[VectorStore] 检测到旧集合使用L2距离，删除重建为余弦距离...")
                self.client.delete_collection(name=collection_name)
                existing = None
        except Exception:
            existing = None

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_function,
            metadata={"hnsw:space": "cosine"}
        )

    def add(self,
            records: List[VectorRecord],
            batch_size: int = 100) -> List[str]:
        """
        添加向量记录到数据库

        Args:
            records: 向量记录列表
            batch_size: 批量大小

        Returns:
            插入的ID列表
        """
        if not records:
            return []

        inserted_ids = []

        # 分批插入
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]

            # 准备数据
            ids = [record.id for record in batch]
            vectors = [record.vector for record in batch]
            metadatas = [record.metadata for record in batch]
            documents = [record.content for record in batch if record.content]

            # 插入到集合
            self.collection.add(
                ids=ids,
                embeddings=vectors,
                metadatas=metadatas,
                documents=documents if documents else None
            )

            inserted_ids.extend(ids)

        return inserted_ids

    def query(self,
              query_vector: List[float],
              top_k: int = 10,
              filter_metadata: Optional[Dict[str, Any]] = None,
              include_distances: bool = True,
              include_documents: bool = True,
              min_similarity: float = 0.0) -> List[QueryResult]:
        """
        查询相似向量

        Args:
            query_vector: 查询向量
            top_k: 返回结果数量
            filter_metadata: 元数据过滤条件
            include_distances: 是否包含距离
            include_documents: 是否包含文档内容
            min_similarity: 最低相似度阈值，低于此值的结果将被过滤（默认0.0不过滤）

        Returns:
            查询结果列表
        """
        # 构建查询参数
        query_params = {
            "query_embeddings": [query_vector],
            "n_results": top_k,
            "where": filter_metadata,
            "include": ["metadatas", "documents"]
        }

        if include_distances:
            query_params["include"].append("distances")

        # 执行查询
        results = self.collection.query(**query_params)

        # 解析结果
        query_results = []
        if results and "ids" in results and results["ids"]:
            ids = results["ids"][0]
            metadatas = results["metadatas"][0]
            documents = results.get("documents", [[]])[0]
            distances = results.get("distances", [[]])[0]

            for i, record_id in enumerate(ids):
                distance = distances[i] if i < len(distances) else 0.0
                # ChromaDB 余弦距离范围 [0, 2]，转换为相似度 [−1, 1]
                # distance=0 → 完全相同(similarity=1)
                # distance=1 → 正交(similarity=0)
                # distance=2 → 完全相反(similarity=-1)
                similarity = 1.0 - distance

                # 过滤低相似度结果
                if similarity < min_similarity:
                    continue

                result = QueryResult(
                    id=record_id,
                    similarity=similarity,
                    metadata=metadatas[i] if i < len(metadatas) else {},
                    content=documents[i] if i < len(documents) else None,
                    distance=distance
                )
                query_results.append(result)

        return query_results

    def get(self,
            ids: Optional[List[str]] = None,
            filter_metadata: Optional[Dict[str, Any]] = None,
            limit: Optional[int] = None) -> List[VectorRecord]:
        """
        获取指定记录

        Args:
            ids: 记录ID列表
            filter_metadata: 元数据过滤条件
            limit: 限制数量

        Returns:
            向量记录列表
        """
        if ids:
            results = self.collection.get(
                ids=ids,
                where=filter_metadata,
                limit=limit,
                include=["metadatas", "documents", "embeddings"]
            )
        else:
            results = self.collection.get(
                where=filter_metadata,
                limit=limit,
                include=["metadatas", "documents", "embeddings"]
            )

        records = []
        if results and "ids" in results:
            ids = results["ids"]
            embeddings = results.get("embeddings", [])
            metadatas = results.get("metadatas", [])
            documents = results.get("documents", [])

            for i, record_id in enumerate(ids):
                record = VectorRecord(
                    id=record_id,
                    vector=embeddings[i] if i < len(embeddings) else [],
                    metadata=metadatas[i] if i < len(metadatas) else {},
                    content=documents[i] if i < len(documents) else None
                )
                records.append(record)

        return records

    def update(self,
               records: List[VectorRecord]) -> List[str]:
        """
        更新记录

        Args:
            records: 向量记录列表

        Returns:
            更新的ID列表
        """
        if not records:
            return []

        updated_ids = []

        for record in records:
            # 检查记录是否存在
            existing = self.collection.get(ids=[record.id])

            if existing and "ids" in existing and existing["ids"]:
                # 更新现有记录
                self.collection.update(
                    ids=[record.id],
                    embeddings=[record.vector],
                    metadatas=[record.metadata],
                    documents=[record.content] if record.content else None
                )
                updated_ids.append(record.id)
            else:
                # 插入新记录
                self.collection.add(
                    ids=[record.id],
                    embeddings=[record.vector],
                    metadatas=[record.metadata],
                    documents=[record.content] if record.content else None
                )
                updated_ids.append(record.id)

        return updated_ids

    def delete(self,
               ids: Optional[List[str]] = None,
               filter_metadata: Optional[Dict[str, Any]] = None) -> int:
        """
        删除记录

        Args:
            ids: 记录ID列表
            filter_metadata: 元数据过滤条件

        Returns:
            删除的记录数量
        """
        if ids:
            # 先获取要删除的记录数量
            existing = self.collection.get(ids=ids)
            count = len(existing.get("ids", [])) if existing else 0

            # 删除记录
            self.collection.delete(ids=ids)
            return count
        elif filter_metadata:
            # 获取匹配的记录
            results = self.collection.get(where=filter_metadata)
            count = len(results.get("ids", [])) if results else 0

            # 删除记录
            self.collection.delete(where=filter_metadata)
            return count
        return 0

    def count(self, filter_metadata: Optional[Dict[str, Any]] = None) -> int:
        """
        统计记录数量

        Args:
            filter_metadata: 元数据过滤条件

        Returns:
            记录数量
        """
        results = self.collection.get(where=filter_metadata)
        return len(results.get("ids", [])) if results else 0

    def clear(self) -> None:
        """清空所有记录"""
        # 先获取所有ID，再逐批删除
        all_ids = self.collection.get(include=[])["ids"]
        if all_ids:
            # 分批删除，每批最多5000条
            batch_size = 5000
            for i in range(0, len(all_ids), batch_size):
                batch_ids = all_ids[i:i + batch_size]
                self.collection.delete(ids=batch_ids)

    def get_collection_stats(self) -> Dict[str, Any]:
        """
        获取集合统计信息

        Returns:
            统计信息字典
        """
        try:
            count = self.collection.count()
            return {
                "count": count,
                "collection_name": self.collection_name,
                "persist_directory": self.persist_directory
            }
        except Exception as e:
            return {
                "error": str(e),
                "collection_name": self.collection_name
            }

    def backup(self, backup_path: str) -> bool:
        """
        备份数据库

        Args:
            backup_path: 备份路径

        Returns:
            是否成功
        """
        try:
            import shutil

            if os.path.exists(self.persist_directory):
                shutil.copytree(
                    self.persist_directory,
                    backup_path,
                    dirs_exist_ok=True
                )
                return True
            return False
        except Exception:
            return False

    def restore(self, backup_path: str) -> bool:
        """
        从备份恢复数据库

        Args:
            backup_path: 备份路径

        Returns:
            是否成功
        """
        try:
            import shutil

            if os.path.exists(backup_path):
                # 清空当前数据库
                self.clear()

                # 复制备份
                shutil.copytree(
                    backup_path,
                    self.persist_directory,
                    dirs_exist_ok=True
                )

                # 重新初始化客户端
                self.client = chromadb.PersistentClient(path=self.persist_directory)
                self.collection = self.client.get_collection(self.collection_name)
                return True
            return False
        except Exception:
            return False


class VectorStoreFactory:
    """向量存储工厂"""

    @staticmethod
    def create_vector_store(
        store_type: str = "chroma",
        persist_directory: str = "./data/vector_db",
        collection_name: str = "memory_collection",
        embedding_function: Optional[Any] = None
    ) -> Optional[VectorStore]:
        """
        创建向量存储

        Args:
            store_type: 存储类型 (chroma, qdrant, milvus)
            persist_directory: 持久化目录
            collection_name: 集合名称
            embedding_function: 嵌入函数

        Returns:
            向量存储实例
        """
        if store_type.lower() == "chroma":
            return VectorStore(
                persist_directory=persist_directory,
                collection_name=collection_name,
                embedding_function=embedding_function
            )
        elif store_type.lower() == "qdrant":
            # Qdrant 实现（需要安装 qdrant-client）
            try:
                from .qdrant_store import QdrantStore
                return QdrantStore(
                    persist_directory=persist_directory,
                    collection_name=collection_name,
                    embedding_function=embedding_function
                )
            except ImportError:
                raise ImportError("Qdrant 支持需要安装 qdrant-client: pip install qdrant-client")
        elif store_type.lower() == "milvus":
            # Milvus 实现（需要安装 pymilvus）
            try:
                from .milvus_store import MilvusStore
                return MilvusStore(
                    persist_directory=persist_directory,
                    collection_name=collection_name,
                    embedding_function=embedding_function
                )
            except ImportError:
                raise ImportError("Milvus 支持需要安装 pymilvus: pip install pymilvus")
        else:
            raise ValueError(f"不支持的存储类型: {store_type}")