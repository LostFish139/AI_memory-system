# 知识图谱构建模块
"""
实体-关系-实体的轻量级知识图谱构建
支持共现分析、语义聚类、关联发现
"""

from typing import List, Dict, Any, Optional, Tuple, Set
import networkx as nx
import numpy as np
from collections import defaultdict, Counter
from dataclasses import dataclass
from datetime import datetime
import json
import re

from ..storage.metadata_store import MetadataStore, MetadataRecord
from ..retrieval.semantic_search import SemanticSearcher, SearchResult
from ..ingestion.embedder import BaseEmbedder as Embedder

@dataclass
class Entity:
    """实体数据类"""
    id: str
    name: str
    entity_type: str
    source: str
    confidence: float
    metadata: Optional[Dict[str, Any]] = None

@dataclass
class Relation:
    """关系数据类"""
    id: str
    source_entity: str
    target_entity: str
    relation_type: str
    weight: float
    evidence: List[str]  # 支持该关系的证据内容ID
    created_at: datetime
    metadata: Optional[Dict[str, Any]] = None

@dataclass
class KnowledgeGraph:
    """知识图谱数据类"""
    entities: Dict[str, Entity]
    relations: List[Relation]
    graph: nx.Graph
    metadata: Dict[str, Any]


class EntityExtractor:
    """实体提取器"""

    def __init__(self):
        """初始化实体提取器"""
        # 定义实体类型模式
        self.entity_patterns = {
            'person': [
                r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',  # 人名
                r'@\w+',  # @提及
            ],
            'organization': [
                r'\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*\b',  # 组织名
                r'\b\w+(?:\s+\w+)* Inc\.?\b',
                r'\b\w+(?:\s+\w+)* Ltd\.?\b',
            ],
            'concept': [
                r'\b[A-Z][a-z]+(?: [A-Z][a-z]+)*\b',  # 概念名
            ],
            'technology': [
                r'\b[A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+)*\b',  # 技术名
                r'Python|JavaScript|TypeScript|Java|C\+\+|C#|Go|Ruby|PHP|Kotlin|Swift|Rust',
                r'AI|ML|NLP|CV|LLM|GPT|BERT|Transformer',
            ],
            'date': [
                r'\b\d{4}-\d{2}-\d{2}\b',  # ISO 日期
                r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{1,2},? \d{4}\b',  # 英文日期
            ],
            'url': [
                r'https?://[^\s]+',  # URL
            ],
        }

        # 停用词
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'must', 'shall', 'can', 'this', 'that',
            'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they'
        }

    def extract_entities(self, text: str, source: str = "unknown") -> List[Entity]:
        """
        从文本中提取实体

        Args:
            text: 文本内容
            source: 来源标识

        Returns:
            实体列表
        """
        entities = []

        # 提取不同类型的实体
        for entity_type, patterns in self.entity_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    entity_text = match.group()
                    entity_id = f"{entity_type}_{hash(entity_text)}_{hash(source)}"

                    # 过滤停用词和短文本
                    if entity_text.lower() in self.stop_words or len(entity_text) < 3:
                        continue

                    # 计算置信度
                    confidence = self._calculate_confidence(entity_text, entity_type, text)

                    entity = Entity(
                        id=entity_id,
                        name=entity_text,
                        entity_type=entity_type,
                        source=source,
                        confidence=confidence,
                        metadata={
                            'match_position': (match.start(), match.end()),
                            'context': text[max(0, match.start() - 20):min(len(text), match.end() + 20)]
                        }
                    )
                    entities.append(entity)

        # 去重
        unique_entities = self._deduplicate_entities(entities)

        return unique_entities

    def _calculate_confidence(self, entity_text: str, entity_type: str, context: str) -> float:
        """
        计算实体置信度

        Args:
            entity_text: 实体文本
            entity_type: 实体类型
            context: 上下文文本

        Returns:
            置信度分数
        """
        confidence = 0.5

        # 基于实体长度
        confidence += min(len(entity_text) * 0.02, 0.2)

        # 基于实体类型特定规则
        if entity_type == 'person':
            # 检查是否包含常见人名成分
            name_parts = entity_text.split()
            if len(name_parts) >= 2:
                confidence += 0.2
        elif entity_type == 'technology':
            # 技术术语通常是大写或特定格式
            if entity_text.isupper() or any(c.isupper() for c in entity_text[1:]):
                confidence += 0.1
        elif entity_type == 'organization':
            # 组织名通常包含特定后缀
            org_suffixes = ['Inc', 'Ltd', 'Corp', 'Co', 'LLC']
            if any(suffix in entity_text for suffix in org_suffixes):
                confidence += 0.15

        # 基于上下文（是否在标题或重要位置）
        if entity_text in context[:100]:  # 在开头
            confidence += 0.1

        return min(confidence, 1.0)

    def _deduplicate_entities(self, entities: List[Entity]) -> List[Entity]:
        """
        去重实体

        Args:
            entities: 实体列表

        Returns:
            去重后的实体列表
        """
        entity_map = {}

        for entity in entities:
            key = (entity.name.lower(), entity.entity_type)
            if key not in entity_map:
                entity_map[key] = entity
            else:
                # 保留置信度更高的实体
                if entity.confidence > entity_map[key].confidence:
                    entity_map[key] = entity

        return list(entity_map.values())


class RelationExtractor:
    """关系提取器"""

    def __init__(self):
        """初始化关系提取器"""
        # 定义关系模式
        self.relation_patterns = {
            'mentions': {
                'pattern': r'(\b\w+\b)\s+(?:提到|提及|说|表示)\s+(\b\w+\b)',
                'confidence': 0.6
            },
            'works_at': {
                'pattern': r'(\b\w+\b)\s+(?:在|于|任职于)\s+(\b\w+\b)',
                'confidence': 0.7
            },
            'develops': {
                'pattern': r'(\b\w+\b)\s+(?:开发|研发|创造)\s+(\b\w+\b)',
                'confidence': 0.7
            },
            'uses': {
                'pattern': r'(\b\w+\b)\s+(?:使用|采用|运用)\s+(\b\w+\b)',
                'confidence': 0.6
            },
            'related_to': {
                'pattern': r'(\b\w+\b)\s+(?:与|和|同)\s+(\b\w+\b)\s+(?:相关|有关|联系)',
                'confidence': 0.5
            },
            'part_of': {
                'pattern': r'(\b\w+\b)\s+(?:是|属于|包含)\s+(\b\w+\b)',
                'confidence': 0.6
            },
        }

    def extract_relations(self,
                         entities: List[Entity],
                         search_results: List[SearchResult]) -> List[Relation]:
        """
        提取实体间的关系

        Args:
            entities: 实体列表
            search_results: 搜索结果（提供上下文）

        Returns:
            关系列表
        """
        relations = []

        # 构建实体名称到ID的映射
        entity_map = {entity.name.lower(): entity.id for entity in entities}

        # 从搜索结果中提取关系
        for result in search_results:
            if not result.content:
                continue

            # 提取文本中的关系
            text_relations = self._extract_from_text(
                result.content,
                entity_map,
                result.content_id
            )
            relations.extend(text_relations)

        # 基于共现分析提取关系
        cooccurrence_relations = self._extract_from_cooccurrence(entities, search_results)
        relations.extend(cooccurrence_relations)

        # 去重和过滤
        unique_relations = self._deduplicate_relations(relations)

        return unique_relations

    def _extract_from_text(self,
                          text: str,
                          entity_map: Dict[str, str],
                          evidence_id: str) -> List[Relation]:
        """
        从文本中提取关系

        Args:
            text: 文本内容
            entity_map: 实体映射
            evidence_id: 证据ID

        Returns:
            关系列表
        """
        relations = []

        for relation_type, pattern_info in self.relation_patterns.items():
            pattern = pattern_info['pattern']
            base_confidence = pattern_info['confidence']

            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entity1_text = match.group(1)
                entity2_text = match.group(2)

                # 检查实体是否在实体映射中
                entity1_id = entity_map.get(entity1_text.lower())
                entity2_id = entity_map.get(entity2_text.lower())

                if entity1_id and entity2_id:
                    # 创建关系
                    relation_id = f"{relation_type}_{entity1_id}_{entity2_id}"

                    # 计算置信度
                    confidence = self._calculate_relation_confidence(
                        entity1_text, entity2_text, relation_type, text, base_confidence
                    )

                    if confidence > 0.3:  # 置信度阈值
                        relation = Relation(
                            id=relation_id,
                            source_entity=entity1_id,
                            target_entity=entity2_id,
                            relation_type=relation_type,
                            weight=confidence,
                            evidence=[evidence_id],
                            created_at=datetime.now(),
                            metadata={
                                'pattern': pattern,
                                'match_position': (match.start(), match.end()),
                                'context': text[max(0, match.start() - 30):min(len(text), match.end() + 30)]
                            }
                        )
                        relations.append(relation)

        return relations

    def _extract_from_cooccurrence(self,
                                  entities: List[Entity],
                                  search_results: List[SearchResult],
                                  window_size: int = 100) -> List[Relation]:
        """
        从共现分析中提取关系

        Args:
            entities: 实体列表
            search_results: 搜索结果
            window_size: 窗口大小

        Returns:
            关系列表
        """
        relations = []

        # 构建实体ID到名称的映射
        entity_id_map = {entity.id: entity.name for entity in entities}

        # 按文档统计共现
        cooccurrence_counts = defaultdict(int)

        for result in search_results:
            if not result.content:
                continue

            # 在文档中查找实体
            doc_entities = []
            for entity in entities:
                if entity.name.lower() in result.content.lower():
                    doc_entities.append(entity.id)

            # 统计共现
            for i, entity1 in enumerate(doc_entities):
                for entity2 in doc_entities[i + 1:]:
                    if entity1 != entity2:
                        pair_key = tuple(sorted([entity1, entity2]))
                        cooccurrence_counts[pair_key] += 1

        # 创建关系
        total_docs = len([r for r in search_results if r.content])
        if total_docs > 0:
            for (entity1, entity2), count in cooccurrence_counts.items():
                if count >= 2:  # 至少共现2次
                    # 计算权重（归一化共现频率）
                    weight = count / total_docs

                    relation_id = f"cooccurrence_{entity1}_{entity2}"

                    relation = Relation(
                        id=relation_id,
                        source_entity=entity1,
                        target_entity=entity2,
                        relation_type="cooccurrence",
                        weight=weight,
                        evidence=[],  # 可以从具体文档中收集
                        created_at=datetime.now(),
                        metadata={
                            'cooccurrence_count': count,
                            'total_documents': total_docs
                        }
                    )
                    relations.append(relation)

        return relations

    def _calculate_relation_confidence(self,
                                      entity1: str,
                                      entity2: str,
                                      relation_type: str,
                                      text: str,
                                      base_confidence: float) -> float:
        """
        计算关系置信度

        Args:
            entity1: 实体1
            entity2: 实体2
            relation_type: 关系类型
            text: 文本内容
            base_confidence: 基础置信度

        Returns:
            置信度分数
        """
        confidence = base_confidence

        # 基于实体距离
        distance = abs(text.find(entity1) - text.find(entity2))
        if distance < 50:
            confidence += 0.1
        elif distance > 200:
            confidence -= 0.1

        # 基于关系类型特定规则
        if relation_type == 'mentions':
            # 检查是否包含引号
            if '"' in text or '“' in text or '”' in text:
                confidence += 0.1

        return max(min(confidence, 1.0), 0.0)

    def _deduplicate_relations(self, relations: List[Relation]) -> List[Relation]:
        """
        去重关系

        Args:
            relations: 关系列表

        Returns:
            去重后的关系列表
        """
        relation_map = {}

        for relation in relations:
            key = (relation.source_entity, relation.target_entity, relation.relation_type)
            if key not in relation_map:
                relation_map[key] = relation
            else:
                # 合并证据
                existing = relation_map[key]
                existing.evidence = list(set(existing.evidence + relation.evidence))
                # 更新权重为最大值
                existing.weight = max(existing.weight, relation.weight)

        return list(relation_map.values())


class KnowledgeGraphBuilder:
    """知识图谱构建器"""

    def __init__(self,
                 metadata_store: MetadataStore,
                 semantic_searcher: SemanticSearcher,
                 embedder: Embedder):
        """
        初始化知识图谱构建器

        Args:
            metadata_store: 元数据存储
            semantic_searcher: 语义检索器
            embedder: 嵌入器
        """
        self.metadata_store = metadata_store
        self.semantic_searcher = semantic_searcher
        self.embedder = embedder

        self.entity_extractor = EntityExtractor()
        self.relation_extractor = RelationExtractor()

    def build_graph(self,
                   seed_entities: Optional[List[str]] = None,
                   max_depth: int = 2,
                   min_confidence: float = 0.5) -> KnowledgeGraph:
        """
        构建知识图谱

        Args:
            seed_entities: 种子实体列表
            max_depth: 搜索深度
            min_confidence: 最小置信度

        Returns:
            知识图谱
        """
        # 1. 收集内容
        content_records = self._collect_content(seed_entities, max_depth)

        # 2. 提取实体
        all_entities = []
        content_entities_map = {}

        for record in content_records:
            entities = self.entity_extractor.extract_entities(
                record.content or "",
                record.content_id
            )
            # 过滤低置信度实体
            high_confidence_entities = [
                e for e in entities if e.confidence >= min_confidence
            ]
            all_entities.extend(high_confidence_entities)
            content_entities_map[record.content_id] = high_confidence_entities

        # 去重实体
        unique_entities = self._deduplicate_entities(all_entities)

        # 3. 搜索相关内容
        search_results = self._search_related_content(unique_entities)

        # 4. 提取关系
        all_relations = []
        for entity in unique_entities:
            related_results = [
                r for r in search_results
                if entity.name.lower() in (r.title or "").lower() or
                   entity.name.lower() in (r.content or "").lower()
            ]
            relations = self.relation_extractor.extract_relations(
                [entity],
                related_results
            )
            all_relations.extend(relations)

        # 5. 构建图
        graph = self._build_graph(unique_entities, all_relations)

        # 6. 创建知识图谱对象
        knowledge_graph = KnowledgeGraph(
            entities={entity.id: entity for entity in unique_entities},
            relations=all_relations,
            graph=graph,
            metadata={
                'creation_time': datetime.now(),
                'entity_count': len(unique_entities),
                'relation_count': len(all_relations),
                'seed_entities': seed_entities,
                'max_depth': max_depth,
                'min_confidence': min_confidence
            }
        )

        return knowledge_graph

    def _collect_content(self,
                        seed_entities: Optional[List[str]],
                        max_depth: int) -> List[MetadataRecord]:
        """
        收集内容

        Args:
            seed_entities: 种子实体
            max_depth: 搜索深度

        Returns:
            元数据记录列表
        """
        content_records = []

        if seed_entities:
            # 基于种子实体搜索
            for entity in seed_entities:
                search_results = self.semantic_searcher.search_by_text(
                    entity,
                    top_k=20
                )
                for result in search_results:
                    metadata = self.metadata_store.get(result.content_id)
                    if metadata:
                        content_records.append(metadata)
        else:
            # 获取所有内容
            content_records = self._get_all_content()

        return content_records

    def _get_all_content(self, limit: int = 100) -> List[MetadataRecord]:
        """
        获取所有内容

        Args:
            limit: 限制数量

        Returns:
            元数据记录列表
        """
        try:
            # 使用 metadata_store 的 get_by_ids 方法获取内容
            # 这里简化为获取最近的内容
            results = self.metadata_store.search_by_time_range(
                start_date=datetime(2000, 1, 1),
                end_date=datetime.now(),
                content_type=None
            )
            return results[:limit]
        except Exception:
            return []

    def _search_related_content(self, entities: List[Entity]) -> List[SearchResult]:
        """
        搜索相关内容

        Args:
            entities: 实体列表

        Returns:
            搜索结果列表
        """
        all_results = []

        for entity in entities:
            # 搜索与实体相关的内容
            search_results = self.semantic_searcher.search_by_text(
                entity.name,
                top_k=10
            )
            all_results.extend(search_results)

        # 去重
        unique_results = self._deduplicate_search_results(all_results)

        return unique_results

    def _deduplicate_entities(self, entities: List[Entity]) -> List[Entity]:
        """
        去重实体

        Args:
            entities: 实体列表

        Returns:
            去重后的实体列表
        """
        entity_map = {}

        for entity in entities:
            key = entity.name.lower()
            if key not in entity_map:
                entity_map[key] = entity
            else:
                # 保留置信度更高的实体
                if entity.confidence > entity_map[key].confidence:
                    entity_map[key] = entity

        return list(entity_map.values())

    def _deduplicate_search_results(self, results: List[SearchResult]) -> List[SearchResult]:
        """
        去重搜索结果

        Args:
            results: 搜索结果列表

        Returns:
            去重后的搜索结果列表
        """
        seen_ids = set()
        unique_results = []

        for result in results:
            if result.content_id not in seen_ids:
                seen_ids.add(result.content_id)
                unique_results.append(result)

        return unique_results

    def _build_graph(self,
                    entities: List[Entity],
                    relations: List[Relation]) -> nx.Graph:
        """
        构建图

        Args:
            entities: 实体列表
            relations: 关系列表

        Returns:
            NetworkX 图
        """
        G = nx.Graph()

        # 添加节点
        for entity in entities:
            G.add_node(
                entity.id,
                name=entity.name,
                entity_type=entity.entity_type,
                source=entity.source,
                confidence=entity.confidence,
                metadata=entity.metadata or {}
            )

        # 添加边
        for relation in relations:
            G.add_edge(
                relation.source_entity,
                relation.target_entity,
                relation_type=relation.relation_type,
                weight=relation.weight,
                evidence=relation.evidence,
                metadata=relation.metadata or {}
            )

        return G


class GraphAnalyzer:
    """图谱分析器"""

    @staticmethod
    def get_central_entities(graph: nx.Graph, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        获取中心实体（按度中心性）

        Args:
            graph: 图
            top_k: 返回数量

        Returns:
            (实体ID, 中心性分数) 列表
        """
        centrality = nx.degree_centrality(graph)
        sorted_entities = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
        return sorted_entities[:top_k]

    @staticmethod
    def get_entity_communities(graph: nx.Graph) -> List[List[str]]:
        """
        获取实体社区

        Args:
            graph: 图

        Returns:
            社区列表（每个社区是实体ID列表）
        """
        try:
            communities = nx.community.louvain_communities(graph, weight='weight')
            return [list(community) for community in communities]
        except:
            return []

    @staticmethod
    def find_paths_between_entities(graph: nx.Graph,
                                   entity1: str,
                                   entity2: str,
                                   max_length: int = 5) -> List[List[str]]:
        """
        查找实体间的路径

        Args:
            graph: 图
            entity1: 实体1 ID
            entity2: 实体2 ID
            max_length: 最大路径长度

        Returns:
            路径列表
        """
        try:
            paths = nx.all_simple_paths(graph, entity1, entity2, cutoff=max_length)
            return list(paths)
        except:
            return []

    @staticmethod
    def export_graph_to_json(graph: nx.Graph, output_path: str):
        """
        导出图为JSON格式

        Args:
            graph: 图
            output_path: 输出路径
        """
        data = nx.node_link_data(graph)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


class KnowledgeGraphFactory:
    """知识图谱工厂"""

    @staticmethod
    def create_knowledge_graph_builder(
        metadata_store_config: Optional[Dict[str, Any]] = None,
        semantic_searcher_config: Optional[Dict[str, Any]] = None,
        embedder_config: Optional[Dict[str, Any]] = None
    ) -> KnowledgeGraphBuilder:
        """
        创建知识图谱构建器

        Args:
            metadata_store_config: 元数据存储配置
            semantic_searcher_config: 语义检索器配置
            embedder_config: 嵌入器配置

        Returns:
            知识图谱构建器实例
        """
        from ..storage.metadata_store import MetadataStoreFactory
        from ..retrieval.semantic_search import SemanticSearchFactory
        from ..ingestion.embedder import EmbedderFactory

        # 创建元数据存储
        ms_config = metadata_store_config or {
            "store_type": "sqlite",
            "db_path": "./data/metadata.db"
        }
        metadata_store = MetadataStoreFactory.create_metadata_store(**ms_config)

        # 创建语义检索器
        ss_config = semantic_searcher_config or {
            "vector_store_config": {
                "store_type": "chroma",
                "persist_directory": "./data/vector_db",
                "collection_name": "memory_collection"
            },
            "metadata_store_config": ms_config,
            "embedder_config": embedder_config or {
                "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                "device": "cpu"
            }
        }
        semantic_searcher = SemanticSearchFactory.create_semantic_searcher(**ss_config)

        # 创建嵌入器
        embedder_config = embedder_config or {
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "device": "cpu"
        }
        embedder = EmbedderFactory.create_embedder(**embedder_config)

        return KnowledgeGraphBuilder(
            metadata_store=metadata_store,
            semantic_searcher=semantic_searcher,
            embedder=embedder
        )