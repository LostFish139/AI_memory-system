# 关联命令处理器模块
"""
处理知识图谱构建和关联发现的命令
"""

import argparse
import sys
from typing import Dict, Any, List, Optional
from datetime import datetime

from ..association.graph_builder import KnowledgeGraphFactory


class AssociationCommandProcessor:
    """关联命令处理器"""

    def __init__(self):
        """初始化关联命令处理器"""
        pass

    def process(self, args: argparse.Namespace) -> int:
        """
        处理关联命令

        Args:
            args: 命令行参数

        Returns:
            退出码（0表示成功）
        """
        try:
            # 1. 创建知识图谱构建器
            builder = self._create_knowledge_graph_builder(args)
            if not builder:
                print("错误: 创建知识图谱构建器失败", file=sys.stderr)
                return 1

            # 2. 获取种子实体
            seed_entities = self._get_seed_entities(args)

            # 3. 构建知识图谱
            print(f"开始构建知识图谱...")
            if seed_entities:
                print(f"种子实体: {', '.join(seed_entities)}")
                knowledge_graph = builder.build_graph(
                    seed_entities=seed_entities,
                    max_depth=args.max_depth,
                    min_confidence=args.min_confidence
                )
            else:
                print("基于所有可用内容构建知识图谱...")
                knowledge_graph = builder.build_graph(
                    seed_entities=None,
                    max_depth=args.max_depth,
                    min_confidence=args.min_confidence
                )

            # 4. 分析图谱
            analysis_results = self._analyze_graph(knowledge_graph, args)

            # 5. 输出结果
            self._output_results(args, knowledge_graph, analysis_results)

            # 6. 导出图谱（如果需要）
            if args.output:
                self._export_graph(args, knowledge_graph)

            return 0

        except Exception as e:
            print(f"关联错误: {e}", file=sys.stderr)
            if args.verbose:
                import traceback
                traceback.print_exc(file=sys.stderr)
            return 1

    def _create_knowledge_graph_builder(self, args: argparse.Namespace):
        """创建知识图谱构建器"""
        try:
            data_dir = getattr(args, 'data_dir', './data')
            persist_directory = f"{data_dir}/vector_db"
            db_path = f"{data_dir}/metadata.db"

            return KnowledgeGraphFactory.create_knowledge_graph_builder(
                metadata_store_config={
                    "store_type": "sqlite",
                    "db_path": db_path
                },
                semantic_searcher_config={
                    "vector_store_config": {
                        "store_type": "chroma",
                        "persist_directory": persist_directory,
                        "collection_name": "memory_collection"
                    },
                    "metadata_store_config": {
                        "store_type": "sqlite",
                        "db_path": db_path
                    },
                    "embedder_config": {
                        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                        "device": "cpu"
                    }
                },
                embedder_config={
                    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                    "device": "cpu"
                }
            )
        except Exception as e:
            print(f"创建知识图谱构建器错误: {e}", file=sys.stderr)
            return None

    def _get_seed_entities(self, args: argparse.Namespace) -> List[str]:
        """
        获取种子实体

        Args:
            args: 命令行参数

        Returns:
            种子实体列表
        """
        seed_entities = []

        if hasattr(args, 'entity') and args.entity:
            seed_entities.extend(args.entity)

        # 如果没有提供种子实体，可以尝试从现有内容中提取
        if not seed_entities:
            try:
                # 这里可以添加自动提取种子实体的逻辑
                # 例如：从最近添加的内容中提取
                from ..storage.metadata_store import MetadataStoreFactory
                from ..association.graph_builder import EntityExtractor

                data_dir = getattr(args, 'data_dir', './data')
                db_path = f"{data_dir}/metadata.db"

                metadata_store = MetadataStoreFactory.create_metadata_store(
                    store_type="sqlite",
                    db_path=db_path
                )

                # 获取最近的内容
                recent_content = metadata_store.search_by_time_range(
                    start_date=datetime(2020, 1, 1),
                    end_date=datetime.now(),
                    limit=10
                )

                # 提取实体作为种子
                entity_extractor = EntityExtractor()
                for content in recent_content:
                    if content.custom_metadata and content.custom_metadata.get('fulltext_content'):
                        entities = entity_extractor.extract_entities(
                            content.custom_metadata['fulltext_content'],
                            content.content_id
                        )
                        seed_entities.extend([e.name for e in entities[:2]])  # 每个内容取前2个实体

                # 去重并限制数量
                seed_entities = list(set(seed_entities))[:5]  # 最多5个种子实体

            except Exception as e:
                if args.verbose:
                    print(f"自动提取种子实体失败: {e}", file=sys.stderr)

        return seed_entities

    def _analyze_graph(self,
                      knowledge_graph,
                      args: argparse.Namespace) -> Dict[str, Any]:
        """
        分析知识图谱

        Args:
            knowledge_graph: 知识图谱
            args: 命令行参数

        Returns:
            分析结果
        """
        from ..association.graph_builder import GraphAnalyzer

        analyzer = GraphAnalyzer()

        analysis_results = {
            'entity_count': len(knowledge_graph.entities),
            'relation_count': len(knowledge_graph.relations),
            'graph_stats': self._get_graph_stats(knowledge_graph.graph),
            'central_entities': [],
            'communities': [],
            'entity_paths': []
        }

        # 中心实体分析
        if knowledge_graph.entities and knowledge_graph.relations:
            try:
                central_entities = analyzer.get_central_entities(
                    knowledge_graph.graph,
                    top_k=10
                )
                analysis_results['central_entities'] = [
                    (entity_id, self._get_entity_name(knowledge_graph, entity_id), score)
                    for entity_id, score in central_entities
                ]
            except Exception as e:
                if args.verbose:
                    print(f"中心实体分析失败: {e}", file=sys.stderr)

        # 社区发现
        if len(knowledge_graph.graph.nodes) > 10:  # 节点数足够时才进行社区分析
            try:
                communities = analyzer.get_entity_communities(knowledge_graph.graph)
                analysis_results['communities'] = []
                for i, community in enumerate(communities):
                    community_info = {
                        'id': i,
                        'size': len(community),
                        'entities': [
                            self._get_entity_name(knowledge_graph, entity_id)
                            for entity_id in community[:10]  # 只显示前10个
                        ]
                    }
                    analysis_results['communities'].append(community_info)
            except Exception as e:
                if args.verbose:
                    print(f"社区发现失败: {e}", file=sys.stderr)

        # 实体间路径（如果有种子实体）
        seed_entities = self._get_seed_entities(args)
        if seed_entities and len(seed_entities) >= 2:
            try:
                # 找到实体ID
                entity_ids = {}
                for entity_id, entity in knowledge_graph.entities.items():
                    if entity.name.lower() in [se.lower() for se in seed_entities]:
                        entity_ids[entity.name] = entity_id

                # 查找路径
                paths = []
                entities_list = list(entity_ids.keys())
                for i in range(len(entities_list)):
                    for j in range(i + 1, len(entities_list)):
                        entity1 = entities_list[i]
                        entity2 = entities_list[j]
                        entity1_id = entity_ids[entity1]
                        entity2_id = entity_ids[entity2]

                        try:
                            path = analyzer.find_paths_between_entities(
                                knowledge_graph.graph,
                                entity1_id,
                                entity2_id,
                                max_length=5
                            )
                            if path:
                                paths.append({
                                    'from': entity1,
                                    'to': entity2,
                                    'path': path[0] if path else []
                                })
                        except:
                            pass

                analysis_results['entity_paths'] = paths
            except Exception as e:
                if args.verbose:
                    print(f"实体路径分析失败: {e}", file=sys.stderr)

        return analysis_results

    def _get_graph_stats(self, graph) -> Dict[str, Any]:
        """获取图统计信息"""
        try:
            return {
                'node_count': graph.number_of_nodes(),
                'edge_count': graph.number_of_edges(),
                'density': nx.density(graph),
                'is_connected': nx.is_connected(graph) if graph.number_of_nodes() > 0 else False,
                'connected_components': nx.number_connected_components(graph) if graph.number_of_nodes() > 0 else 0
            }
        except:
            return {}

    def _get_entity_name(self, knowledge_graph, entity_id: str) -> str:
        """获取实体名称"""
        entity = knowledge_graph.entities.get(entity_id)
        return entity.name if entity else entity_id

    def _output_results(self,
                       args: argparse.Namespace,
                       knowledge_graph,
                       analysis_results: Dict[str, Any]):
        """
        输出结果

        Args:
            args: 命令行参数
            knowledge_graph: 知识图谱
            analysis_results: 分析结果
        """
        print("\n知识图谱构建完成！")
        print("=" * 80)
        print(f"实体数量: {analysis_results['entity_count']}")
        print(f"关系数量: {analysis_results['relation_count']}")

        if analysis_results['graph_stats']:
            print("\n图统计信息:")
            for key, value in analysis_results['graph_stats'].items():
                print(f"  {key}: {value}")

        # 输出中心实体
        if analysis_results['central_entities']:
            print("\n中心实体（按重要性）:")
            for entity_id, entity_name, score in analysis_results['central_entities']:
                print(f"  {entity_name}: {score:.4f}")

        # 输出社区
        if analysis_results['communities']:
            print("\n发现的主题社区:")
            for community in analysis_results['communities'][:3]:  # 只显示前3个社区
                print(f"\n  社区 {community['id']} (大小: {community['size']}):")
                entities_str = ', '.join(community['entities'])
                if len(community['entities']) < community['size']:
                    entities_str += f" ... 等 {community['size']} 个实体"
                print(f"    {entities_str}")

        # 输出实体路径
        if analysis_results['entity_paths']:
            print("\n实体间关联路径:")
            for path_info in analysis_results['entity_paths'][:3]:  # 只显示前3条路径
                print(f"\n  {path_info['from']}  ->  {path_info['to']}:")
                path_str = ' -> '.join([
                    self._get_entity_name(knowledge_graph, entity_id)
                    for entity_id in path_info['path']
                ])
                print(f"    {path_str}")

        # 输出一些示例关系
        if knowledge_graph.relations:
            print("\n示例关系:")
            for relation in knowledge_graph.relations[:5]:  # 显示前5个关系
                source_name = self._get_entity_name(knowledge_graph, relation.source_entity)
                target_name = self._get_entity_name(knowledge_graph, relation.target_entity)
                print(f"  {source_name} --[{relation.relation_type}]--> {target_name} (置信度: {relation.weight:.4f})")

        print("\n" + "=" * 80)
        print(f"知识图谱构建分析完成!")

    def _export_graph(self, args: argparse.Namespace, knowledge_graph):
        """导出图谱"""
        try:
            from ..association.graph_builder import GraphAnalyzer

            analyzer = GraphAnalyzer()
            output_path = args.output

            analyzer.export_graph_to_json(knowledge_graph.graph, output_path)
            print(f"\n知识图谱已导出到: {output_path}")
            print(f"可以使用网络可视化工具（如 Gephi、Neo4j）打开此文件")
        except Exception as e:
            print(f"导出图谱错误: {e}", file=sys.stderr)