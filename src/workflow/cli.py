# 命令行界面模块
"""
AI-Native 个人记忆系统的命令行界面
"""

import argparse
import sys
from typing import Dict, Any, Optional, List
from datetime import datetime

# 系统组件
from ..ingestion.parsers import ParserFactory
from ..ingestion.chunker import ChunkerFactory
from ..ingestion.embedder import EmbedderFactory

from ..storage.vector_store import VectorStoreFactory
from ..storage.metadata_store import MetadataStoreFactory

from ..retrieval.semantic_search import SemanticSearchFactory
from ..retrieval.hybrid_search import HybridSearchFactory
from ..retrieval.reranker import RerankerFactory

from ..association.graph_builder import KnowledgeGraphFactory

from ..evaluation.metrics import MetricsFactory

# 命令处理器
from ..workflow.ingestion_commands import IngestionCommandProcessor
from ..workflow.search_commands import SearchCommandProcessor
from ..workflow.association_commands import AssociationCommandProcessor
from ..workflow.evaluation_commands import EvaluationCommandProcessor


class MemorySystemCLI:
    """记忆系统命令行界面"""

    def __init__(self):
        """初始化命令行界面"""
        self.parser = self._create_parser()
        self.command_processors = self._create_command_processors()

    def run(self, args: Optional[List[str]] = None) -> int:
        """
        运行命令行界面

        Args:
            args: 命令行参数列表（如果为None则使用sys.argv[1:]）

        Returns:
            退出码（0表示成功）
        """
        try:
            # 解析参数
            parsed_args = self.parser.parse_args(args)

            # 处理命令
            exit_code = self._process_command(parsed_args)

            return exit_code
        except argparse.ArgumentError as e:
            print(f"参数错误: {e}", file=sys.stderr)
            self.parser.print_help(file=sys.stderr)
            return 2
        except Exception as e:
            print(f"系统错误: {e}", file=sys.stderr)
            return 1

    def _create_parser(self) -> argparse.ArgumentParser:
        """创建主解析器"""
        parser = argparse.ArgumentParser(
            prog="memory-system",
            description="AI-Native 个人记忆系统",
            formatter_class=argparse.RawDescriptionFormatter
        )

        # 全局选项
        parser.add_argument(
            "--config",
            "-c",
            help="配置文件路径",
            default="./config.yaml"
        )

        parser.add_argument(
            "--data-dir",
            "-d",
            help="数据目录路径",
            default="./data"
        )

        parser.add_argument(
            "--verbose",
            "-v",
            help="详细输出",
            action="store_true"
        )

        parser.add_argument(
            "--version",
            action="version",
            version="memory-system 1.0.0"
        )

        # 子命令
        subparsers = parser.add_subparsers(dest="command", required=True)

        # 摄取命令
        self._create_ingestion_parser(subparsers)

        # 搜索命令
        self._create_search_parser(subparsers)

        # 关联命令
        self._create_association_parser(subparsers)

        # 评估命令
        self._create_evaluation_parser(subparsers)

        # 管理命令
        self._create_management_parser(subparsers)

        return parser

    def _create_command_processors(self) -> Dict[str, Any]:
        """创建命令处理器"""
        return {
            "ingestion": IngestionCommandProcessor(),
            "search": SearchCommandProcessor(),
            "association": AssociationCommandProcessor(),
            "evaluation": EvaluationCommandProcessor()
        }

    def _create_ingestion_parser(self, subparsers: argparse._SubParsersAction):
        """创建摄取命令解析器"""
        ingestion_parser = subparsers.add_parser(
            "ingest",
            help="摄取内容到系统"
        )

        # 摄取选项
        ingestion_parser.add_argument(
            "--type",
            "-t",
            help="内容类型",
            choices=["text", "markdown", "html", "conversation"],
            default="text"
        )

        ingestion_parser.add_argument(
            "--source",
            "-s",
            help="内容来源",
            default="unknown"
        )

        ingestion_parser.add_argument(
            "--source-url",
            "-u",
            help="内容来源URL"
        )

        ingestion_parser.add_argument(
            "--author",
            "-a",
            help="内容作者"
        )

        ingestion_parser.add_argument(
            "--tag",
            "-g",
            help="内容标签",
            action="append"
        )

        # 输入方式
        input_group = ingestion_parser.add_mutually_exclusive_group()

        input_group.add_argument(
            "--file",
            "-f",
            help="输入文件路径"
        )

        input_group.add_argument(
            "--content",
            "-c",
            help="直接输入内容"
        )

        input_group.add_argument(
            "--stdin",
            "-i",
            help="从标准输入读取",
            action="store_true"
        )

        # 分块选项
        chunk_group = ingestion_parser.add_argument_group("分块选项")

        chunk_group.add_argument(
            "--chunker",
            "-k",
            help="分块器类型",
            choices=["semantic", "fixed", "paragraph"],
            default="semantic"
        )

        chunk_group.add_argument(
            "--max-chunk-size",
            help="最大分块长度",
            type=int,
            default=300
        )

        chunk_group.add_argument(
            "--min-chunk-size",
            help="最小区块长度",
            type=int,
            default=50
        )

        chunk_group.add_argument(
            "--overlap-size",
            help="分块重叠长度",
            type=int,
            default=20
        )

        return ingestion_parser

    def _create_search_parser(self, subparsers: argparse._SubParsersAction):
        """创建搜索命令解析器"""
        search_parser = subparsers.add_parser(
            "search",
            help="搜索系统中的内容"
        )

        # 搜索查询
        search_parser.add_argument(
            "query",
            help="搜索查询文本"
        )

        # 搜索选项
        search_parser.add_argument(
            "--type",
            "-t",
            help="内容类型过滤",
            choices=["text", "markdown", "html", "conversation"]
        )

        search_parser.add_argument(
            "--tag",
            "-g",
            help="标签过滤",
            action="append"
        )

        search_parser.add_argument(
            "--time-range",
            "-r",
            help="时间范围过滤"
        )

        search_parser.add_argument(
            "--max-results",
            "-m",
            help="最大结果数",
            type=int,
            default=10
        )

        # 搜索方法
        method_group = search_parser.add_mutually_exclusive_group()

        method_group.add_argument(
            "--semantic",
            "-s",
            help="使用语义搜索",
            action="store_true"
        )

        method_group.add_argument(
            "--keyword",
            "-w",
            help="使用关键词搜索",
            action="store_true"
        )

        method_group.add_argument(
            "--hybrid",
            "-y",
            help="使用混合搜索",
            action="store_true",
            default=True
        )

        # 权重选项
        weight_group = search_parser.add_argument_group("权重选项")

        weight_group.add_argument(
            "--semantic-weight",
            help="语义搜索权重",
            type=float,
            default=0.7
        )

        weight_group.add_argument(
            "--keyword-weight",
            help="关键词搜索权重",
            type=float,
            default=0.3
        )

        # 重排序选项
        rerank_group = search_parser.add_argument_group("重排序选项")

        rerank_group.add_argument(
            "--rerank",
            "-z",
            help="使用重排序",
            action="store_true",
            default=True
        )

        rerank_group.add_argument(
            "--rerank-method",
            help="重排序方法",
            choices=["cross_encoder", "diversity", "recency", "hybrid"],
            default="cross_encoder"
        )

        return search_parser

    def _create_association_parser(self, subparsers: argparse._SubParsersAction):
        """创建关联命令解析器"""
        association_parser = subparsers.add_parser(
            "associate",
            help="构建知识图谱和关联发现"
        )

        # 种子实体
        association_parser.add_argument(
            "--entity",
            "-e",
            help="种子实体名称",
            action="append"
        )

        # 构建选项
        association_parser.add_argument(
            "--max-depth",
            "-d",
            help="最大搜索深度",
            type=int,
            default=2
        )

        association_parser.add_argument(
            "--min-confidence",
            "-c",
            help="最小置信度",
            type=float,
            default=0.5
        )

        # 输出选项
        association_parser.add_argument(
            "--output",
            "-o",
            help="输出文件路径"
        )

        return association_parser

    def _create_evaluation_parser(self, subparsers: argparse._SubParsersAction):
        """创建评估命令解析器"""
        evaluation_parser = subparsers.add_parser(
            "evaluate",
            help="运行系统评估"
        )

        # 评估类型
        evaluation_parser.add_argument(
            "--type",
            "-t",
            help="评估类型",
            choices=["basic", "comprehensive", "custom"],
            default="basic"
        )

        # 评估选项
        evaluation_parser.add_argument(
            "--k-values",
            "-k",
            help="K值列表（逗号分隔）",
            default="5,10,20"
        )

        evaluation_parser.add_argument(
            "--output",
            "-o",
            help="评估报告输出路径"
        )

        # 评估查询文件
        evaluation_parser.add_argument(
            "--queries",
            "-q",
            help="评估查询文件路径"
        )

        return evaluation_parser

    def _create_management_parser(self, subparsers: argparse._SubParsersAction):
        """创建管理命令解析器"""
        management_parser = subparsers.add_parser(
            "manage",
            help="管理系统"
        )

        # 管理类型
        management_parser.add_argument(
            "--type",
            "-t",
            help="管理类型",
            choices=["stats", "backup", "restore", "clear"],
            default="stats"
        )

        # 管理选项
        management_parser.add_argument(
            "--output",
            "-o",
            help="输出文件路径（备份/恢复）"
        )

        management_parser.add_argument(
            "--target-date",
            "-d",
            help="目标日期（清理/统计）"
        )

        return management_parser

    def _process_command(self, parsed_args: argparse.Namespace) -> int:
        """
        处理命令行命令

        Args:
            parsed_args: 解析后的参数

        Returns:
            退出码（0表示成功）
        """
        command = parsed_args.command

        try:
            if command == "ingest":
                return self.command_processors["ingestion"].process(parsed_args)
            elif command == "search":
                return self.command_processors["search"].process(parsed_args)
            elif command == "associate":
                return self.command_processors["association"].process(parsed_args)
            elif command == "evaluate":
                return self.command_processors["evaluation"].process(parsed_args)
            elif command == "manage":
                return self._process_management_command(parsed_args)
            else:
                print(f"未知命令: {command}", file=sys.stderr)
                return 1
        except Exception as e:
            if parsed_args.verbose:
                print(f"错误详情: {e}", file=sys.stderr)
            else:
                print(f"错误: {e}", file=sys.stderr)
            return 1

    def _process_management_command(self, parsed_args: argparse.Namespace) -> int:
        """
        处理管理命令

        Args:
            parsed_args: 解析后的参数

        Returns:
            退出码（0表示成功）
        """
        try:
            from ..workflow.management_commands import ManagementCommandProcessor

            processor = ManagementCommandProcessor()
            return processor.process(parsed_args)
        except Exception as e:
            print(f"管理错误: {e}", file=sys.stderr)
            return 1


def main():
    """主入口点"""
    cli = MemorySystemCLI()

    # 运行命令行界面
    exit_code = cli.run()

    # 退出程序
    sys.exit(exit_code)


if __name__ == "__main__":
    main()