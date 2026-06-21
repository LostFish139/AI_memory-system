# 评估命令处理器模块
"""
处理系统评估的命令
"""

import argparse
import sys
from typing import Dict, Any, List, Optional
from datetime import datetime
import json

from ..evaluation.metrics import MetricsFactory, EvaluationQuery


class EvaluationCommandProcessor:
    """评估命令处理器"""

    def __init__(self):
        """初始化评估命令处理器"""
        pass

    def process(self, args: argparse.Namespace) -> int:
        """
        处理评估命令

        Args:
            args: 命令行参数

        Returns:
            退出码（0表示成功）
        """
        try:
            # 1. 创建指标计算器
            k_values = self._parse_k_values(args)
            calculator = MetricsFactory.create_metrics_calculator(k_values)

            # 2. 加载评估查询
            queries = self._load_evaluation_queries(args)
            if not queries:
                print("错误: 没有找到评估查询", file=sys.stderr)
                return 1

            # 3. 执行评估
            if args.type == "basic":
                results = self._run_basic_evaluation(calculator, queries)
            elif args.type == "comprehensive":
                results = self._run_comprehensive_evaluation(calculator, queries)
            else:  # custom
                results = self._run_custom_evaluation(calculator, queries, args)

            # 4. 输出结果
            self._output_results(args, results)

            # 5. 保存报告（如果需要）
            if args.output:
                self._save_report(args, results)

            return 0

        except Exception as e:
            print(f"评估错误: {e}", file=sys.stderr)
            if args.verbose:
                import traceback
                traceback.print_exc(file=sys.stderr)
            return 1

    def _parse_k_values(self, args: argparse.Namespace) -> List[int]:
        """
        解析K值列表

        Args:
            args: 命令行参数

        Returns:
            K值列表
        """
        try:
            if hasattr(args, 'k_values') and args.k_values:
                return [int(k.strip()) for k in args.k_values.split(',')]
            return [5, 10, 20]
        except:
            return [5, 10, 20]

    def _load_evaluation_queries(self, args: argparse.Namespace) -> List[EvaluationQuery]:
        """
        加载评估查询

        Args:
            args: 命令行参数

        Returns:
            评估查询列表
        """
        queries = []

        # 从文件加载
        if hasattr(args, 'queries') and args.queries:
            try:
                with open(args.queries, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for query_data in data:
                        query = EvaluationQuery(
                            query_id=query_data['query_id'],
                            query_text=query_data['query_text'],
                            relevant_items=set(query_data.get('relevant_items', [])),
                            retrieved_items=query_data.get('retrieved_items', [])
                        )
                        queries.append(query)
            except Exception as e:
                print(f"加载查询文件错误: {e}", file=sys.stderr)
                return []

        # 如果没有文件，尝试生成示例查询
        if not queries:
            queries = self._generate_sample_queries()

        return queries

    def _generate_sample_queries(self) -> List[EvaluationQuery]:
        """
        生成示例评估查询

        Returns:
            评估查询列表
        """
        print("警告: 使用示例评估查询", file=sys.stderr)

        # 创建一些示例查询
        queries = [
            EvaluationQuery(
                query_id="sample_001",
                query_text="机器学习基础概念",
                relevant_items={"item_001", "item_002", "item_003"},
                retrieved_items=["item_001", "item_005", "item_002", "item_008", "item_003"]
            ),
            EvaluationQuery(
                query_id="sample_002",
                query_text="深度学习框架比较",
                relevant_items={"item_004", "item_005", "item_006"},
                retrieved_items=["item_005", "item_004", "item_007", "item_006", "item_009"]
            ),
            EvaluationQuery(
                query_id="sample_003",
                query_text="自然语言处理应用",
                relevant_items={"item_007", "item_008", "item_009"},
                retrieved_items=["item_008", "item_007", "item_010", "item_011", "item_009"]
            )
        ]

        return queries

    def _run_basic_evaluation(self,
                             calculator,
                             queries: List[EvaluationQuery]) -> Dict[str, Any]:
        """
        运行基础评估

        Args:
            calculator: 指标计算器
            queries: 评估查询列表

        Returns:
            评估结果
        """
        print(f"运行基础评估 ({len(queries)} 个查询)...")

        # 计算批量指标
        aggregate_metrics = calculator.evaluate_batch(queries)

        # 计算不同K值的指标
        k_metrics = {}
        for k in calculator.k_values:
            k_metrics.update(calculator.evaluate_at_k(queries, k))

        return {
            'type': 'basic',
            'aggregate_metrics': aggregate_metrics,
            'k_metrics': k_metrics,
            'queries': queries
        }

    def _run_comprehensive_evaluation(self,
                                     calculator,
                                     queries: List[EvaluationQuery]) -> Dict[str, Any]:
        """
        运行综合评估

        Args:
            calculator: 指标计算器
            queries: 评估查询列表

        Returns:
            评估结果
        """
        print(f"运行综合评估 ({len(queries)} 个查询)...")

        # 运行基础评估
        basic_results = self._run_basic_evaluation(calculator, queries)

        # 评估每个查询的详细指标
        detailed_metrics = {}
        for query in queries:
            detailed_metrics[query.query_id] = calculator.evaluate(query)

        basic_results['detailed_metrics'] = detailed_metrics
        basic_results['type'] = 'comprehensive'

        return basic_results

    def _run_custom_evaluation(self,
                              calculator,
                              queries: List[EvaluationQuery],
                              args: argparse.Namespace) -> Dict[str, Any]:
        """
        运行自定义评估

        Args:
            calculator: 指标计算器
            queries: 评估查询列表
            args: 命令行参数

        Returns:
            评估结果
        """
        print(f"运行自定义评估 ({len(queries)} 个查询)...")

        # 这里可以根据自定义参数调整评估逻辑
        # 目前暂时使用综合评估
        return self._run_comprehensive_evaluation(calculator, queries)

    def _output_results(self, args: argparse.Namespace, results: Dict[str, Any]):
        """
        输出评估结果

        Args:
            args: 命令行参数
            results: 评估结果
        """
        if not results:
            return

        print("\n评估结果")
        print("=" * 80)

        # 输出聚合指标
        aggregate = results.get('aggregate_metrics')
        if aggregate:
            print(f"查询数量: {aggregate.query_count}")
            print(f"平均召回率: {aggregate.mean_recall:.4f}")
            print(f"平均精确率: {aggregate.mean_precision:.4f}")
            print(f"平均F1分数: {aggregate.mean_f1_score:.4f}")
            print(f"平均MRR: {aggregate.mean_mrr:.4f}")
            print(f"平均NDCG: {aggregate.mean_ndcg:.4f}")
            print(f"平均MAP: {aggregate.mean_map:.4f}")
            print(f"平均Hit Rate: {aggregate.mean_hit_rate:.4f}")

        # 输出不同K值的指标
        k_metrics = results.get('k_metrics', {})
        if k_metrics:
            print("\n不同K值的指标:")
            for key, value in k_metrics.items():
                print(f"  {key}: {value:.4f}")

        # 输出详细指标（如果是综合评估）
        detailed_metrics = results.get('detailed_metrics', {})
        if detailed_metrics and args.verbose:
            print("\n详细查询指标:")
            for query_id, metrics in detailed_metrics.items():
                print(f"\n  查询 {query_id}:")
                print(f"    召回率: {metrics.recall:.4f}")
                print(f"    精确率: {metrics.precision:.4f}")
                print(f"    F1分数: {metrics.f1_score:.4f}")
                print(f"    MRR: {metrics.mrr:.4f}")
                print(f"    NDCG: {metrics.ndcg:.4f}")

        print("\n" + "=" * 80)

    def _save_report(self, args: argparse.Namespace, results: Dict[str, Any]):
        """
        保存评估报告

        Args:
            args: 命令行参数
            results: 评估结果
        """
        try:
            import json

            output_data = {
                'evaluation_type': results.get('type', 'unknown'),
                'timestamp': datetime.now().isoformat(),
                'aggregate_metrics': {
                    'query_count': results['aggregate_metrics'].query_count,
                    'mean_recall': results['aggregate_metrics'].mean_recall,
                    'mean_precision': results['aggregate_metrics'].mean_precision,
                    'mean_f1_score': results['aggregate_metrics'].mean_f1_score,
                    'mean_mrr': results['aggregate_metrics'].mean_mrr,
                    'mean_ndcg': results['aggregate_metrics'].mean_ndcg,
                    'mean_map': results['aggregate_metrics'].mean_map,
                    'mean_hit_rate': results['aggregate_metrics'].mean_hit_rate
                } if results.get('aggregate_metrics') else {},
                'k_metrics': results.get('k_metrics', {})
            }

            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)

            print(f"\n评估报告已保存到: {args.output}")

        except Exception as e:
            print(f"保存评估报告错误: {e}", file=sys.stderr)