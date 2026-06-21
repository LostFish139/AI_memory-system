# 管理命令处理器模块
"""
处理系统管理命令
"""

import argparse
import sys
from typing import Dict, Any, List, Optional
from datetime import datetime
import shutil
import os

from ..storage.vector_store import VectorStoreFactory
from ..storage.metadata_store import MetadataStoreFactory


class ManagementCommandProcessor:
    """管理命令处理器"""

    def __init__(self):
        """初始化管理命令处理器"""
        pass

    def process(self, args: argparse.Namespace) -> int:
        """
        处理管理命令

        Args:
            args: 命令行参数

        Returns:
            退出码（0表示成功）
        """
        try:
            command_type = args.type

            if command_type == "stats":
                return self._show_stats(args)
            elif command_type == "backup":
                return self._backup(args)
            elif command_type == "restore":
                return self._restore(args)
            elif command_type == "clear":
                return self._clear(args)
            else:
                print(f"错误: 未知的管理类型: {command_type}", file=sys.stderr)
                return 1

        except Exception as e:
            print(f"管理错误: {e}", file=sys.stderr)
            if args.verbose:
                import traceback
                traceback.print_exc(file=sys.stderr)
            return 1

    def _show_stats(self, args: argparse.Namespace) -> int:
        """
        显示系统统计信息

        Args:
            args: 命令行参数

        Returns:
            退出码（0表示成功）
        """
        try:
            print("\n系统统计信息")
            print("=" * 80)

            # 获取向量存储统计
            data_dir = getattr(args, 'data_dir', './data')
            persist_directory = f"{data_dir}/vector_db"
            db_path = f"{data_dir}/metadata.db"

            vector_stats = self._get_vector_store_stats(persist_directory)
            metadata_stats = self._get_metadata_store_stats(db_path)

            print("向量存储:")
            for key, value in vector_stats.items():
                print(f"  {key}: {value}")

            print("\n元数据存储:")
            for key, value in metadata_stats.items():
                if key != 'error':
                    print(f"  {key}: {value}")

            # 计算总大小
            total_size = self._calculate_total_size(data_dir)
            print(f"\n数据目录总大小: {self._format_size(total_size)}")

            print("\n" + "=" * 80)
            return 0

        except Exception as e:
            print(f"获取统计信息错误: {e}", file=sys.stderr)
            return 1

    def _backup(self, args: argparse.Namespace) -> int:
        """
        备份系统数据

        Args:
            args: 命令行参数

        Returns:
            退出码（0表示成功）
        """
        try:
            data_dir = getattr(args, 'data_dir', './data')
            output_path = args.output or f"{data_dir}_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

            print(f"开始备份数据到: {output_path}")

            # 备份向量存储
            vector_dir = f"{data_dir}/vector_db"
            if os.path.exists(vector_dir):
                shutil.copytree(vector_dir, f"{output_path}/vector_db")
                print("  ✓ 向量存储备份完成")

            # 备份元数据存储
            metadata_file = f"{data_dir}/metadata.db"
            if os.path.exists(metadata_file):
                os.makedirs(output_path, exist_ok=True)
                shutil.copy2(metadata_file, f"{output_path}/metadata.db")
                print("  ✓ 元数据存储备份完成")

            # 备份配置文件
            config_file = f"{data_dir}/../config.yaml"
            if os.path.exists(config_file):
                shutil.copy2(config_file, f"{output_path}/config.yaml")
                print("  ✓ 配置文件备份完成")

            print(f"\n备份完成! 备份文件保存在: {output_path}")
            return 0

        except Exception as e:
            print(f"备份错误: {e}", file=sys.stderr)
            return 1

    def _restore(self, args: argparse.Namespace) -> int:
        """
        从备份恢复系统数据

        Args:
            args: 命令行参数

        Returns:
            退出码（0表示成功）
        """
        try:
            data_dir = getattr(args, 'data_dir', './data')
            backup_path = args.output

            if not backup_path or not os.path.exists(backup_path):
                print(f"错误: 备份路径不存在: {backup_path}", file=sys.stderr)
                return 1

            print(f"从 {backup_path} 恢复数据")

            # 确认恢复操作
            confirm = input("这将覆盖现有数据，确定要继续吗? (y/N): ")
            if confirm.lower() != 'y':
                print("恢复操作已取消")
                return 0

            # 恢复向量存储
            vector_backup = f"{backup_path}/vector_db"
            vector_target = f"{data_dir}/vector_db"
            if os.path.exists(vector_backup):
                if os.path.exists(vector_target):
                    shutil.rmtree(vector_target)
                shutil.copytree(vector_backup, vector_target)
                print("  ✓ 向量存储恢复完成")

            # 恢复元数据存储
            metadata_backup = f"{backup_path}/metadata.db"
            metadata_target = f"{data_dir}/metadata.db"
            if os.path.exists(metadata_backup):
                if os.path.exists(metadata_target):
                    os.remove(metadata_target)
                shutil.copy2(metadata_backup, metadata_target)
                print("  ✓ 元数据存储恢复完成")

            # 恢复配置文件
            config_backup = f"{backup_path}/config.yaml"
            config_target = f"{data_dir}/../config.yaml"
            if os.path.exists(config_backup):
                shutil.copy2(config_backup, config_target)
                print("  ✓ 配置文件恢复完成")

            print(f"\n恢复完成! 系统已恢复到备份状态")
            return 0

        except Exception as e:
            print(f"恢复错误: {e}", file=sys.stderr)
            return 1

    def _clear(self, args: argparse.Namespace) -> int:
        """
        清空系统数据

        Args:
            args: 命令行参数

        Returns:
            退出码（0表示成功）
        """
        try:
            data_dir = getattr(args, 'data_dir', './data')

            print("清空系统数据")

            # 确认清空操作
            confirm = input("这将删除所有数据，确定要继续吗? (y/N): ")
            if confirm.lower() != 'y':
                print("清空操作已取消")
                return 0

            # 清空向量存储
            vector_dir = f"{data_dir}/vector_db"
            if os.path.exists(vector_dir):
                shutil.rmtree(vector_dir)
                os.makedirs(vector_dir, exist_ok=True)
                print("  ✓ 向量存储已清空")

            # 清空元数据存储
            metadata_file = f"{data_dir}/metadata.db"
            if os.path.exists(metadata_file):
                os.remove(metadata_file)
                # 重新创建数据库
                metadata_store = MetadataStoreFactory.create_metadata_store(
                    store_type="sqlite",
                    db_path=metadata_file
                )
                del metadata_store
                print("  ✓ 元数据存储已清空")

            print(f"\n所有数据已清空!")
            return 0

        except Exception as e:
            print(f"清空错误: {e}", file=sys.stderr)
            return 1

    def _get_vector_store_stats(self, persist_directory: str) -> Dict[str, Any]:
        """
        获取向量存储统计信息

        Args:
            persist_directory: 持久化目录

        Returns:
            统计信息字典
        """
        try:
            vector_store = VectorStoreFactory.create_vector_store(
                store_type="chroma",
                persist_directory=persist_directory,
                collection_name="memory_collection"
            )
            return vector_store.get_collection_stats()
        except Exception as e:
            return {'error': str(e)}

    def _get_metadata_store_stats(self, db_path: str) -> Dict[str, Any]:
        """
        获取元数据存储统计信息

        Args:
            db_path: 数据库路径

        Returns:
            统计信息字典
        """
        try:
            metadata_store = MetadataStoreFactory.create_metadata_store(
                store_type="sqlite",
                db_path=db_path
            )
            return metadata_store.get_stats()
        except Exception as e:
            return {'error': str(e)}

    def _calculate_total_size(self, directory: str) -> int:
        """
        计算目录总大小

        Args:
            directory: 目录路径

        Returns:
            总大小（字节）
        """
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(directory):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
        return total_size

    def _format_size(self, size_in_bytes: int) -> str:
        """
        格式化文件大小

        Args:
            size_in_bytes: 字节大小

        Returns:
            格式化字符串
        """
        if size_in_bytes == 0:
            return "0 B"

        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if size_in_bytes < 1024:
                return f"{size_in_bytes:.2f} {unit}"
            size_in_bytes /= 1024

        return f"{size_in_bytes:.2f} PB"