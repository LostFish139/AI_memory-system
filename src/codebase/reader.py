# 代码读取与摘要模块
"""
提供文件的读取、摘要生成、批量读取等功能
"""

import os
import re
from typing import Dict, List, Optional, Tuple


class CodeReader:
    """代码文件读取器"""

    def __init__(self):
        """初始化代码读取器"""
        self._cache: Dict[str, List[str]] = {}

    # ------------------------------------------------------------------
    # 公开方法
    # ------------------------------------------------------------------

    def read_file(self, file_path: str, max_lines: int = 100) -> str:
        """
        读取文件指定行数

        如果文件行数超过 max_lines，则返回前 max_lines 行并附加提示。

        Args:
            file_path: 文件绝对路径
            max_lines: 最大读取行数

        Returns:
            文件内容文本
        """
        if not os.path.isfile(file_path):
            return f"# 错误：文件不存在 - {file_path}"

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
        except Exception as e:
            return f"# 错误：无法读取文件 - {e}"

        total_lines = len(lines)

        if total_lines <= max_lines:
            content = "".join(lines)
        else:
            content = "".join(lines[:max_lines])
            content += (
                f"\n# ... (文件共 {total_lines} 行，仅显示前 {max_lines} 行) ..."
            )

        return content

    def summarize_file(self, file_path: str) -> Dict[str, object]:
        """
        生成文件摘要

        包括：
        - 模块文档字符串
        - 类名列表（含行号）
        - 函数名列表（含行号）
        - 总行数统计
        - 导入模块列表

        Args:
            file_path: 文件绝对路径

        Returns:
            文件摘要字典
        """
        summary: Dict[str, object] = {
            "file_path": file_path,
            "file_name": os.path.basename(file_path),
            "total_lines": 0,
            "docstring": "",
            "classes": [],
            "functions": [],
            "imports": [],
        }

        if not os.path.isfile(file_path):
            summary["error"] = "文件不存在"
            return summary

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
                lines = content.splitlines()
        except Exception as e:
            summary["error"] = str(e)
            return summary

        summary["total_lines"] = len(lines)

        # 提取模块文档字符串
        doc_match = re.match(
            r'^\s*(?:\'\'\'|""")\s*([^\'"]*?)\s*(?:\'\'\'|""")',
            content,
            re.DOTALL,
        )
        if doc_match:
            summary["docstring"] = doc_match.group(1).strip()

        # 提取类定义（含行号）
        class_pattern = re.compile(r"^\s*class\s+(\w+)\s*[\(:]", re.MULTILINE)
        for match in class_pattern.finditer(content):
            line_num = content[: match.start()].count("\n") + 1
            summary["classes"].append(
                {"name": match.group(1), "line": line_num}
            )

        # 提取函数定义（含行号），区分顶层函数和类方法
        func_pattern = re.compile(
            r"^\s*(?:async\s+)?def\s+(\w+)\s*\(", re.MULTILINE
        )
        for match in func_pattern.finditer(content):
            line_num = content[: match.start()].count("\n") + 1
            line_text = lines[line_num - 1] if line_num <= len(lines) else ""
            indent = len(line_text) - len(line_text.lstrip())
            is_method = indent > 0

            summary["functions"].append(
                {
                    "name": match.group(1),
                    "line": line_num,
                    "is_method": is_method,
                }
            )

        # 提取 import 语句
        import_pattern = re.compile(
            r"^(?:import\s+(\S+)|from\s+(\S+)\s+import)", re.MULTILINE
        )
        for match in import_pattern.finditer(content):
            mod = match.group(1) or match.group(2)
            if mod:
                summary["imports"].append(mod)

        return summary

    def batch_read(
        self, file_paths: List[str], max_lines_per_file: int = 50
    ) -> Dict[str, str]:
        """
        批量读取多个文件

        Args:
            file_paths: 文件路径列表
            max_lines_per_file: 每个文件最大行数

        Returns:
            文件路径 → 文件内容的映射
        """
        result: Dict[str, str] = {}

        for file_path in file_paths:
            abs_path = file_path  # 已经是绝对路径
            content = self.read_file(abs_path, max_lines=max_lines_per_file)
            result[file_path] = content

        return result