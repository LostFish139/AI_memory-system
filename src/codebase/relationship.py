# 代码调用关系分析模块
"""
提供函数调用图的构建、调用方/被调用方查询、相关模块查找等功能
"""

import os
import re
from typing import Dict, List, Set, Optional, Tuple
from collections import defaultdict


class CallGraph:
    """函数调用图分析器"""

    def __init__(self):
        """初始化调用图"""
        self._call_graph: Dict[str, Set[str]] = defaultdict(set)   # 调用方 → 被调用方
        self._reverse_graph: Dict[str, Set[str]] = defaultdict(set)  # 被调用方 → 调用方
        self._built = False

    # ------------------------------------------------------------------
    # 公开方法
    # ------------------------------------------------------------------

    def build_call_graph(self, files: List[str]) -> Dict[str, Dict[str, List[str]]]:
        """
        构建函数调用图

        扫描指定文件的函数定义与调用关系，生成调用图。

        Args:
            files: 文件路径列表

        Returns:
            {
                "callers": {函数名: [调用此函数的函数列表]},
                "callees": {函数名: [此函数调用的函数列表]}
            }
        """
        self._call_graph.clear()
        self._reverse_graph.clear()

        # 1. 提取每个文件中的函数定义
        file_functions: Dict[str, List[str]] = {}

        for file_path in files:
            functions = self._extract_functions(file_path)
            if functions:
                file_functions[file_path] = functions

        # 2. 在每个文件中分析调用关系
        for file_path, funcs in file_functions.items():
            caller_funcs = self._analyze_calls_in_file(file_path, funcs)
            for caller, callees in caller_funcs.items():
                for callee in callees:
                    self._call_graph[caller].add(callee)
                    self._reverse_graph[callee].add(caller)

        self._built = True

        # 3. 整理输出格式
        callers_dict: Dict[str, List[str]] = {}
        callees_dict: Dict[str, List[str]] = {}

        all_funcs = set(self._call_graph.keys()) | set(self._reverse_graph.keys())

        for func in all_funcs:
            if self._reverse_graph[func]:
                callers_dict[func] = sorted(self._reverse_graph[func])
            if self._call_graph[func]:
                callees_dict[func] = sorted(self._call_graph[func])

        return {
            "callers": callers_dict,
            "callees": callees_dict,
        }

    def get_callers(self, func_name: str) -> List[str]:
        """
        获取调用指定函数的所有函数

        Args:
            func_name: 函数名

        Returns:
            调用方函数名列表
        """
        if not self._built:
            return []
        return sorted(self._reverse_graph.get(func_name, set()))

    def get_callees(self, func_name: str) -> List[str]:
        """
        获取指定函数调用的所有函数

        Args:
            func_name: 函数名

        Returns:
            被调用方函数名列表
        """
        if not self._built:
            return []
        return sorted(self._call_graph.get(func_name, set()))

    def find_related_modules(self, file_path: str) -> Dict[str, List[str]]:
        """
        查找与指定文件相关的模块

        基于文件级的导入关系查找：
        - 该文件导入的模块（被依赖）
        - 导入该文件的模块（依赖方）

        Args:
            file_path: 文件路径

        Returns:
            {"imports": [导入的模块路径], "imported_by": [被谁导入]}
        """
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception:
            return {"imports": [], "imported_by": []}

        # 提取导入语句
        import_pattern = re.compile(
            r"^(?:import\s+(\S+)|from\s+(\S+)\s+import)", re.MULTILINE
        )
        imports: List[str] = []
        for match in import_pattern.finditer(content):
            mod = match.group(1) or match.group(2)
            if mod and not mod.startswith("."):
                imports.append(mod)

        # 获取当前文件名（不含扩展名），用于反向查找
        file_name = os.path.splitext(os.path.basename(file_path))[0]

        # 在 reverse_graph 中查找依赖此文件模块的函数所在文件
        imported_by: Set[str] = set()
        for caller, callees in self._call_graph.items():
            if any(file_name in c for c in callees):
                imported_by.add(caller)

        return {
            "imports": list(set(imports)),
            "imported_by": sorted(imported_by),
        }

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _extract_functions(self, file_path: str) -> List[str]:
        """
        提取文件中的所有函数名（顶层函数）

        Args:
            file_path: 文件路径

        Returns:
            函数名列表
        """
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception:
            return []

        # 匹配顶层 def
        pattern = re.compile(r"^def\s+(\w+)\s*\(", re.MULTILINE)
        return pattern.findall(content)

    def _analyze_calls_in_file(
        self, file_path: str, functions: List[str]
    ) -> Dict[str, Set[str]]:
        """
        分析文件中函数的调用关系

        Args:
            file_path: 文件路径
            functions: 文件中的函数列表

        Returns:
            {调用方函数名: {被调用函数名集合}}
        """
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
        except Exception:
            return {}

        # 构建函数名 → 行号范围的映射
        func_ranges: List[Tuple[str, int, int]] = []
        func_pattern = re.compile(r"^(?:async\s+)?def\s+(\w+)\s*\(")

        for i, line in enumerate(lines):
            match = func_pattern.match(line)
            if match:
                func_name = match.group(1)
                # 函数体开始
                func_start = i
                func_end = self._find_func_end(lines, i + 1)
                func_ranges.append((func_name, func_start, func_end))

        if not func_ranges:
            return {}

        # 为每个函数分析其内部的调用
        result: Dict[str, Set[str]] = {}
        function_names_set = set(functions)

        for func_name, start, end in func_ranges:
            body_lines = lines[start:end]
            body = "".join(body_lines)
            # 在当前函数体内查找对其他函数的调用
            called = self._find_function_calls(body, function_names_set - {func_name})
            if called:
                result[func_name] = called

        return result

    def _find_func_end(self, lines: List[str], start: int) -> int:
        """
        查找函数体的结束行

        策略：从 start 开始，遇到缩进级别等于或小于函数定义缩进的行即结束。

        Args:
            lines: 所有行
            start: 函数体开始行索引

        Returns:
            结束行索引
        """
        if start >= len(lines):
            return start

        # 获取函数定义的缩进级别
        def_line = lines[start - 1] if start > 0 else ""
        base_indent = len(def_line) - len(def_line.lstrip())

        # 从 start 开始扫描
        # 先跳过可能的空行和注释行
        body_start = start
        while body_start < len(lines) and (
            not lines[body_start].strip() or
            lines[body_start].strip().startswith("#")
        ):
            body_start += 1

        if body_start >= len(lines):
            return len(lines)

        # 函数体第一行（实际代码行）的缩进
        first_body_indent = len(lines[body_start]) - len(lines[body_start].lstrip())

        for i in range(start, len(lines)):
            line = lines[i]
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(line) - len(line.lstrip())
            # 如果缩进小于等于函数定义的缩进，说明离开了函数体
            if indent <= base_indent and not line.strip().startswith(("def ", "class ")):
                return i
            # 遇到下一个 def/class 且缩进不大于函数定义（说明是模块级的新定义）
            if indent <= base_indent and (
                line.strip().startswith("def ") or line.strip().startswith("class ")
                or line.strip().startswith("async def ")
            ):
                return i

        return len(lines)

    def _find_function_calls(
        self, body: str, candidates: Set[str]
    ) -> Set[str]:
        """
        在函数体内查找对其他函数的调用

        Args:
            body: 函数体文本
            candidates: 候选函数名集合

        Returns:
            被调用的函数名集合
        """
        called: Set[str] = set()

        for func in candidates:
            # 匹配函数调用模式：func_name(
            # 需要排除 def func_name( 定义本身
            pattern = re.compile(
                r"(?<!def\s)(?<!\.)" + re.escape(func) + r"\s*\("
            )
            if pattern.search(body):
                called.add(func)

        return called