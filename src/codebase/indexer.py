# 代码库索引器模块
"""
提供代码库扫描、文件树构建、符号提取、入口/配置/测试文件识别等功能
"""

import os
import re
from typing import Dict, List, Optional, Set, Tuple, Any


class CodebaseIndexer:
    """代码库索引器，负责扫描与分析代码库结构"""

    # 需要忽略的目录名
    IGNORED_DIRS: Set[str] = {
        ".venv", "venv", "env", ".env",
        "node_modules",
        "__pycache__",
        ".git", ".svn", ".hg",
        ".idea", ".vscode",
        "dist", "build", "*.egg-info",
    }

    # 配置文件扩展名
    CONFIG_EXTENSIONS: Set[str] = {
        ".yaml", ".yml", ".json", ".toml", ".env", ".ini", ".cfg",
    }

    def __init__(self, root_path: str):
        """
        初始化索引器

        Args:
            root_path: 代码库根目录路径
        """
        self.root_path = os.path.abspath(root_path)
        self._index: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # 公开方法
    # ------------------------------------------------------------------

    def build_index(self) -> Dict[str, Any]:
        """
        构建代码库索引

        扫描代码库，生成：
        - 文件树结构
        - 符号表（函数/类 → 文件路径）
        - 模块摘要（职责、关键函数、依赖）
        - 入口文件列表
        - 配置文件列表
        - 测试文件列表

        Returns:
            包含全部索引信息的字典
        """
        index: Dict[str, Any] = {}

        # 1. 扫描目录构建文件树与文件列表
        file_tree, all_files = self._scan_directory(self.root_path, max_depth=10)

        # 2. 提取所有文件的符号信息
        symbol_table: Dict[str, List[str]] = {"functions": {}, "classes": {}}
        module_summaries: Dict[str, Dict[str, Any]] = {}

        for file_path in all_files:
            symbols = self._extract_symbols(file_path)
            if symbols["functions"] or symbols["classes"]:
                rel_path = os.path.relpath(file_path, self.root_path)
                # 记录函数符号
                for func_name in symbols["functions"]:
                    symbol_table["functions"].setdefault(func_name, []).append(rel_path)
                # 记录类符号
                for class_name in symbols["classes"]:
                    symbol_table["classes"].setdefault(class_name, []).append(rel_path)
                # 生成模块摘要
                module_summaries[rel_path] = self._summarize_module(file_path, symbols)

        # 3. 识别入口文件
        entry_points = self._identify_entry_points(all_files)

        # 4. 识别配置文件
        config_files = self._identify_config_files(all_files)

        # 5. 识别测试文件
        test_files = self._identify_test_files(all_files)

        # 组合索引
        index["file_tree"] = file_tree
        index["all_files"] = all_files
        index["symbol_table"] = symbol_table
        index["module_summaries"] = module_summaries
        index["entry_points"] = entry_points
        index["config_files"] = config_files
        index["test_files"] = test_files

        self._index = index
        return index

    def get_file_tree(self) -> Dict[str, Any]:
        """
        返回文件树结构

        Returns:
            嵌套字典表示的文件树
        """
        if self._index is None:
            self.build_index()
        return self._index["file_tree"]

    def get_module_summary(self) -> Dict[str, Dict[str, Any]]:
        """
        返回模块摘要

        每个模块包含：职责描述、关键函数列表、导入依赖

        Returns:
            模块路径 → 摘要信息的映射
        """
        if self._index is None:
            self.build_index()
        return self._index["module_summaries"]

    def get_symbol_table(self) -> Dict[str, Dict[str, List[str]]]:
        """
        返回符号表

        Returns:
            {"functions": {函数名: [文件路径]}, "classes": {类名: [文件路径]}}
        """
        if self._index is None:
            self.build_index()
        return self._index["symbol_table"]

    def get_entry_points(self) -> List[str]:
        """返回入口文件列表"""
        if self._index is None:
            self.build_index()
        return self._index["entry_points"]

    def get_config_files(self) -> List[str]:
        """返回配置文件列表"""
        if self._index is None:
            self.build_index()
        return self._index["config_files"]

    def get_test_files(self) -> List[str]:
        """返回测试文件列表"""
        if self._index is None:
            self.build_index()
        return self._index["test_files"]

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _scan_directory(
        self, path: str, max_depth: int = 10, current_depth: int = 0
    ) -> Tuple[Dict[str, Any], List[str]]:
        """
        递归扫描目录，构建文件树

        Args:
            path: 当前扫描路径
            max_depth: 最大递归深度
            current_depth: 当前深度

        Returns:
            (文件树字典, 所有Python文件路径列表)
        """
        tree: Dict[str, Any] = {}
        all_files: List[str] = []

        if current_depth > max_depth:
            return tree, all_files

        try:
            entries = sorted(os.listdir(path))
        except PermissionError:
            return tree, all_files

        for entry in entries:
            full_path = os.path.join(path, entry)

            # 跳过忽略目录
            if entry in self.IGNORED_DIRS:
                continue
            # 跳过隐藏目录/文件
            if entry.startswith(".") and entry != ".":
                continue

            if os.path.isdir(full_path):
                sub_tree, sub_files = self._scan_directory(
                    full_path, max_depth, current_depth + 1
                )
                if sub_tree or sub_files:
                    tree[entry] = sub_tree
                all_files.extend(sub_files)
            elif os.path.isfile(full_path) and entry.endswith(".py"):
                tree[entry] = None  # 叶子节点标记
                all_files.append(full_path)

        return tree, all_files

    def _extract_symbols(self, file_path: str) -> Dict[str, List[str]]:
        """
        从Python文件中提取函数和类定义

        Args:
            file_path: 文件路径

        Returns:
            {"functions": [函数名], "classes": [类名]}
        """
        symbols: Dict[str, List[str]] = {"functions": [], "classes": []}

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception:
            return symbols

        # 提取类定义（匹配 class ClassName: 或 class ClassName(Parent):）
        class_pattern = re.compile(r"^\s*class\s+(\w+)\s*[\(:]", re.MULTILINE)
        symbols["classes"] = class_pattern.findall(content)

        # 提取函数定义（匹配 def func_name(）
        # 跳过类内部方法（以空格/制表符开头的行为类方法）
        func_pattern = re.compile(r"^def\s+(\w+)\s*\(", re.MULTILINE)
        symbols["functions"] = func_pattern.findall(content)

        return symbols

    def _identify_entry_points(self, files: List[str]) -> List[str]:
        """
        识别入口文件

        判断标准：
        - 包含 if __name__ == "__main__"
        - 包含 def main() 顶层函数

        Args:
            files: 文件路径列表

        Returns:
            入口文件路径列表（相对于根目录）
        """
        entry_files = []

        main_block_pattern = re.compile(
            r'if\s+__name__\s*==\s*["\']__main__["\']\s*:'
        )
        main_func_pattern = re.compile(r"^def\s+main\s*\(", re.MULTILINE)

        for file_path in files:
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue

            if main_block_pattern.search(content) or main_func_pattern.search(content):
                rel_path = os.path.relpath(file_path, self.root_path)
                entry_files.append(rel_path)

        return entry_files

    def _identify_config_files(self, files: List[str]) -> List[str]:
        """
        识别配置文件

        匹配扩展名：.yaml .yml .json .toml .env .ini .cfg

        Args:
            files: 文件路径列表

        Returns:
            配置文件路径列表（相对于根目录）
        """
        config_files = []

        for file_path in files:
            ext = os.path.splitext(file_path)[1].lower()
            if ext in self.CONFIG_EXTENSIONS:
                rel_path = os.path.relpath(file_path, self.root_path)
                config_files.append(rel_path)

        return config_files

    def _identify_test_files(self, files: List[str]) -> List[str]:
        """
        识别测试文件

        判断标准：
        - 文件名以 test_ 开头
        - 文件名以 _test.py 结尾
        - 位于 tests/ 目录下

        Args:
            files: 文件路径列表

        Returns:
            测试文件路径列表（相对于根目录）
        """
        test_files = []

        for file_path in files:
            rel_path = os.path.relpath(file_path, self.root_path)
            parts = rel_path.replace("\\", "/").split("/")
            file_name = parts[-1] if parts else ""

            # 检查文件名模式
            if file_name.startswith("test_") or file_name.endswith("_test.py"):
                test_files.append(rel_path)
                continue

            # 检查是否在 tests/ 目录下
            if "tests" in parts[:-1]:
                test_files.append(rel_path)

        return test_files

    def _summarize_module(
        self, file_path: str, symbols: Dict[str, List[str]]
    ) -> Dict[str, Any]:
        """
        生成单个模块的摘要信息

        Args:
            file_path: 文件路径
            symbols: 该文件中的符号信息

        Returns:
            模块摘要字典
        """
        summary: Dict[str, Any] = {
            "file_path": os.path.relpath(file_path, self.root_path),
            "functions": symbols["functions"],
            "classes": symbols["classes"],
            "imports": [],
            "description": "",
        }

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception:
            return summary

        # 提取 import 语句（import xxx / from xxx import yyy）
        import_pattern = re.compile(
            r"^(?:import\s+(\S+)|from\s+(\S+)\s+import)", re.MULTILINE
        )
        imports = []
        for match in import_pattern.finditer(content):
            module = match.group(1) or match.group(2)
            # 只记录本地模块导入
            if module and not module.startswith("."):
                imports.append(module)
        summary["imports"] = list(set(imports))

        # 提取模块级文档字符串作为描述
        doc_match = re.match(r'^\s*(?:\'\'\'|""")\s*([^\'"]+)', content)
        if doc_match:
            summary["description"] = doc_match.group(1).strip()

        return summary