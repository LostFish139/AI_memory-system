# 代码库上下文获取器模块
"""
根据用户问题定位相关代码模块、文件和函数，
并提供上下文扩展与压缩能力
"""

import os
import re
from typing import Dict, List, Optional, Set, Tuple

from .indexer import CodebaseIndexer
from .relationship import CallGraph
from .reader import CodeReader


class CodebaseContextRetriever:
    """代码库上下文获取器"""

    def __init__(self, indexer: CodebaseIndexer):
        """
        初始化上下文获取器

        Args:
            indexer: 已构建索引的 CodebaseIndexer 实例
        """
        self.indexer = indexer
        self.call_graph = CallGraph()
        self.reader = CodeReader()

        # 确保索引已构建
        self._ensure_index()

    # ------------------------------------------------------------------
    # 公开方法
    # ------------------------------------------------------------------

    def locate_task(self, question: str) -> List[str]:
        """
        根据用户问题定位相关模块/文件/函数

        策略：
        1. 将问题拆分为关键词
        2. 在符号表（函数名/类名）中精确匹配
        3. 在模块路径和文件名中模糊匹配
        4. 在模块摘要描述中搜索

        Args:
            question: 用户问题文本

        Returns:
            相关文件路径列表（相对于根目录）
        """
        keywords = self._extract_keywords(question)
        if not keywords:
            return []

        symbol_table = self.indexer.get_symbol_table()
        module_summaries = self.indexer.get_module_summary()
        related_files: Set[str] = set()

        # 1. 符号表精确匹配
        for func_name, files in symbol_table.get("functions", {}).items():
            if self._keyword_match(func_name, keywords):
                related_files.update(files)

        for class_name, files in symbol_table.get("classes", {}).items():
            if self._keyword_match(class_name, keywords):
                related_files.update(files)

        # 2. 模块路径/文件名模糊匹配
        for rel_path in module_summaries:
            path_parts = rel_path.replace("\\", "/").split("/")
            file_name = os.path.splitext(path_parts[-1])[0] if path_parts else ""
            for part in path_parts:
                for kw in keywords:
                    if kw.lower() in part.lower():
                        related_files.add(rel_path)
                        break
                if rel_path in related_files:
                    break
            # 文件名关键词匹配
            for kw in keywords:
                if kw.lower() in file_name.lower():
                    related_files.add(rel_path)

        # 3. 模块描述关键词匹配
        for rel_path, summary in module_summaries.items():
            desc = summary.get("description", "")
            for kw in keywords:
                if kw.lower() in desc.lower():
                    related_files.add(rel_path)
                    break

        # 4. 入口文件和测试文件补充
        for kw in keywords:
            if kw.lower() in ("入口", "启动", "main", "entry", "run"):
                related_files.update(self.indexer.get_entry_points())
            if kw.lower() in ("测试", "test", "单元测试"):
                related_files.update(self.indexer.get_test_files())
            if kw.lower() in ("配置", "config", "设置"):
                related_files.update(self.indexer.get_config_files())

        return sorted(related_files)

    def expand_context(
        self, file_paths: List[str], depth: int = 1
    ) -> Dict[str, str]:
        """
        扩展上下文

        围绕目标文件补充：
        - 调用方和被调用方代码
        - 相关测试文件
        - 相关配置文件

        Args:
            file_paths: 目标文件路径列表（相对于根目录）
            depth: 调用链扩展深度

        Returns:
            文件路径 → 文件内容的映射
        """
        context: Dict[str, str] = {}
        root = self.indexer.root_path

        # 1. 读取目标文件
        for rel_path in file_paths:
            abs_path = os.path.join(root, rel_path)
            if os.path.isfile(abs_path):
                content = self.reader.read_file(abs_path, max_lines=200)
                context[rel_path] = content

        # 2. 查找并读取调用方与被调用方
        if depth > 0:
            all_files = self.indexer._index.get("all_files", []) if self.indexer._index else []
            # 构建文件路的调用图（基于文件级导入）
            file_imports = self._build_file_import_map(all_files)
            related: Set[str] = set(file_paths)

            for _ in range(depth):
                new_related: Set[str] = set()
                for fp in related:
                    # 找到导入此文件的模块（调用方）
                    callers = file_imports.get("imported_by", {}).get(fp, [])
                    new_related.update(callers)
                    # 找到此文件导入的模块（被调用方）
                    callees = file_imports.get("imports", {}).get(fp, [])
                    new_related.update(callees)
                if not new_related:
                    break
                related.update(new_related)

            # 读取相关文件
            for rel_path in related:
                if rel_path in context:
                    continue
                abs_path = os.path.join(root, rel_path)
                if os.path.isfile(abs_path):
                    content = self.reader.read_file(abs_path, max_lines=100)
                    context[rel_path] = content

        # 3. 补充相关测试文件
        test_files = self.indexer.get_test_files()
        for rel_path in file_paths:
            base_name = os.path.splitext(os.path.basename(rel_path))[0]
            for tf in test_files:
                if base_name in tf:
                    abs_path = os.path.join(root, tf)
                    if os.path.isfile(abs_path) and tf not in context:
                        content = self.reader.read_file(abs_path, max_lines=80)
                        context[tf] = content

        return context

    def compress_context(
        self, content: str, max_tokens: int = 2000
    ) -> str:
        """
        压缩上下文内容

        策略：
        - 保留函数签名（def行）、类定义（class行）
        - 保留模块/函数/类的文档字符串
        - 保留关键注释（# TODO, # FIXME, # NOTE, # IMPORTANT）
        - 去除无关的空行和函数/方法代码体

        Args:
            content: 原始文本内容
            max_tokens: 最大 token 数（按字符数近似估算）

        Returns:
            压缩后的文本
        """
        # 近似估算：中英文混合场景 1 token ≈ 2 字符
        max_chars = max_tokens * 2

        lines = content.splitlines()
        output_lines: List[str] = []
        skip_body = False  # 是否处于需要跳过的函数体中
        body_indent = -1   # 函数体的缩进级别

        for i, line in enumerate(lines):
            stripped = line.rstrip()

            # 空行处理：保留结构性的空行（最多连续1个）
            if not stripped.strip():
                if output_lines and output_lines[-1] != "":
                    output_lines.append("")
                continue

            # 检查是否进入新定义
            is_def = bool(re.match(r"^\s*(?:async\s+)?def\s+\w+\s*\(", stripped))
            is_class = bool(re.match(r"^\s*class\s+\w+\s*[\(:]", stripped))

            if is_def or is_class:
                skip_body = False
                body_indent = -1
                output_lines.append(stripped)

                # 尝试保留紧随其后的文档字符串（'''或"""开头）
                doc_lines = self._extract_docstring(lines, i + 1)
                for dl in doc_lines:
                    output_lines.append(dl.rstrip())

                # 对于 def 行，开始跳过代码体；class 行后续的行另行处理
                if is_def:
                    # 计算定义行的缩进
                    indent = len(line) - len(line.lstrip())
                    body_indent = indent + 4  # 函数体缩进多一级
                    skip_body = True
                continue

            # 关键注释保留
            if re.search(r"#\s*(TODO|FIXME|NOTE|IMPORTANT|HACK|XXX)\b", stripped, re.IGNORECASE):
                output_lines.append(stripped)
                continue

            # 类中的方法定义和属性（变量赋值）
            if not skip_body:
                output_lines.append(stripped)

        compressed = "\n".join(output_lines)

        # 截断超出 max_tokens 的部分
        if len(compressed) > max_chars:
            compressed = compressed[:max_chars]
            # 在最近的换行处截断以保持完整行
            last_newline = compressed.rfind("\n", max_chars - 500, max_chars)
            if last_newline > 0:
                compressed = compressed[:last_newline]
            compressed += "\n# ... (上下文已被压缩) ..."

        return compressed

    def get_context_for_question(
        self, question: str, max_tokens: int = 3000
    ) -> str:
        """
        完整流程：定位 → 扩展 → 压缩 → 返回

        Args:
            question: 用户问题
            max_tokens: 返回内容的最大 token 数

        Returns:
            压缩后的上下文文本
        """
        # 1. 定位相关文件
        related_files = self.locate_task(question)
        if not related_files:
            return "未找到与问题相关的代码文件。"

        # 2. 扩展上下文
        expanded = self.expand_context(related_files, depth=1)

        # 3. 组装并压缩
        combined_parts = []
        for file_path, content in expanded.items():
            # 添加文件路径标记
            header = f"# === {file_path} ==="
            combined_parts.append(header)
            combined_parts.append(content)

        combined = "\n".join(combined_parts)

        return self.compress_context(combined, max_tokens=max_tokens)

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------

    def _ensure_index(self):
        """确保索引已构建"""
        if self.indexer._index is None:
            self.indexer.build_index()

    def _extract_keywords(self, question: str) -> List[str]:
        """
        从问题中提取关键词

        Args:
            question: 用户问题文本

        Returns:
            关键词列表
        """
        # 去除常见停用词
        stop_words = {
            "的", "了", "在", "是", "我", "有", "和", "就", "不", "人",
            "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去",
            "你", "会", "着", "没有", "看", "好", "自己", "这",
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "in", "on", "at", "to", "for", "of", "with", "by", "from",
            "how", "what", "why", "where", "when", "which", "who",
            "do", "does", "did", "will", "would", "could", "should",
            "can", "may", "might", "shall", "has", "have", "had",
            "it", "its", "that", "this", "these", "those",
            "请", "帮", "一下", "如何", "怎么", "什么", "哪个",
        }

        # 分词：中英文混合
        words = re.findall(r"[a-zA-Z_]\w*|[\u4e00-\u9fff]+", question)
        keywords = [w for w in words if w.lower() not in stop_words and len(w) >= 2]
        return keywords

    def _keyword_match(self, name: str, keywords: List[str]) -> bool:
        """
        检查名称是否匹配任意关键词

        Args:
            name: 函数名/类名
            keywords: 关键词列表

        Returns:
            是否匹配
        """
        name_lower = name.lower()
        for kw in keywords:
            if kw.lower() in name_lower:
                return True
        return False

    def _extract_docstring(self, lines: List[str], start_idx: int) -> List[str]:
        """
        尝试从指定行开始提取文档字符串

        Args:
            lines: 所有行
            start_idx: 起始索引

        Returns:
            文档字符串行列表
        """
        if start_idx >= len(lines):
            return []

        doc_lines = []
        first_line = lines[start_idx].strip()

        # 判断文档字符串起始
        match = re.match(r'^("""|\'\'\')', first_line)
        if not match:
            return []

        quote = match.group(1)
        doc_lines.append(first_line)

        # 如果第一行就结束了文档字符串
        if first_line.count(quote) >= 2 and len(first_line) > 3:
            return doc_lines

        # 继续读取直到找到结束符
        for i in range(start_idx + 1, len(lines)):
            line = lines[i].strip()
            doc_lines.append(line)
            if quote in line and not line.startswith(quote):
                break

        return doc_lines

    def _build_file_import_map(
        self, all_files: List[str]
    ) -> Dict[str, Dict[str, List[str]]]:
        """
        构建文件级导入关系图

        Args:
            all_files: 所有文件的绝对路径列表

        Returns:
            {"imports": {文件: [被导入的模块]}, "imported_by": {模块: [导入它的文件]}}
        """
        import_map: Dict[str, Set[str]] = {}  # 文件 → 它导入的模块集合
        root = self.indexer.root_path
        import_pattern = re.compile(
            r"^(?:import\s+(\S+)|from\s+(\S+)\s+import)", re.MULTILINE
        )

        for abs_path in all_files:
            rel_path = os.path.relpath(abs_path, root)
            try:
                with open(abs_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue

            imported_modules: Set[str] = set()
            for match in import_pattern.finditer(content):
                mod = match.group(1) or match.group(2)
                if mod and not mod.startswith("."):
                    imported_modules.add(mod.split(".")[0])  # 只取顶层模块名

            if imported_modules:
                import_map[rel_path] = imported_modules

        # 构建反向映射
        imported_by: Dict[str, Set[str]] = {}
        for file_path, modules in import_map.items():
            for mod in modules:
                imported_by.setdefault(mod, set()).add(file_path)

        # 将模块名解析为文件路径
        imports_result: Dict[str, List[str]] = {}
        imported_by_result: Dict[str, List[str]] = {}

        for file_path, modules in import_map.items():
            resolved = []
            for mod in modules:
                # 尝试将模块名映射为文件路径
                mod_path = mod.replace(".", "/")
                candidates = [
                    f for f in all_files
                    if (os.path.relpath(f, root).replace("\\", "/").endswith(f"{mod_path}.py") or
                        os.path.relpath(f, root).replace("\\", "/").endswith(f"{mod_path}/__init__.py"))
                ]
                if candidates:
                    resolved.append(os.path.relpath(candidates[0], root))
            if resolved:
                imports_result[file_path] = resolved

        for mod_name, files in imported_by.items():
            mod_path = mod_name.replace(".", "/")
            candidates = [
                os.path.relpath(f, root) for f in all_files
                if (os.path.relpath(f, root).replace("\\", "/").endswith(f"{mod_path}.py") or
                    os.path.relpath(f, root).replace("\\", "/").endswith(f"{mod_path}/__init__.py"))
            ]
            if candidates:
                mod_file = candidates[0]
                imported_by_result[mod_file] = sorted(files)

        return {"imports": imports_result, "imported_by": imported_by_result}