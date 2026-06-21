# 记忆增强生成 Agent 模块
"""
基于检索增强生成（RAG）的记忆问答 Agent
结合向量检索、关键词检索和 LLM 生成来回答记忆相关的问题
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import logging

from ..storage.vector_store import VectorStore, QueryResult
from ..storage.metadata_store import MetadataStore
from ..ingestion.embedder import BaseEmbedder as Embedder
from ..retrieval.hybrid_search import HybridSearcher, HybridSearchQuery
from ..retrieval.semantic_search import SemanticSearcher, SearchResult
from .client import BaseLLMClient, create_llm_client, LLMConfig
from .prompts import MEMORY_QA_PROMPT

logger = logging.getLogger(__name__)


@dataclass
class AgentAnswer:
    """Agent 回答数据类"""
    answer: str
    sources: List[Dict[str, Any]]
    context: str
    used_llm: bool = True
    intent: str = "recall"           # 新增：分析出的意图
    intent_confidence: float = 0.0    # 新增：意图置信度
    has_sufficient_context: bool = True  # 新增：是否有足够上下文
    summary: str = ""                 # 新增：记忆总结


class MemoryAgent:
    """
    记忆增强生成 Agent

    使用检索增强生成（RAG）范式：
    1. 通过混合检索找到相关记忆
    2. 将检索结果构建为上下文
    3. 调用 LLM 生成最终回答（可选）
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        metadata_store: MetadataStore,
        llm_client: Optional[BaseLLMClient] = None,
        llm_config: Optional[LLMConfig] = None,
    ):
        """
        初始化记忆 Agent

        Args:
            embedder: 嵌入器，用于将查询文本转为向量
            vector_store: 向量存储，用于语义检索
            metadata_store: 元数据存储，用于 BM25 检索
            llm_client: LLM 客户端（可选），如果不提供则只返回检索结果
            llm_config: LLM 配置（可选），用于在未提供 llm_client 时自动创建
        """
        self.embedder = embedder
        self.vector_store = vector_store
        self.metadata_store = metadata_store

        # 初始化混合检索器
        semantic_searcher = SemanticSearcher(
            vector_store=vector_store,
            metadata_store=metadata_store,
            embedder=embedder,
        )
        from ..retrieval.hybrid_search import BM25Searcher
        bm25_searcher = BM25Searcher(metadata_store=metadata_store)
        self.hybrid_searcher = HybridSearcher(
            semantic_searcher=semantic_searcher,
            bm25_searcher=bm25_searcher,
        )

        # 初始化 LLM 客户端
        self.llm_client = llm_client
        if llm_client is None and llm_config is not None:
            try:
                self.llm_client = create_llm_client(llm_config)
            except Exception as e:
                logger.warning(f"创建 LLM 客户端失败: {e}，将使用纯检索模式")
                self.llm_client = None

    def answer(
        self,
        query: str,
        top_k: int = 5,
        use_llm: bool = True,
        min_score: float = 0.0,
    ) -> AgentAnswer:
        """
        回答用户问题

        流程：
        1. 使用混合检索（向量 + BM25）找到相关记忆
        2. 将检索结果格式化为上下文文本
        3. 如果有 LLM 且 use_llm=True：构建结构化 prompt 调用 LLM 生成结构化回答
        4. 如果没有 LLM 或 use_llm=False：返回纯检索结果

        Args:
            query: 用户问题
            top_k: 检索返回的最相关结果数量
            use_llm: 是否使用 LLM 生成回答（如果为 False 则只返回检索结果）
            min_score: 最低相似度阈值

        Returns:
            AgentAnswer 对象，包含回答文本、来源信息、上下文和是否使用 LLM 的标记
        """
        # 1. 执行混合检索
        search_results = self._retrieve(query, top_k=top_k, min_score=min_score)

        # 2. 构建上下文
        context = self._build_context(search_results)

        # 3. 决定是否使用 LLM
        has_llm = self.llm_client is not None
        should_use_llm = has_llm and use_llm

        # 4. 提取来源信息
        sources = self._extract_sources(search_results)

        if should_use_llm:
            # 使用结构化 prompt
            from .prompts import STRUCTURED_RESPONSE_PROMPT
            prompt = STRUCTURED_RESPONSE_PROMPT.replace("{query}", query).replace("{context}", context)
            try:
                response = self.llm_client.generate([{"role": "user", "content": prompt}])
                import json
                # 去除可能的 markdown 代码块包裹
                clean = response.strip()
                if clean.startswith("```"):
                    clean = clean.split("\n", 1)[1] if "\n" in clean else clean
                if clean.endswith("```"):
                    clean = clean.rsplit("```", 1)[0]
                clean = clean.strip()
                parsed = json.loads(clean)
                answer_text = parsed.get("answer", self._format_retrieval_results(search_results))
                intent = parsed.get("intent", "recall")
                confidence = parsed.get("intent_confidence", 0.0)
                has_context = parsed.get("has_sufficient_context", True)
                summary = parsed.get("summary", "")
            except Exception as e:
                logger.warning(f"结构化响应解析失败: {e}")
                answer_text = self.llm_client.generate([
                    {"role": "user", "content": self._build_prompt(query, context)}
                ])
                intent = "recall"
                confidence = 0.0
                has_context = len(search_results) > 0
                summary = ""
        else:
            # 纯检索模式：将检索结果拼接为文本
            answer_text = self._format_retrieval_results(search_results)
            intent = "recall"
            confidence = 0.0
            has_context = len(search_results) > 0
            summary = ""

        return AgentAnswer(
            answer=answer_text, sources=sources, context=context,
            used_llm=should_use_llm, intent=intent,
            intent_confidence=confidence, has_sufficient_context=has_context,
            summary=summary,
        )

    def answer_with_sources(self, query: str, top_k: int = 5) -> str:
        """
        返回带来源标记的回答

        Args:
            query: 用户问题
            top_k: 检索返回的最相关结果数量

        Returns:
            包含来源标记的回答文本
        """
        agent_answer = self.answer(query, top_k=top_k, use_llm=True)

        # 构建带来源标记的回答
        parts = [agent_answer.answer]
        parts.append("\n\n---\n**来源**\n")

        for i, source in enumerate(agent_answer.sources, 1):
            title = source.get("title", "未命名")
            source_id = source.get("id", "未知")
            similarity = source.get("similarity", 0.0)
            parts.append(f"{i}. [{title}](ID: {source_id}) - 相似度: {similarity:.2f}")

        return "\n".join(parts)

    def _retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> List[SearchResult]:
        """
        执行混合检索

        Args:
            query: 查询文本
            top_k: 返回结果数量
            min_score: 最低分数阈值

        Returns:
            搜索结果列表
        """
        try:
            search_query = HybridSearchQuery(
                query_text=query,
                top_k=top_k,
                semantic_weight=0.7,
                keyword_weight=0.3,
                min_score=min_score,
                include_content=True,
                rerank=True,
            )
            return self.hybrid_searcher.search(search_query)
        except Exception as e:
            logger.error(f"混合检索失败: {e}")
            return []

    def _build_context(self, results: List[SearchResult]) -> str:
        """
        将检索结果格式化为上下文文本

        Args:
            results: 搜索结果列表

        Returns:
            格式化的上下文文本
        """
        if not results:
            return "未找到相关的记忆内容。"

        context_parts = []

        for i, result in enumerate(results, 1):
            # 处理空内容
            content = result.content or "(无详细内容)"
            title = result.title or "未命名"

            # 构建单条记忆的上下文
            context_parts.append(
                f"[来源 {i}] (ID: {result.id})\n"
                f"标题: {title}\n"
                f"内容: {content}\n"
            )

        return "\n".join(context_parts)

    def _build_prompt(self, query: str, context: str) -> str:
        """
        构建包含记忆上下文的 prompt

        Args:
            query: 用户问题
            context: 上下文文本

        Returns:
            构建好的 prompt
        """
        # 使用 .replace 代替 .format，避免 context 中的 { } 导致格式错误
        return MEMORY_QA_PROMPT.replace("{query}", query).replace("{context}", context)

    def _extract_sources(self, results: List[SearchResult]) -> List[Dict[str, Any]]:
        """
        从检索结果中提取来源信息

        Args:
            results: 搜索结果列表

        Returns:
            来源信息字典列表
        """
        sources = []
        for result in results:
            source = {
                "id": result.id,
                "content_id": result.content_id,
                "title": result.title,
                "similarity": result.similarity,
                "source": result.source,
                "tags": result.tags,
                "created_at": result.created_at,
            }
            sources.append(source)
        return sources

    def _format_retrieval_results(self, results: List[SearchResult]) -> str:
        """
        将检索结果格式化为纯文本回答（非 LLM 模式使用）

        Args:
            results: 搜索结果列表

        Returns:
            格式化的检索结果文本
        """
        if not results:
            return "未找到与您问题相关的记忆内容。"

        parts = ["找到以下相关记忆内容：\n"]

        for i, result in enumerate(results, 1):
            content = result.content or "(无详细内容)"
            parts.append(f"{i}. [{result.title}] (相似度: {result.similarity:.2f})")
            parts.append(f"   {content}\n")

        return "\n".join(parts)

    def summarize_memories(self, results: List[SearchResult]) -> str:
        """
        总结记忆内容（使用 LLM 或直接返回拼接结果）

        Args:
            results: 搜索结果列表

        Returns:
            总结文本
        """
        from .prompts import MEMORY_SUMMARIZE_PROMPT

        context = self._build_context(results)

        if self.llm_client:
            prompt = MEMORY_SUMMARIZE_PROMPT.replace("{content}", context)
            return self.llm_client.generate([
                {"role": "user", "content": prompt},
            ])
        else:
            # 没有 LLM 时直接截取前 200 字
            return context[:200] + ("..." if len(context) > 200 else "")

    def analyze_intent(self, query: str) -> Dict[str, Any]:
        """
        分析用户意图

        Args:
            query: 用户输入

        Returns:
            {"intent": str, "confidence": float, "reason": str}
            意图：store / recall / manage / other
        """
        from .prompts import INTENT_ANALYSIS_PROMPT
        import json

        if not self.llm_client:
            # 无 LLM 时使用简单的关键词匹配
            return self._keyword_intent_analysis(query)

        prompt = INTENT_ANALYSIS_PROMPT.replace("{query}", query)

        try:
            response = self.llm_client.generate([
                {"role": "user", "content": prompt},
            ])

            # 解析 JSON 响应
            # 尝试从响应中提取 JSON
            response_clean = response.strip()
            if response_clean.startswith("```"):
                # 移除 markdown 代码块标记
                lines = response_clean.split("\n")
                response_clean = "\n".join(
                    line for line in lines
                    if not line.startswith("```")
                )

            result = json.loads(response_clean)
            return {
                "intent": result.get("intent", "other"),
                "confidence": result.get("confidence", 0.0),
                "reason": result.get("reason", ""),
            }
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"意图分析 JSON 解析失败: {e}")
            return self._keyword_intent_analysis(query)

    def _keyword_intent_analysis(self, query: str) -> Dict[str, Any]:
        """
        使用关键词匹配进行意图分析（LLM 不可用时的后备方案）

        Args:
            query: 用户输入

        Returns:
            意图分析结果
        """
        query_lower = query.lower()

        # 存储关键词
        store_keywords = [
            "记住", "保存", "存储", "记录", "收藏", "添加", "创建",
            "remember", "save", "store", "record", "keep",
        ]

        # 回忆关键词
        recall_keywords = [
            "查找", "搜索", "查询", "回忆", "记得", "找到", "之前的",
            "search", "find", "recall", "remember", "look up", "query",
        ]

        # 管理关键词
        manage_keywords = [
            "删除", "更新", "修改", "整理", "清理", "重命名", "移动",
            "delete", "update", "modify", "organize", "clean", "rename",
        ]

        def count_matches(text: str, keywords: List[str]) -> int:
            """统计关键词匹配数量"""
            count = 0
            for keyword in keywords:
                if keyword in text:
                    count += 1
            return count

        store_count = count_matches(query_lower, store_keywords)
        recall_count = count_matches(query_lower, recall_keywords)
        manage_count = count_matches(query_lower, manage_keywords)

        max_count = max(store_count, recall_count, manage_count)

        if max_count == 0:
            return {"intent": "other", "confidence": 0.3, "reason": "未匹配到已知关键词"}

        if store_count >= recall_count and store_count >= manage_count:
            return {"intent": "store", "confidence": 0.6, "reason": f"匹配到 {store_count} 个存储关键词"}
        elif recall_count >= manage_count:
            return {"intent": "recall", "confidence": 0.6, "reason": f"匹配到 {recall_count} 个回忆关键词"}
        else:
            return {"intent": "manage", "confidence": 0.6, "reason": f"匹配到 {manage_count} 个管理关键词"}