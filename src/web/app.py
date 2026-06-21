
"""
AI 记忆系统 - Web 应用后端
提供 REST API 和对话式交互界面
"""

import os
import sys

# 在任何库加载前设置离线模式，避免 HuggingFace 连接超时
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

import uuid
import json
import yaml
import asyncio
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# 确保项目根目录在 sys.path 中
# __file__ = src/web/app.py，需要往上两级才是项目根目录
# 但 python -m 方式运行时 __file__ 可能是相对路径，需要额外处理
_current_file = os.path.abspath(__file__)
ROOT_DIR = os.path.dirname(os.path.dirname(_current_file))
# 如果 ROOT_DIR 仍然指向 src 目录，再往上一级
if os.path.basename(ROOT_DIR) == "src":
    ROOT_DIR = os.path.dirname(ROOT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.ingestion.parsers import ParserFactory
from src.ingestion.chunker import ChunkerFactory
from src.ingestion.embedder import EmbedderFactory, EmbeddingConfig, create_embedder_from_config
from src.storage.vector_store import VectorStore, VectorStoreFactory, VectorRecord
from src.storage.metadata_store import MetadataStoreFactory, MetadataRecord
from src.retrieval.semantic_search import SemanticSearchFactory
from src.retrieval.hybrid_search import HybridSearchFactory
from src.retrieval.reranker import RerankerFactory
from src.association.graph_builder import KnowledgeGraphFactory

from src.llm.client import LLMConfig, create_llm_client, DeepSeekClient
from src.llm.memory_agent import MemoryAgent
from src.codebase.indexer import CodebaseIndexer
from src.codebase.context import CodebaseContextRetriever


logger = logging.getLogger(__name__)


# ============================================================
# 配置加载
# ============================================================
def load_config(config_path: str = None) -> dict:
    """加载配置文件，优先使用 config.local.yaml（本地覆盖），回退到 config.yaml"""
    if config_path is None:
        # 优先加载 config.local.yaml（本地覆盖配置，不应提交到版本控制）
        local_config_path = os.path.join(ROOT_DIR, "config.local.yaml")
        default_config_path = os.path.join(ROOT_DIR, "config.yaml")
        if os.path.exists(local_config_path):
            config_path = local_config_path
            print(f"[Config] 使用本地配置: {config_path}")
        else:
            config_path = default_config_path
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


CONFIG = load_config()
DATA_DIR = os.path.join(ROOT_DIR, CONFIG.get("system", {}).get("data_dir", "./data"))
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(os.path.join(ROOT_DIR, "logs"), exist_ok=True)
os.makedirs(os.path.join(ROOT_DIR, "backups"), exist_ok=True)


# ============================================================
# 核心服务类
# ============================================================
class MemoryService:
    """记忆系统核心服务，封装所有业务逻辑"""

    def __init__(self):
        self.config = CONFIG
        self.embedder = None
        self.vector_store = None
        self.metadata_store = None
        self.llm_client = None
        self.memory_agent = None
        self.codebase_indexer = None
        self.codebase_context = None
        self._initialized = False
        self._init_error = None

    def initialize(self):
        """初始化所有组件"""
        if self._initialized:
            return True
        try:
            # 初始化嵌入器
            embedder_cfg = self.config.get("ingestion", {}).get("embedder", {})
            provider = embedder_cfg.get("provider", "sentence-transformers")

            if provider == "openai":
                api_key = os.environ.get("OPENAI_API_KEY", embedder_cfg.get("openai", {}).get("api_key", ""))
                if api_key.startswith("${"):
                    api_key = ""
                emb_config = EmbeddingConfig(
                    provider="openai",
                    openai_api_key=api_key,
                    openai_model=embedder_cfg.get("openai", {}).get("model", "text-embedding-3-small"),
                    dimension=embedder_cfg.get("openai", {}).get("dimension", 1536),
                )
            else:
                model_name = embedder_cfg.get("model", "all-MiniLM-L6-v2")
                # 如果是相对路径（如 ./models/xxx），解析为基于项目根目录的绝对路径
                if model_name.startswith("./") or model_name.startswith(".\\"):
                    model_name = os.path.normpath(os.path.join(ROOT_DIR, model_name))
                print(f"[MemoryService] 加载嵌入模型: {model_name}")
                emb_config = EmbeddingConfig(
                    provider="sentence-transformers",
                    model=model_name,
                    dimension=embedder_cfg.get("dimension", 384),
                    batch_size=embedder_cfg.get("batch_size", 32),
                    normalize=embedder_cfg.get("normalize", True),
                )

            self.embedder = EmbedderFactory.create_embedder(emb_config)

            # 初始化向量存储
            vector_cfg = self.config.get("storage", {}).get("vector_store", {})
            persist_dir = os.path.join(ROOT_DIR, vector_cfg.get("path", "./data/vectors"))
            self.vector_store = VectorStore(
                persist_directory=persist_dir,
                collection_name=vector_cfg.get("collection_name", "memory_vectors"),
            )

            # 初始化元数据存储
            meta_cfg = self.config.get("storage", {}).get("metadata_store", {})
            db_path = os.path.join(ROOT_DIR, meta_cfg.get("path", "./data/metadata.db"))
            self.metadata_store = MetadataStoreFactory.create_metadata_store(
                store_type="sqlite",
                db_path=db_path,
            )

            # 初始化 LLM 客户端（如果启用）
            llm_cfg = self.config.get("llm", {})
            if llm_cfg.get("enabled", False):
                try:
                    api_key = llm_cfg.get("api_key", "")
                    if api_key.startswith("${"):
                        env_var = api_key.strip("${}")
                        api_key = os.environ.get(env_var, "")
                    llm_config = LLMConfig(
                        api_key=api_key,
                        base_url=llm_cfg.get("base_url", "https://api.deepseek.com"),
                        model=llm_cfg.get("model", "deepseek-chat"),
                        temperature=llm_cfg.get("temperature", 0.7),
                        max_tokens=llm_cfg.get("max_tokens", 2048),
                    )
                    self.llm_client = create_llm_client(llm_config)
                    self.memory_agent = MemoryAgent(
                        embedder=self.embedder,
                        vector_store=self.vector_store,
                        metadata_store=self.metadata_store,
                        llm_client=self.llm_client,
                    )
                    print(f"[MemoryService] LLM 初始化成功: {llm_cfg.get('provider','deepseek')}")
                except Exception as e:
                    print(f"[MemoryService] LLM 初始化失败: {e}")

            # 初始化 CodebaseIndexer 和 CodebaseContextRetriever
            try:
                codebase_cfg = self.config.get("codebase", {})
                root_path = codebase_cfg.get("root_path", "./src")
                if root_path.startswith("./") or root_path.startswith(".\\"):
                    root_path = os.path.normpath(os.path.join(ROOT_DIR, root_path))
                self.codebase_indexer = CodebaseIndexer(root_path=root_path)
                self.codebase_context = CodebaseContextRetriever(
                    indexer=self.codebase_indexer,
                )
                print(f"[MemoryService] Codebase 初始化成功")
            except Exception as e:
                print(f"[MemoryService] Codebase 初始化失败: {e}")

            self._initialized = True
            print("[MemoryService] 初始化成功")
            return True
        except Exception as e:
            self._init_error = str(e)
            print(f"[MemoryService] 初始化失败: {e}")
            return False

    def _create_optimized_chunks(self, content: str, title: str, tags: List[str]) -> list:
        """多粒度智能分块：整篇/段落/句子/双句窗口/段落n-gram/标题增强"""
        from src.ingestion.chunker import Chunk
        import re

        chunks = []
        seen_contents = set()

        def add_chunk(text, chunk_type):
            text = text.strip()
            if text and text not in seen_contents:
                seen_contents.add(text)
                chunks.append(Chunk(
                    id=f"chunk_{len(chunks)+1:03d}",
                    content=text,
                    start_pos=0,
                    end_pos=len(text),
                    chunk_type=chunk_type,
                    metadata={"title": title, "tags": tags},
                ))

        # 短文本（<=200字）：只存原文，不做多粒度分块
        if len(content) <= 200:
            add_chunk(content, "full")
            return chunks

        # 长文本：多粒度分块
        # 1. 整篇文档
        add_chunk(content, "full")

        # 2. 按段落分割
        paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
        if not paragraphs:
            paragraphs = [content]

        for para in paragraphs:
            add_chunk(para, "paragraph")
            if len(para) > 80:
                sentences = re.split(r'(?<=[。！？.!?；])\s*', para)
                sentences = [s.strip() for s in sentences if s.strip()]
                for sent in sentences:
                    add_chunk(sent, "sentence")
                for i in range(len(sentences) - 1):
                    add_chunk(sentences[i] + ' ' + sentences[i+1], "bigram")

        # 3. 相邻段落合并（仅多段落时）
        if len(paragraphs) > 1:
            for i in range(len(paragraphs) - 1):
                add_chunk(paragraphs[i] + ' ' + paragraphs[i+1], "overlap_2")

        return chunks

    def ingest_content(self, content: str, content_type: str = "text",
                       tags: List[str] = None, source: str = "web_chat",
                       author: str = "", title: str = "") -> Dict[str, Any]:
        """摄取内容到记忆系统"""
        if not self._initialized:
            if not self.initialize():
                return {"success": False, "error": f"系统初始化失败: {self._init_error}"}

        try:
            tags = tags or []

            # 1. 解析
            parser_factory = ParserFactory()
            metadata = {
                "source": source,
                "tags": tags,
                "author": author,
                "title": title,
                "created_at": datetime.now().isoformat(),
            }
            parsed = parser_factory.parse_content(content, content_type, metadata)
            if not parsed:
                return {"success": False, "error": "内容解析失败"}

            # 2. 多粒度智能分块
            chunks = self._create_optimized_chunks(
                parsed.get("content", ""),
                title or (content[:50] + "..." if len(content) > 50 else content),
                tags,
            )
            if not chunks:
                return {"success": False, "error": "内容分块失败"}

            # 3. 向量化 — 短文本直接编码，长文本加标题增强
            doc_title = title or (content[:50] + "..." if len(content) > 50 else content)
            if len(content) <= 200:
                # 短文本：不加标题前缀，保持原始语义
                texts = [chunk.content for chunk in chunks]
            else:
                # 长文本：加标题前缀增强上下文
                texts = [f"{doc_title} {chunk.content}" for chunk in chunks]
            vectors = self.embedder.encode(texts)

            # 4. 存储向量
            vector_records = []
            doc_uuid = uuid.uuid4().hex[:12]  # 同一文档的所有 chunk 共享一个 doc_id
            for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
                record = VectorRecord(
                    id=f"mem_{uuid.uuid4().hex[:12]}",
                    vector=vector.tolist() if hasattr(vector, "tolist") else vector,
                    metadata={
                        "content_type": content_type,
                        "tags": json.dumps(tags, ensure_ascii=False),
                        "source": source,
                        "author": author,
                        "title": doc_title,
                        "doc_id": f"doc_{doc_uuid}",  # 文档级ID，用于聚合
                        "chunk_index": i,
                        "created_at": datetime.now().isoformat(),
                    },
                    content=chunk.content,
                )
                vector_records.append(record)

            self.vector_store.add(vector_records)

            # 5. 存储文档级元数据（含完整文本，供 BM25 全文检索使用）
            doc_content_id = f"doc_{doc_uuid}"
            meta_record = MetadataRecord(
                id=f"meta_{doc_uuid}",
                content_id=doc_content_id,
                content_type=content_type,
                title=doc_title,
                source=source,
                author=author,
                tags=tags,
                word_count=len(content.split()),
                chunk_count=len(chunks),
                created_at=datetime.now(),
                custom_metadata={"fulltext_content": content},
            )
            try:
                self.metadata_store.add(meta_record)
            except Exception as e:
                print(f"[MemoryService] 元数据存储警告: {e}")

            return {
                "success": True,
                "chunks_count": len(chunks),
                "message": f"成功记忆了 {len(chunks)} 个知识片段",
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def search(self, query: str, top_k: int = 10, search_type: str = "hybrid",
               tags: List[str] = None) -> Dict[str, Any]:
        """搜索记忆（智能版：双路搜索 + 文档级聚合 + 动态阈值）"""
        if not self._initialized:
            if not self.initialize():
                return {"success": False, "error": f"系统初始化失败: {self._init_error}"}

        try:
            # 向量化查询
            query_vector = self.embedder.encode([query])
            if hasattr(query_vector, "tolist"):
                query_vector = query_vector.tolist()
            query_vector = query_vector[0]

            # 构建过滤
            filter_meta = {}
            if tags:
                filter_meta["tags"] = tags[0] if len(tags) == 1 else tags

            # 1. 纯向量搜索 — 大候选集
            vector_results = self.vector_store.query(
                query_vector=query_vector,
                top_k=top_k * 5,
                filter_metadata=filter_meta if filter_meta else None,
                min_similarity=-1.0,
            )

            # 2. 混合检索作为补充（语义 + BM25）
            hybrid_results = []
            try:
                from src.retrieval.hybrid_search import HybridSearcher, BM25Searcher
                from src.retrieval.semantic_search import SemanticSearcher
                if not hasattr(self, '_hybrid_searcher'):
                    semantic_searcher = SemanticSearcher(
                        vector_store=self.vector_store,
                        metadata_store=self.metadata_store,
                        embedder=self.embedder,
                    )
                    bm25_searcher = BM25Searcher(metadata_store=self.metadata_store)
                    self._hybrid_searcher = HybridSearcher(
                        semantic_searcher=semantic_searcher,
                        bm25_searcher=bm25_searcher,
                    )
                hybrid_results = self._hybrid_searcher.search_simple(
                    text=query,
                    top_k=top_k * 3,
                    semantic_weight=0.6,
                    keyword_weight=0.4,
                    min_score=0.0,
                )
            except Exception:
                pass

            # 3. 文档级聚合：按 doc_id 聚合取最高分 chunk
            doc_best = {}

            for r in vector_results:
                meta = r.metadata or {}
                doc_id = meta.get("doc_id", r.id)
                if doc_id not in doc_best:
                    doc_best[doc_id] = {
                        "similarity": r.similarity,
                        "best_content": r.content or "",
                        "title": meta.get("title", ""),
                        "source": meta.get("source", ""),
                        "tags": meta.get("tags", "[]"),
                        "created_at": meta.get("created_at", ""),
                        "id": r.id,
                        "doc_id": doc_id,
                    }
                elif r.similarity > doc_best[doc_id]["similarity"]:
                    doc_best[doc_id]["similarity"] = r.similarity
                    doc_best[doc_id]["best_content"] = r.content or ""

            for r in hybrid_results:
                meta = r.metadata or {}
                doc_id = meta.get("doc_id", meta.get("original_id", r.content_id))
                boosted_score = r.similarity * 1.1
                if doc_id not in doc_best or boosted_score > doc_best[doc_id]["similarity"]:
                    doc_best[doc_id] = {
                        "similarity": boosted_score,
                        "best_content": r.content or "",
                        "title": meta.get("title", r.title or ""),
                        "source": meta.get("source", r.source or ""),
                        "tags": meta.get("tags", "[]"),
                        "created_at": meta.get("created_at", ""),
                        "id": r.id,
                        "doc_id": doc_id,
                    }

            # 4. 尝试从 metadata_store 获取完整文档内容
            for doc_id, doc_info in doc_best.items():
                try:
                    full_meta = self.metadata_store.get(doc_id)
                    if full_meta and full_meta.custom_metadata and full_meta.custom_metadata.get("fulltext_content"):
                        doc_info["full_content"] = full_meta.custom_metadata["fulltext_content"]
                except Exception:
                    pass

            # 5. 按分数排序
            sorted_docs = sorted(doc_best.values(), key=lambda x: x["similarity"], reverse=True)

            if not sorted_docs:
                return {"success": True, "results": [], "total": 0, "message": "没有找到相关记忆"}

            # 6. 智能动态阈值：基于最佳结果的相似度计算截止点
            best_score = sorted_docs[0]["similarity"]
            # 调试：打印搜索分数
            print(f"[Search][DEBUG] query='{query}', best_score={best_score:.4f}, top_scores={[(d['similarity']) for d in sorted_docs[:5]]}")

            # 智能阈值策略：结合绝对阈值 + 断崖检测 + 硬限制
            scores = [d["similarity"] for d in sorted_docs]

            # 策略1：绝对阈值 — 必须与查询有足够相关性
            if best_score > 0.7:
                base_threshold = best_score - 0.10  # 高分时只允许小幅下降
            elif best_score > 0.5:
                base_threshold = best_score - 0.08
            else:
                base_threshold = 0.40  # 最低绝对阈值提高到0.40

            # 策略2：断崖检测 — 相邻结果差距过大则截断
            cliff_threshold = base_threshold
            for i in range(1, min(len(scores), 10)):
                gap = scores[i-1] - scores[i]
                if gap > 0.03:  # 更敏感的断崖检测
                    cliff_threshold = scores[i-1] - 0.01
                    break

            # 策略3：最多返回3条，聚焦最相关结果
            max_results = 3

            # 取更严格的阈值
            dynamic_threshold = max(base_threshold, cliff_threshold)

            formatted = []
            for doc in sorted_docs:
                if doc["similarity"] < dynamic_threshold:
                    break  # 已排序，后续只会更低
                if len(formatted) >= max_results:
                    break

                # 优先展示完整文档内容
                display_content = doc.get("full_content", doc["best_content"])
                content_snippet = display_content[:300] + "..." if len(display_content) > 300 else display_content

                tags_str = doc["tags"]
                if isinstance(tags_str, str):
                    try:
                        tags_list = json.loads(tags_str)
                    except Exception:
                        tags_list = [tags_str]
                else:
                    tags_list = tags_str if isinstance(tags_str, list) else [str(tags_str)]

                # 直接使用原始余弦相似度，不做人为放大
                # 之前的人为映射会误导用户，让低相关结果看起来很相关
                raw_sim = min(doc["similarity"], 1.0)
                display_sim = raw_sim

                # 确保 created_at 是字符串
                created_at_val = doc["created_at"]
                if isinstance(created_at_val, datetime):
                    created_at_str = created_at_val.strftime("%Y-%m-%d %H:%M")
                elif created_at_val:
                    created_at_str = str(created_at_val)
                else:
                    created_at_str = ""

                formatted.append({
                    "id": doc["id"],
                    "content": content_snippet,
                    "similarity": round(display_sim, 4),
                    "title": doc["title"],
                    "source": doc["source"],
                    "tags": tags_list,
                    "created_at": created_at_str,
                })

            return {
                "success": True,
                "results": formatted,
                "total": len(formatted),
                "message": f"找到 {len(formatted)} 条相关记忆" if formatted else "没有找到相关记忆",
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_stats(self) -> Dict[str, Any]:
        """获取系统统计"""
        if not self._initialized:
            if not self.initialize():
                return {"success": False, "error": f"系统初始化失败: {self._init_error}"}
        try:
            vector_stats = self.vector_store.get_collection_stats()
            # 同时统计文档数
            all_docs = self._list_all_documents()
            return {
                "success": True,
                "vector_count": vector_stats.get("count", 0),
                "doc_count": len(all_docs),
                "collection_name": vector_stats.get("collection_name", ""),
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _list_all_documents(self) -> List[Dict]:
        """列出所有文档（直接查询 SQLite 数据库）"""
        if not self._initialized:
            return []
        try:
            import sqlite3
            meta_cfg = self.config.get("storage", {}).get("metadata_store", {})
            db_path = os.path.join(ROOT_DIR, meta_cfg.get("path", "./data/metadata.db"))
            if not os.path.exists(db_path):
                return []
            docs = []
            with sqlite3.connect(db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT content_id, title, source, tags, created_at, chunk_count "
                    "FROM metadata ORDER BY created_at DESC"
                )
                for row in cursor.fetchall():
                    tags_raw = row["tags"]
                    if isinstance(tags_raw, str):
                        try:
                            tags_list = json.loads(tags_raw)
                        except Exception:
                            tags_list = [tags_raw]
                    else:
                        tags_list = tags_raw if isinstance(tags_raw, list) else []
                    created_at = row["created_at"]
                    if isinstance(created_at, datetime):
                        created_at = created_at.strftime("%Y-%m-%d %H:%M")
                    elif created_at:
                        created_at = str(created_at)[:16]
                    docs.append({
                        "doc_id": row["content_id"],
                        "title": row["title"] or "",
                        "source": row["source"] or "",
                        "tags": tags_list,
                        "created_at": created_at or "",
                        "chunk_count": row["chunk_count"] or 0,
                    })
            return docs
        except Exception as e:
            print(f"[MemoryService] 列出文档失败: {e}")
            return []

    def list_all(self) -> Dict[str, Any]:
        """列出所有记忆文档"""
        if not self._initialized:
            if not self.initialize():
                return {"success": False, "error": f"系统初始化失败: {self._init_error}"}
        try:
            docs = self._list_all_documents()
            # 按创建时间倒序
            docs.sort(key=lambda x: x.get("created_at", ""), reverse=True)
            return {
                "success": True,
                "documents": docs,
                "total": len(docs),
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def delete_all(self) -> Dict[str, Any]:
        """清空所有记忆（向量存储 + 元数据存储）"""
        if not self._initialized:
            if not self.initialize():
                return {"success": False, "error": f"系统初始化失败: {self._init_error}"}
        try:
            # 1. 清空向量存储
            self.vector_store.clear()

            # 2. 清空元数据存储（SQLite）
            import sqlite3
            meta_cfg = self.config.get("storage", {}).get("metadata_store", {})
            db_path = os.path.join(ROOT_DIR, meta_cfg.get("path", "./data/metadata.db"))
            if os.path.exists(db_path):
                with sqlite3.connect(db_path) as conn:
                    conn.execute("DELETE FROM metadata")
                    conn.commit()

            # 3. 清除混合搜索缓存
            if hasattr(self, '_hybrid_searcher'):
                del self._hybrid_searcher

            return {"success": True, "message": "已清空所有记忆"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def answer_with_memory(self, query: str) -> Dict[str, Any]:
        """使用 MemoryAgent 结合记忆回答"""
        if not self.memory_agent:
            return {"success": False, "error": "MemoryAgent 未初始化"}
        try:
            agent_answer = self.memory_agent.answer(query, top_k=5, use_llm=True)
            return {
                "success": True,
                "response": agent_answer.answer,
                "sources": agent_answer.sources,
                "used_llm": agent_answer.used_llm,
                "intent": agent_answer.intent,
                "summary": agent_answer.summary,
            }
        except Exception as e:
            logger.error(f"MemoryAgent 回答失败: {e}")
            return {"success": False, "error": str(e)}

    def get_codebase_context(self, question: str) -> Dict[str, Any]:
        """获取代码库上下文"""
        if not self.codebase_context:
            return {"success": False, "error": "Codebase 未初始化"}
        try:
            context = self.codebase_context.get_relevant_context(question)
            return {"success": True, "context": context}
        except Exception as e:
            return {"success": False, "error": str(e)}


# 全局服务实例
memory_service = MemoryService()


# ============================================================
# FastAPI 应用
# ============================================================
from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时初始化所有组件"""
    memory_service.initialize()
    yield


app = FastAPI(title="AI 记忆系统", version="1.0.0", lifespan=lifespan)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 请求/响应模型
# ============================================================
class IngestRequest(BaseModel):
    content: str
    content_type: str = "text"
    tags: List[str] = []
    source: str = "web_chat"
    author: str = ""
    title: str = ""

class SearchRequest(BaseModel):
    query: str
    top_k: int = 10
    search_type: str = "hybrid"
    tags: List[str] = []

class ChatRequest(BaseModel):
    message: str
    mode: str = "auto"  # auto, remember, recall, manage

class ChatLLMRequest(BaseModel):
    message: str

class CodebaseContextRequest(BaseModel):
    question: str


# ============================================================
# 意图识别（简单规则，无需LLM）
# ============================================================
def is_llm_available():
    """检查 LLM 是否可用"""
    return memory_service.memory_agent is not None and memory_service.memory_agent.llm_client is not None


def detect_intent(message: str) -> str:
    """识别用户意图（增强版）"""
    # LLM 增强意图识别（如果可用）
    if is_llm_available():
        try:
            result = memory_service.memory_agent.analyze_intent(message)
            if result and result.get("confidence", 0) > 0.6:
                return result.get("intent", "auto")
        except Exception as e:
            logger.warning(f"LLM意图分析失败: {e}")

    msg = message.lower().strip()

    # 列出所有记忆
    list_keywords = [
        "列出所有", "所有记忆", "全部记忆", "所有内容", "全部内容",
        "记忆列表", "文档列表", "列出记忆", "列出内容", "查看所有",
        "看看所有", "都有什么", "有哪些记忆", "记忆都有",
        "list all", "show all", "all memories",
    ]
    for kw in list_keywords:
        if kw in msg:
            return "list"

    # 删除某条记忆
    delete_keywords = [
        "删除", "移除", "删掉", "去掉", "不要了",
        "delete", "remove", "del",
    ]
    # 区分"删除所有"和"删除某条"
    if "删除所有" in msg or "清空" in msg or "全部删除" in msg:
        return "manage"
    for kw in delete_keywords:
        if kw in msg:
            return "delete"

    # 管理/统计类
    manage_keywords = [
        "统计", "状态", "多少条", "数量", "几条",
        "stats", "status", "count", "how many",
    ]
    for kw in manage_keywords:
        if kw in msg:
            return "manage"

    # 记忆/存储类
    remember_keywords = [
        "记住", "记录", "保存", "存储", "记下", "帮我记", "别忘了",
        "remember", "save", "store", "note", "记录一下", "帮我记住",
        "记一下", "存一下", "保存一下",
    ]
    for kw in remember_keywords:
        if kw in msg:
            return "remember"

    # 搜索/回忆类
    recall_keywords = [
        "搜索", "查找", "回忆", "找一下", "有没有", "之前", "以前",
        "记得", "搜一下", "查一下", "想找", "search", "find", "recall",
        "什么", "哪些", "怎么", "如何",
    ]
    for kw in recall_keywords:
        if kw in msg:
            return "recall"

    # 默认：先搜索，搜不到就当作记忆存储
    return "auto"


def process_auto_mode(message: str) -> Dict[str, Any]:
    """自动模式：使用 LLM 分析意图并处理"""
    # 如果 LLM 可用，使用 MemoryAgent 分析并处理
    if is_llm_available() and memory_service.memory_agent:
        try:
            # 先用混合检索找相关记忆
            agent_answer = memory_service.memory_agent.answer(
                query=message, top_k=5, use_llm=True
            )

            intent = agent_answer.intent
            # 如果意图是存储，把内容存入记忆并返回确认
            if intent == "store" or intent == "other":
                ingest_result = memory_service.ingest_content(
                    content=message, content_type="text", tags=["auto"], source="web_chat"
                )
                return {
                    "action": "remember",
                    "data": ingest_result,
                    "llm_data": {
                        "answer": f"✅ 已记住！{agent_answer.summary}" if agent_answer.summary else "✅ 已记住这条信息。",
                        "sources": [],
                        "used_llm": True,
                        "intent": {"intent": intent, "confidence": agent_answer.intent_confidence}
                    }
                }
            else:
                # 回忆/管理 意图
                return {
                    "action": "llm_answer",
                    "data": {"success": True, "response": agent_answer.answer},
                    "llm_data": {
                        "answer": agent_answer.answer,
                        "sources": agent_answer.sources,
                        "used_llm": True,
                        "intent": {"intent": intent, "confidence": agent_answer.intent_confidence},
                        "summary": agent_answer.summary,
                        "has_sufficient_context": agent_answer.has_sufficient_context,
                    }
                }
        except Exception as e:
            logger.warning(f"LLM 自动模式处理失败: {e}，降级到规则模式")

    # 降级：使用原来的规则模式
    search_result = memory_service.search(query=message, top_k=3)
    if search_result.get("success") and search_result.get("total", 0) > 0:
        best_similarity = search_result["results"][0].get("similarity", 0)
        if best_similarity > 0.3:
            if is_llm_available() and memory_service.memory_agent:
                llm_response = memory_service.answer_with_memory(message)
                if llm_response.get("success"):
                    return {"action": "llm_answer", "data": llm_response}
            return {"action": "recall", "data": search_result}

    ingest_result = memory_service.ingest_content(
        content=message, content_type="text", tags=["auto"], source="web_chat"
    )
    return {"action": "remember", "data": ingest_result}


def format_chat_response(action: str, data: Dict[str, Any], original_message: str) -> str:
    """格式化对话式回复"""
    if action == "remember":
        if data.get("success"):
            count = data.get("chunks_count", 0)
            return f"✅ 已为你记住！共保存了 {count} 个知识片段。\n\n你可以随时通过搜索来回忆这些内容。"
        else:
            return f"❌ 记忆保存失败：{data.get('error', '未知错误')}"

    elif action == "recall":
        if data.get("success") and data.get("total", 0) > 0:
            results = data["results"]
            response_parts = [f"🔍 找到 {len(results)} 条相关记忆：\n"]
            for i, r in enumerate(results, 1):
                tags_str = " ".join([f"#{t}" for t in r.get("tags", [])])
                similarity = r.get("similarity", 0)
                title = r.get("title", "")
                content = r.get("content", "")
                created_raw = r.get("created_at", "")
                if isinstance(created_raw, datetime):
                    created = created_raw.strftime("%Y-%m-%d")
                elif isinstance(created_raw, str) and created_raw:
                    created = created_raw[:10]
                else:
                    created = ""

                response_parts.append(f"**{i}. {title}** (相似度: {similarity:.2%})")
                if tags_str:
                    response_parts.append(f"   🏷️ {tags_str}")
                if created:
                    response_parts.append(f"   📅 {created}")
                response_parts.append(f"   📝 {content}")
                response_parts.append("")

            return "\n".join(response_parts)
        elif data.get("success"):
            return "🤔 没有找到相关记忆。你可以用「记住...」来保存新内容。"
        else:
            return f"❌ 搜索失败：{data.get('error', '未知错误')}"

    elif action == "list":
        if data.get("success"):
            docs = data.get("documents", [])
            total = data.get("total", 0)
            if total == 0:
                return "📭 还没有任何记忆。你可以用「记住...」来保存新内容。"
            parts = [f"📋 共有 {total} 条记忆：\n"]
            for i, doc in enumerate(docs, 1):
                title = doc.get("title", "无标题")
                created = doc.get("created_at", "")
                source = doc.get("source", "")
                doc_id = doc.get("doc_id", "")
                tags = doc.get("tags", [])
                tags_str = " ".join([f"#{t}" for t in tags]) if tags else ""
                parts.append(f"**{i}. {title}**")
                if tags_str:
                    parts.append(f"   🏷️ {tags_str}")
                if created:
                    parts.append(f"   📅 {created}")
                if source:
                    parts.append(f"   📂 来源: {source}")
                parts.append(f"   🆔 `{doc_id}`")
                parts.append("")
            parts.append("---")
            parts.append("💡 使用「删除 <ID>」可删除指定记忆")
            return "\n".join(parts)
        else:
            return f"❌ 获取记忆列表失败：{data.get('error', '未知错误')}"

    elif action == "delete":
        if data.get("success"):
            return f"✅ 已删除记忆：{data.get('message', '')}"
        else:
            return f"⚠️ {data.get('error', '请先「列出所有记忆」查看文档ID')}"

    elif action == "manage":
        if data.get("success"):
            vector_count = data.get("vector_count", 0)
            doc_count = data.get("doc_count", 0)
            parts = [f"📊 系统状态\n"]
            parts.append(f"💾 记忆文档：{doc_count} 篇")
            parts.append(f"📦 知识片段：{vector_count} 条")
            parts.append(f"📁 数据目录：{DATA_DIR}")
            parts.append("\n💡 可用命令：")
            parts.append("  • 「记住...」— 保存新记忆")
            parts.append("  • 「搜索...」— 搜索记忆")
            parts.append("  • 「列出所有记忆」— 查看全部")
            parts.append("  • 「统计」— 查看状态")
            return "\n".join(parts)
        else:
            return f"❌ 获取状态失败：{data.get('error', '未知错误')}"

    elif action == "llm_answer":
        # 如果是 llm_answer 且有 llm_data，返回带来源标记的回答
        llm_data = data.get("llm_data", {})
        if llm_data.get("sources"):
            answer = llm_data["answer"]
            sources = llm_data["sources"]
            parts = [answer, "\n\n---\n**📚 信息来源**"]
            for i, src in enumerate(sources, 1):
                title = src.get("title", "记忆片段")
                similarity = src.get("similarity", 0)
                parts.append(f"  {i}. {title} (相关度: {similarity:.0%})")
            return "\n".join(parts)
        # 回退到普通 LLM 响应
        if data.get("success"):
            return data.get("response", "")
        return f"❌ LLM 回答失败：{data.get('error', '未知错误')}"

    return "🤔 未能理解你的意图。你可以尝试：\n  • 「记住...」— 保存新记忆\n  • 「搜索...」— 搜索记忆\n  • 「列出所有记忆」— 查看全部\n  • 「统计」— 查看状态"


# ============================================================
# API 路由
# ============================================================
@app.get("/", response_class=HTMLResponse)
async def read_root():
    """返回前端页面"""
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    return HTMLResponse("<h1>AI 记忆系统</h1><p>前端页面未找到</p>")


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """对话式交互 API"""
    message = request.message.strip()
    mode = request.mode

    if not message:
        return JSONResponse({"response": "请输入内容", "action": "error"})

    # 确定意图
    if mode == "auto":
        intent = detect_intent(message)
    else:
        intent = mode

    # 处理意图
    if intent == "remember":
        result = memory_service.ingest_content(
            content=message,
            content_type="text",
            tags=["chat"],
            source="web_chat",
        )
        action = "remember"
        data = result
    elif intent == "recall":
        data = memory_service.search(query=message, top_k=10)
        action = "recall"
    elif intent == "list":
        data = memory_service.list_all()
        action = "list"
    elif intent == "delete":
        # 删除：先搜索找到匹配的文档，再删除
        data = {"success": False, "error": "删除功能需要指定文档ID，请先「列出所有记忆」查看文档ID"}
        action = "delete"
    elif intent == "manage":
        # 检查是否要清空
        if "清空" in message or "删除所有" in message or "clear" in message.lower():
            data = memory_service.delete_all()
        else:
            data = memory_service.get_stats()
        action = "manage"
    else:
        # auto 模式
        auto_result = process_auto_mode(message)
        action = auto_result["action"]
        data = auto_result["data"]
        # 传递 LLM 增强数据（如果有）
        llm_auto_data = auto_result.get("llm_data")

    response_text = format_chat_response(action, data, message)

    # 代码库上下文检测：包含代码相关关键词时获取代码库上下文
    code_keywords = ["代码", "代码库", "项目", "源码", "code", "codebase", "project", "source code"]
    codebase_context_result = None
    if any(kw in message.lower() if kw.isascii() else kw in message for kw in code_keywords):
        ctx_result = memory_service.get_codebase_context(message)
        if ctx_result.get("success"):
            codebase_context_result = ctx_result.get("context")

    # 确保所有数据都是 JSON 可序列化的
    def make_serializable(obj):
        """递归转换不可序列化的对象"""
        if isinstance(obj, datetime):
            return obj.strftime("%Y-%m-%d %H:%M:%S")
        elif isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [make_serializable(v) for v in obj]
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        else:
            return str(obj)

    safe_data = make_serializable(data)

    response_json = {
    "response": response_text,
    "action": action,
    "data": safe_data,
    }

    # 如果 auto 模式返回了 LLM 增强数据
    if 'llm_auto_data' in dir() and llm_auto_data:
        response_json["llm_data"] = make_serializable(llm_auto_data)

    # 如果 recall 模式使用了 LLM 增强
    if 'llm_recall_data' in dir() and llm_recall_data:
        response_json["llm_data"] = make_serializable(llm_recall_data)

    # 如果包含了代码库上下文，添加到响应中
    if codebase_context_result:
        response_json["codebase_context"] = codebase_context_result

    return JSONResponse(response_json)


@app.post("/api/ingest")
async def ingest(request: IngestRequest):
    """直接摄取 API"""
    result = memory_service.ingest_content(
        content=request.content,
        content_type=request.content_type,
        tags=request.tags,
        source=request.source,
        author=request.author,
        title=request.title,
    )
    return JSONResponse(result)


@app.post("/api/search")
async def search(request: SearchRequest):
    """直接搜索 API"""
    result = memory_service.search(
        query=request.query,
        top_k=request.top_k,
        search_type=request.search_type,
        tags=request.tags,
    )
    return JSONResponse(result)


@app.get("/api/stats")
async def stats():
    """系统统计 API"""
    result = memory_service.get_stats()
    return JSONResponse(result)


@app.get("/api/llm_status")
async def llm_status():
    """LLM 状态检查 API"""
    # 触发初始化，确保 LLM 和 Codebase 组件已加载
    if not memory_service._initialized:
        memory_service.initialize()
    available = is_llm_available()
    return JSONResponse({
        "available": available,
        "enabled": CONFIG.get("llm", {}).get("enabled", False),
        "codebase": memory_service.codebase_indexer is not None,
    })


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...), tags: str = ""):
    """上传文件并摄取"""
    try:
        content = await file.read()
        text = content.decode("utf-8", errors="ignore")

        # 检测内容类型
        filename = file.filename or ""
        if filename.endswith(".md"):
            content_type = "markdown"
        elif filename.endswith(".html") or filename.endswith(".htm"):
            content_type = "html"
        elif filename.endswith(".json"):
            content_type = "conversation"
        else:
            content_type = "text"

        tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []

        result = memory_service.ingest_content(
            content=text,
            content_type=content_type,
            tags=tag_list,
            source=f"upload:{filename}",
            title=filename,
        )
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)})


@app.post("/api/clear")
async def clear_all():
    """清空所有记忆"""
    result = memory_service.delete_all()
    return JSONResponse(result)


@app.post("/api/chat/llm")
async def chat_llm(request: ChatLLMRequest):
    """使用 LLM 增强回答"""
    message = request.message.strip()
    if not message:
        return JSONResponse({"response": "请输入内容", "action": "error"})

    if not memory_service.llm_client or not memory_service.memory_agent:
        return JSONResponse({
            "response": "LLM 未启用，请在配置中设置 llm.enabled=true",
            "action": "error",
        })

    llm_result = memory_service.answer_with_memory(message)
    if llm_result.get("success"):
        return JSONResponse({
            "response": llm_result["response"],
            "action": "llm_answer",
            "data": {"success": True},
        })
    else:
        return JSONResponse({
            "response": f"LLM 回答失败：{llm_result.get('error', '未知错误')}",
            "action": "error",
            "data": llm_result,
        })


@app.post("/api/codebase/context")
async def codebase_context(request: CodebaseContextRequest):
    """获取代码库上下文"""
    question = request.question.strip()
    if not question:
        return JSONResponse({"success": False, "error": "请输入问题"})

    result = memory_service.get_codebase_context(question)
    return JSONResponse(result)


# ============================================================
# WebSocket 支持流式对话
# ============================================================
@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                message = msg.get("message", "").strip()
                mode = msg.get("mode", "auto")
            except:
                message = data.strip()
                mode = "auto"

            if not message:
                await websocket.send_json({"response": "请输入内容", "action": "error"})
                continue

            # 和 HTTP 一样的处理逻辑
            if mode == "auto":
                intent = detect_intent(message)
            else:
                intent = mode

            if intent == "remember":
                result = memory_service.ingest_content(content=message, content_type="text", tags=["chat"], source="web_chat")
                action = "remember"
                data = result
            elif intent == "recall":
                data = memory_service.search(query=message, top_k=10)
                action = "recall"
            elif intent == "manage":
                if "清空" in message or "删除所有" in message:
                    data = memory_service.delete_all()
                else:
                    data = memory_service.get_stats()
                action = "manage"
            else:
                auto_result = process_auto_mode(message)
                action = auto_result["action"]
                data = auto_result["data"]

            response_text = format_chat_response(action, data, message)
            await websocket.send_json({"response": response_text, "action": action})

    except WebSocketDisconnect:
        pass


# ============================================================
# 启动入口
# ============================================================
if __name__ == "__main__":
    import uvicorn
    port = CONFIG.get("workflow", {}).get("web", {}).get("port", 8080)
    host = CONFIG.get("workflow", {}).get("web", {}).get("host", "0.0.0.0")
    print(f"\n🚀 AI 记忆系统 Web 界面启动中...")
    print(f"   地址: http://localhost:{port}")
    print(f"   API 文档: http://localhost:{port}/docs")
    print()
    uvicorn.run(app, host=host, port=port)
