# LLM 模块初始化
"""
大语言模型模块
提供 LLM 客户端、记忆增强生成 Agent 和 Prompt 模板
"""

from .client import (
    LLMConfig,
    BaseLLMClient,
    DeepSeekClient,
    create_llm_client,
)
from .memory_agent import MemoryAgent
from .prompts import (
    MEMORY_QA_PROMPT,
    MEMORY_SUMMARIZE_PROMPT,
    INTENT_ANALYSIS_PROMPT,
    CODE_CONTEXT_PROMPT,
)

__all__ = [
    "LLMConfig",
    "BaseLLMClient",
    "DeepSeekClient",
    "create_llm_client",
    "MemoryAgent",
    "MEMORY_QA_PROMPT",
    "MEMORY_SUMMARIZE_PROMPT",
    "INTENT_ANALYSIS_PROMPT",
    "CODE_CONTEXT_PROMPT",
]