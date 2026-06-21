# LLM 客户端模块
"""
LLM 客户端封装
支持 DeepSeek API（通过 OpenAI 兼容接口）
"""

from typing import Optional, List, Dict, Any, AsyncIterator, Iterator, Union
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import os

# 尝试导入 openai 库
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


@dataclass
class LLMConfig:
    """LLM 客户端配置"""
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    temperature: float = 0.7
    max_tokens: int = 2048

    def __post_init__(self):
        """初始化后处理：从环境变量读取 API Key"""
        if not self.api_key:
            self.api_key = os.environ.get("DEEPSEEK_API_KEY", "")


class BaseLLMClient(ABC):
    """基础 LLM 客户端抽象类"""

    @abstractmethod
    def generate(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        生成非流式响应

        Args:
            messages: 对话消息列表，格式为 [{"role": "user", "content": "..."}]
            **kwargs: 额外参数

        Returns:
            生成的文本
        """
        pass

    @abstractmethod
    def generate_stream(self, messages: List[Dict[str, str]], **kwargs) -> Iterator[str]:
        """
        生成流式响应

        Args:
            messages: 对话消息列表
            **kwargs: 额外参数

        Returns:
            文本块的迭代器
        """
        pass

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """
        估算文本的 token 数量

        Args:
            text: 输入文本

        Returns:
            token 数量
        """
        pass

    @abstractmethod
    def get_config(self) -> LLMConfig:
        """
        获取当前配置

        Returns:
            LLMConfig 实例
        """
        pass


class DeepSeekClient(BaseLLMClient):
    """DeepSeek API 客户端（通过 OpenAI 兼容接口）"""

    def __init__(self, config: LLMConfig):
        """
        初始化 DeepSeek 客户端

        Args:
            config: LLM 配置

        Raises:
            ImportError: openai 库未安装
            ValueError: API Key 未配置
        """
        if not OPENAI_AVAILABLE:
            raise ImportError(
                "openai 库未安装，请执行: pip install openai"
            )

        if not config.api_key:
            raise ValueError(
                "DeepSeek API Key 未配置，请设置环境变量 DEEPSEEK_API_KEY "
                "或在 LLMConfig 中提供 api_key"
            )

        self._config = config

        # 创建 OpenAI 客户端（指向 DeepSeek 的 base_url）
        self._client = openai.OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
        )

    def generate(
        self,
        messages: List[Dict[str, str]],
        **kwargs,
    ) -> str:
        """
        生成非流式响应

        Args:
            messages: 对话消息列表
            **kwargs: 额外参数（可覆盖配置中的 temperature、max_tokens）

        Returns:
            生成的文本
        """
        response = self._client.chat.completions.create(
            model=self._config.model,
            messages=messages,
            temperature=kwargs.get("temperature", self._config.temperature),
            max_tokens=kwargs.get("max_tokens", self._config.max_tokens),
            stream=False,
        )

        return response.choices[0].message.content or ""

    def generate_stream(
        self,
        messages: List[Dict[str, str]],
        **kwargs,
    ) -> Iterator[str]:
        """
        生成流式响应

        Args:
            messages: 对话消息列表
            **kwargs: 额外参数

        Yields:
            文本块
        """
        response = self._client.chat.completions.create(
            model=self._config.model,
            messages=messages,
            temperature=kwargs.get("temperature", self._config.temperature),
            max_tokens=kwargs.get("max_tokens", self._config.max_tokens),
            stream=True,
        )

        for chunk in response:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                yield delta.content

    async def generate_async(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        异步生成非流式响应

        Args:
            messages: 对话消息列表
            **kwargs: 额外参数

        Returns:
            生成的文本
        """
        async_client = openai.AsyncOpenAI(
            api_key=self._config.api_key,
            base_url=self._config.base_url,
        )

        response = await async_client.chat.completions.create(
            model=self._config.model,
            messages=messages,
            temperature=kwargs.get("temperature", self._config.temperature),
            max_tokens=kwargs.get("max_tokens", self._config.max_tokens),
            stream=False,
        )

        return response.choices[0].message.content or ""

    def count_tokens(self, text: str) -> int:
        """
        估算文本的 token 数量（简单估算：中文字符按 2 个 token，其他按 0.25 个 token）

        Args:
            text: 输入文本

        Returns:
            估算的 token 数量
        """
        if not text:
            return 0

        # 简单估算：中文字符 ≈ 2 tokens，英文单词 ≈ 1 token
        chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        other_chars = len(text) - chinese_chars

        return chinese_chars * 2 + int(other_chars * 0.25)

    def get_config(self) -> LLMConfig:
        """
        获取当前配置

        Returns:
            LLMConfig 实例
        """
        return self._config

    @property
    def model(self) -> str:
        """获取当前模型名称"""
        return self._config.model

    @property
    def base_url(self) -> str:
        """获取 API 基础 URL"""
        return self._config.base_url


def create_llm_client(config: Union[LLMConfig, Dict[str, Any], None] = None) -> BaseLLMClient:
    """
    创建 LLM 客户端实例（工厂函数）

    Args:
        config: LLM 配置，可以是 LLMConfig 对象、字典或 None
                - 如果为 None，使用默认配置（从环境变量读取 DEEPSEEK_API_KEY）
                - 如果为字典，转换为 LLMConfig 对象

    Returns:
        BaseLLMClient 实例

    Examples:
        >>> # 使用默认配置（需要设置环境变量 DEEPSEEK_API_KEY）
        >>> client = create_llm_client()

        >>> # 使用字典配置
        >>> client = create_llm_client({"api_key": "sk-xxx", "model": "deepseek-chat"})

        >>> # 使用 LLMConfig 对象
        >>> config = LLMConfig(api_key="sk-xxx", temperature=0.3)
        >>> client = create_llm_client(config)
    """
    if config is None:
        config = LLMConfig()
    elif isinstance(config, dict):
        config = LLMConfig(**config)
    elif not isinstance(config, LLMConfig):
        raise TypeError(f"不支持的配置类型: {type(config)}，期望 LLMConfig 或 dict")

    # 目前仅支持 DeepSeek
    return DeepSeekClient(config)