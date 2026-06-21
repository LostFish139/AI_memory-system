"""
嵌入模型模块 - 负责将文本转换为向量表示
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
from abc import ABC, abstractmethod
import torch
from dataclasses import dataclass

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


@dataclass
class EmbeddingConfig:
    """嵌入模型配置"""
    provider: str = "sentence-transformers"  # sentence-transformers, openai
    model: str = "all-MiniLM-L6-v2"
    dimension: int = 384
    batch_size: int = 32
    normalize: bool = True
    device: str = "cpu"

    # OpenAI 配置
    openai_api_key: Optional[str] = None
    openai_model: str = "text-embedding-3-small"

    def __post_init__(self):
        if self.provider == "openai" and not self.openai_api_key:
            self.openai_api_key = os.environ.get("OPENAI_API_KEY")


class BaseEmbedder(ABC):
    """基础嵌入器抽象类"""

    @abstractmethod
    def encode(self, texts: Union[str, List[str]], **kwargs) -> np.ndarray:
        """
        将文本编码为向量

        Args:
            texts: 单个文本或文本列表
            **kwargs: 额外参数

        Returns:
            向量数组，形状为 (num_texts, dimension)
        """
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        """获取向量维度"""
        pass

    def encode_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        批量编码文本

        Args:
            texts: 文本列表
            batch_size: 批处理大小

        Returns:
            向量数组
        """
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.encode(batch)
            results.append(batch_embeddings)

        return np.vstack(results)


class SentenceTransformerEmbedder(BaseEmbedder):
    """SentenceTransformer 嵌入器"""

    def __init__(self, config: EmbeddingConfig):
        """
        初始化 SentenceTransformer 嵌入器

        Args:
            config: 嵌入配置
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers is not available. Please install it with: pip install sentence-transformers")

        self.config = config
        # 设置离线模式，避免尝试连接 HuggingFace
        import os
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
        self.model = SentenceTransformer(config.model, device=config.device)
        self.dimension = self.model.get_embedding_dimension()

        # 确保维度与配置一致
        if config.dimension != self.dimension:
            print(f"警告: 配置的维度 {config.dimension} 与模型实际维度 {self.dimension} 不一致，使用模型实际维度")
            self.config.dimension = self.dimension

    def encode(self, texts: Union[str, List[str]], **kwargs) -> np.ndarray:
        """
        使用 SentenceTransformer 编码文本

        Args:
            texts: 单个文本或文本列表
            **kwargs: 额外参数

        Returns:
            向量数组
        """
        if isinstance(texts, str):
            texts = [texts]

        # 使用模型编码
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=self.config.normalize,
            batch_size=self.config.batch_size,
            **kwargs
        )

        return embeddings

    def get_dimension(self) -> int:
        """获取向量维度"""
        return self.dimension


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI 嵌入器"""

    def __init__(self, config: EmbeddingConfig):
        """
        初始化 OpenAI 嵌入器

        Args:
            config: 嵌入配置
        """
        if not OPENAI_AVAILABLE:
            raise ImportError("openai is not available. Please install it with: pip install openai")

        if not config.openai_api_key:
            raise ValueError("OpenAI API key is required")

        self.config = config
        self.client = openai.OpenAI(api_key=config.openai_api_key)
        self.dimension = config.dimension

    def encode(self, texts: Union[str, List[str]], **kwargs) -> np.ndarray:
        """
        使用 OpenAI API 编码文本

        Args:
            texts: 单个文本或文本列表
            **kwargs: 额外参数

        Returns:
            向量数组
        """
        if isinstance(texts, str):
            texts = [texts]

        # OpenAI API 要求文本长度不超过 8192 个 token
        # 这里我们简单处理，实际应用中需要更复杂的文本切分
        embeddings = []

        for i in range(0, len(texts), self.config.batch_size):
            batch = texts[i:i + self.config.batch_size]

            try:
                response = self.client.embeddings.create(
                    input=batch,
                    model=self.config.openai_model
                )

                batch_embeddings = [data.embedding for data in response.data]
                embeddings.extend(batch_embeddings)

            except Exception as e:
                print(f"OpenAI API 调用失败: {e}")
                # 返回零向量作为 fallback
                batch_embeddings = [[0.0] * self.dimension for _ in range(len(batch))]
                embeddings.extend(batch_embeddings)

        return np.array(embeddings, dtype=np.float32)

    def get_dimension(self) -> int:
        """获取向量维度"""
        return self.dimension


class EmbedderFactory:
    """嵌入器工厂"""

    @staticmethod
    def create_embedder(config: Union[Dict[str, Any], EmbeddingConfig]) -> BaseEmbedder:
        """
        创建嵌入器

        Args:
            config: 配置字典或 EmbeddingConfig 对象

        Returns:
            嵌入器实例
        """
        if isinstance(config, dict):
            config = EmbeddingConfig(**config)

        if config.provider == "sentence-transformers":
            return SentenceTransformerEmbedder(config)
        elif config.provider == "openai":
            return OpenAIEmbedder(config)
        else:
            raise ValueError(f"不支持的嵌入器类型: {config.provider}")

    @staticmethod
    def create_embedder_from_dict(config_dict: Dict[str, Any]) -> BaseEmbedder:
        """
        从字典创建嵌入器

        Args:
            config_dict: 配置字典

        Returns:
            嵌入器实例
        """
        config = EmbeddingConfig(**config_dict)
        return EmbedderFactory.create_embedder(config)


# 导入需要在文件底部，避免循环导入
import os


def create_embedder_from_config(config_path: Optional[str] = None, section: str = "ingestion") -> BaseEmbedder:
    """
    从配置文件创建嵌入器

    Args:
        config_path: 配置文件路径，如果为 None 则使用默认路径
        section: 配置节名称

    Returns:
        嵌入器实例
    """
    try:
        import yaml

        if config_path is None:
            config_path = "./config.yaml"

        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)

        embedder_config = config_data.get(section, {}).get("embedder", {})
        return EmbedderFactory.create_embedder(embedder_config)

    except Exception as e:
        print(f"从配置文件创建嵌入器失败: {e}")
        # 返回默认嵌入器
        default_config = EmbeddingConfig()
        return SentenceTransformerEmbedder(default_config)


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """
    归一化向量

    Args:
        vectors: 向量数组

    Returns:
        归一化后的向量
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # 避免除以零
    return vectors / norms


def cosine_similarity(vectors1: np.ndarray, vectors2: np.ndarray) -> np.ndarray:
    """
    计算余弦相似度

    Args:
        vectors1: 向量数组1
        vectors2: 向量数组2

    Returns:
        相似度矩阵
    """
    # 确保向量已归一化
    vectors1_norm = normalize_vectors(vectors1)
    vectors2_norm = normalize_vectors(vectors2)

    return np.dot(vectors1_norm, vectors2_norm.T)


# 导出所有公共类
__all__ = [
    'BaseEmbedder',
    'SentenceTransformerEmbedder',
    'OpenAIEmbedder',
    'EmbedderFactory',
    'EmbeddingConfig',
    'create_embedder_from_config',
    'normalize_vectors',
    'cosine_similarity'
]