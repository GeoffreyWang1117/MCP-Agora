"""
Base Embedder Interface
嵌入生成基类
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingConfig:
    """嵌入配置"""
    model_name: str
    dimension: int
    batch_size: int = 32
    max_length: int = 512
    normalize: bool = True
    api_key: str = None
    cache_enabled: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseEmbedder(ABC):
    """
    嵌入生成器基类

    功能：
    - 文本嵌入生成
    - 批处理
    - 缓存
    - 性能统计
    """

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._cache: Dict[str, List[float]] = {}
        self._stats = {
            "total_embeddings": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "total_tokens": 0,
        }

    @abstractmethod
    async def embed_text(self, text: str) -> List[float]:
        """
        生成单个文本的嵌入

        Args:
            text: 输入文本

        Returns:
            嵌入向量
        """
        pass

    @abstractmethod
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        批量生成嵌入

        Args:
            texts: 文本列表

        Returns:
            嵌入向量列表
        """
        pass

    async def embed_with_cache(self, text: str) -> List[float]:
        """带缓存的嵌入生成"""
        # 检查缓存
        if self.config.cache_enabled and text in self._cache:
            self._stats["cache_hits"] += 1
            return self._cache[text]

        # 生成嵌入
        self._stats["cache_misses"] += 1
        embedding = await self.embed_text(text)

        # 保存到缓存
        if self.config.cache_enabled:
            self._cache[text] = embedding

        self._stats["total_embeddings"] += 1

        return embedding

    async def embed_documents(
        self,
        documents: List[str],
        show_progress: bool = False,
    ) -> List[List[float]]:
        """
        批量嵌入文档（自动分批）

        Args:
            documents: 文档列表
            show_progress: 是否显示进度

        Returns:
            嵌入向量列表
        """
        all_embeddings = []

        for i in range(0, len(documents), self.config.batch_size):
            batch = documents[i:i + self.config.batch_size]

            if show_progress:
                logger.info(
                    f"Embedding batch {i // self.config.batch_size + 1}/"
                    f"{(len(documents) + self.config.batch_size - 1) // self.config.batch_size}"
                )

            embeddings = await self.embed_batch(batch)
            all_embeddings.extend(embeddings)

        self._stats["total_embeddings"] += len(documents)

        return all_embeddings

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        cache_hit_rate = 0.0
        if self._stats["total_embeddings"] > 0:
            cache_hit_rate = (
                self._stats["cache_hits"] /
                (self._stats["cache_hits"] + self._stats["cache_misses"])
            ) * 100

        return {
            **self._stats,
            "cache_hit_rate": f"{cache_hit_rate:.1f}%",
            "cache_size": len(self._cache),
            "model": self.config.model_name,
            "dimension": self.config.dimension,
        }

    def clear_cache(self):
        """清空缓存"""
        self._cache.clear()
        logger.info("Embedding cache cleared")
