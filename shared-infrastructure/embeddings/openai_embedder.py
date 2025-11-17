"""
OpenAI Embedding Implementation
OpenAI嵌入实现
"""

from typing import List
import os
import logging

try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("OpenAI not installed")

from .base_embedder import BaseEmbedder, EmbeddingConfig

logger = logging.getLogger(__name__)


class OpenAIEmbedder(BaseEmbedder):
    """
    OpenAI嵌入生成器

    支持模型：
    - text-embedding-ada-002 (1536维)
    - text-embedding-3-small (1536维)
    - text-embedding-3-large (3072维)
    """

    def __init__(self, config: EmbeddingConfig):
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI not installed")

        super().__init__(config)

        api_key = config.api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key not provided")

        self.client = AsyncOpenAI(api_key=api_key)

    async def embed_text(self, text: str) -> List[float]:
        """生成单个文本的嵌入"""
        try:
            # 截断过长文本
            if len(text) > self.config.max_length * 4:  # 粗略估计token数
                text = text[:self.config.max_length * 4]

            response = await self.client.embeddings.create(
                model=self.config.model_name,
                input=text,
            )

            embedding = response.data[0].embedding

            # 归一化（如果需要）
            if self.config.normalize:
                embedding = self._normalize(embedding)

            return embedding

        except Exception as e:
            logger.error(f"OpenAI embedding failed: {e}")
            raise

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量生成嵌入"""
        try:
            # 截断过长文本
            truncated_texts = [
                text[:self.config.max_length * 4]
                for text in texts
            ]

            response = await self.client.embeddings.create(
                model=self.config.model_name,
                input=truncated_texts,
            )

            embeddings = [item.embedding for item in response.data]

            # 归一化
            if self.config.normalize:
                embeddings = [self._normalize(emb) for emb in embeddings]

            return embeddings

        except Exception as e:
            logger.error(f"OpenAI batch embedding failed: {e}")
            raise

    def _normalize(self, vector: List[float]) -> List[float]:
        """向量归一化"""
        magnitude = sum(x * x for x in vector) ** 0.5
        if magnitude > 0:
            return [x / magnitude for x in vector]
        return vector
