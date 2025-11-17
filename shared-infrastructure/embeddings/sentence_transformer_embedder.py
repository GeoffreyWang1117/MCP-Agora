"""
Sentence Transformer Embedding Implementation
Sentence Transformer嵌入实现（本地模型）
"""

from typing import List
import logging
import asyncio

try:
    from sentence_transformers import SentenceTransformer
    import torch
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("sentence-transformers not installed")

from .base_embedder import BaseEmbedder, EmbeddingConfig

logger = logging.getLogger(__name__)


class SentenceTransformerEmbedder(BaseEmbedder):
    """
    Sentence Transformer嵌入生成器（本地模型）

    推荐模型：
    - all-MiniLM-L6-v2 (384维, 快速)
    - all-mpnet-base-v2 (768维, 平衡)
    - multi-qa-mpnet-base-dot-v1 (768维, 适合QA)
    """

    def __init__(self, config: EmbeddingConfig):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers not installed")

        super().__init__(config)

        # 加载模型
        try:
            self.model = SentenceTransformer(config.model_name)

            # 检查GPU
            if torch.cuda.is_available():
                self.model = self.model.to('cuda')
                logger.info(f"Using GPU for {config.model_name}")
            else:
                logger.info(f"Using CPU for {config.model_name}")

        except Exception as e:
            logger.error(f"Failed to load model {config.model_name}: {e}")
            raise

    async def embed_text(self, text: str) -> List[float]:
        """生成单个文本的嵌入"""
        # Sentence Transformers是同步的，在executor中运行
        embedding = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self.model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=self.config.normalize,
            )
        )

        return embedding.tolist()

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量生成嵌入"""
        embeddings = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self.model.encode(
                texts,
                batch_size=self.config.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=self.config.normalize,
                show_progress_bar=False,
            )
        )

        return embeddings.tolist()
