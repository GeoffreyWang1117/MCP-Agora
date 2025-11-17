"""
Reranker for RAG
重排序器 - 基于交叉编码器的相关性重排序
"""

from dataclasses import dataclass
from typing import List
import logging
import asyncio

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("sentence-transformers not installed for reranking")

logger = logging.getLogger(__name__)


@dataclass
class RerankResult:
    """重排序结果"""
    document: str
    score: float
    original_index: int
    new_rank: int


class Reranker:
    """
    重排序器

    使用交叉编码器(Cross-Encoder)对检索结果进行重排序
    比向量相似度更准确，但速度较慢

    推荐模型：
    - cross-encoder/ms-marco-MiniLM-L-6-v2 (快速)
    - cross-encoder/ms-marco-MiniLM-L-12-v2 (平衡)
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        """
        初始化重排序器

        Args:
            model_name: CrossEncoder模型名称
        """
        self.model_name = model_name
        self.model = None

        if CROSS_ENCODER_AVAILABLE:
            try:
                self.model = CrossEncoder(model_name)
                logger.info(f"Reranker loaded: {model_name}")
            except Exception as e:
                logger.error(f"Failed to load reranker model: {e}")
        else:
            logger.warning("Reranker not available (sentence-transformers not installed)")

    async def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
    ) -> List[RerankResult]:
        """
        重排序文档

        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回top-k结果

        Returns:
            重排序结果列表
        """
        if not self.model:
            # 降级：使用原始顺序
            return [
                RerankResult(
                    document=doc,
                    score=1.0 - (i / len(documents)),  # 简单降级分数
                    original_index=i,
                    new_rank=i + 1,
                )
                for i, doc in enumerate(documents)
            ]

        # 准备输入对
        query_doc_pairs = [[query, doc] for doc in documents]

        # 预测分数（在executor中运行，因为是同步操作）
        scores = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self.model.predict(query_doc_pairs)
        )

        # 创建结果
        results = []
        for i, (doc, score) in enumerate(zip(documents, scores)):
            results.append(RerankResult(
                document=doc,
                score=float(score),
                original_index=i,
                new_rank=0,  # 稍后设置
            ))

        # 按分数排序
        results.sort(key=lambda x: x.score, reverse=True)

        # 更新排名
        for rank, result in enumerate(results, 1):
            result.new_rank = rank

        # 返回top-k
        if top_k:
            results = results[:top_k]

        logger.debug(f"Reranked {len(documents)} documents")

        return results

    def is_available(self) -> bool:
        """检查重排序器是否可用"""
        return self.model is not None
