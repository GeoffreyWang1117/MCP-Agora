"""
Hybrid Retriever
混合检索器 - 融合BM25和向量检索
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum
import logging

from shared_infrastructure.vector_stores.base_vector_store import (
    BaseVectorStore, SearchResult
)
from shared_infrastructure.embeddings.base_embedder import BaseEmbedder
from .bm25_retriever import BM25Retriever, BM25Result

logger = logging.getLogger(__name__)


class FusionStrategy(Enum):
    """融合策略"""
    RRF = "reciprocal_rank_fusion"  # 倒数排名融合
    WEIGHTED = "weighted_sum"        # 加权求和
    DISTRIBUTION_BASED = "distribution"  # 基于分布


@dataclass
class HybridConfig:
    """混合检索配置"""
    fusion_strategy: FusionStrategy = FusionStrategy.RRF
    bm25_weight: float = 0.5  # BM25权重 (0-1)
    vector_weight: float = 0.5  # 向量权重 (0-1)
    top_k: int = 10
    bm25_top_k: int = 20  # BM25检索数量
    vector_top_k: int = 20  # 向量检索数量
    rrf_k: int = 60  # RRF参数
    normalize_scores: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HybridResult:
    """混合检索结果"""
    document_id: str
    content: str
    bm25_score: float
    vector_score: float
    hybrid_score: float
    rank: int
    metadata: Dict[str, Any]
    source: str  # "bm25", "vector", or "both"


class HybridRetriever:
    """
    混合检索器

    结合BM25 (关键词) 和向量 (语义) 检索的优势：
    - BM25: 精确匹配、稀有词处理好
    - Vector: 语义理解、同义词处理好

    融合策略：
    1. RRF (Reciprocal Rank Fusion): 1 / (k + rank)
    2. Weighted Sum: w1*score1 + w2*score2
    3. Distribution Based: 基于分数分布的自适应加权
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        vector_store: BaseVectorStore,
        embedder: BaseEmbedder,
        config: HybridConfig,
    ):
        """
        初始化混合检索器

        Args:
            bm25_retriever: BM25检索器
            vector_store: 向量数据库
            embedder: 嵌入生成器
            config: 混合检索配置
        """
        self.bm25 = bm25_retriever
        self.vector_store = vector_store
        self.embedder = embedder
        self.config = config

        self._stats = {
            "total_queries": 0,
            "bm25_only": 0,
            "vector_only": 0,
            "hybrid": 0,
        }

        logger.info(
            f"Hybrid retriever initialized: strategy={config.fusion_strategy.value}"
        )

    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        strategy: Optional[str] = None,
    ) -> List[HybridResult]:
        """
        混合检索

        Args:
            query: 查询文本
            top_k: 返回top-k结果
            strategy: 检索策略 ("bm25", "vector", "hybrid", "adaptive")

        Returns:
            混合检索结果列表
        """
        self._stats["total_queries"] += 1
        top_k = top_k or self.config.top_k

        # 选择策略
        if strategy is None:
            strategy = "hybrid"

        if strategy == "adaptive":
            strategy = self._select_strategy(query)
            logger.info(f"Adaptive strategy selected: {strategy}")

        # 执行检索
        if strategy == "bm25":
            return await self._bm25_only(query, top_k)
        elif strategy == "vector":
            return await self._vector_only(query, top_k)
        else:  # hybrid
            return await self._hybrid_search(query, top_k)

    async def _bm25_only(self, query: str, top_k: int) -> List[HybridResult]:
        """仅BM25检索"""
        self._stats["bm25_only"] += 1

        bm25_results = self.bm25.search(query, top_k=top_k)

        hybrid_results = []
        for result in bm25_results:
            hybrid_results.append(HybridResult(
                document_id=result.document_id,
                content=result.document.content,
                bm25_score=result.score,
                vector_score=0.0,
                hybrid_score=result.score,
                rank=result.rank,
                metadata=result.document.metadata,
                source="bm25",
            ))

        logger.info(f"BM25-only search returned {len(hybrid_results)} results")
        return hybrid_results

    async def _vector_only(self, query: str, top_k: int) -> List[HybridResult]:
        """仅向量检索"""
        self._stats["vector_only"] += 1

        # 生成查询嵌入
        query_embedding = await self.embedder.embed_with_cache(query)

        # 向量检索
        vector_results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        hybrid_results = []
        for i, result in enumerate(vector_results, 1):
            hybrid_results.append(HybridResult(
                document_id=result.document.id,
                content=result.document.content,
                bm25_score=0.0,
                vector_score=result.score,
                hybrid_score=result.score,
                rank=i,
                metadata=result.document.metadata,
                source="vector",
            ))

        logger.info(f"Vector-only search returned {len(hybrid_results)} results")
        return hybrid_results

    async def _hybrid_search(self, query: str, top_k: int) -> List[HybridResult]:
        """混合检索"""
        self._stats["hybrid"] += 1

        # 1. BM25检索
        bm25_results = self.bm25.search(
            query,
            top_k=self.config.bm25_top_k,
        )

        # 2. 向量检索
        query_embedding = await self.embedder.embed_with_cache(query)
        vector_results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=self.config.vector_top_k,
        )

        # 3. 融合结果
        if self.config.fusion_strategy == FusionStrategy.RRF:
            hybrid_results = self._rrf_fusion(bm25_results, vector_results)
        elif self.config.fusion_strategy == FusionStrategy.WEIGHTED:
            hybrid_results = self._weighted_fusion(bm25_results, vector_results)
        else:  # DISTRIBUTION_BASED
            hybrid_results = self._distribution_fusion(bm25_results, vector_results)

        # 4. 排序并返回top-k
        hybrid_results.sort(key=lambda x: x.hybrid_score, reverse=True)

        # 更新rank
        for i, result in enumerate(hybrid_results[:top_k], 1):
            result.rank = i

        logger.info(
            f"Hybrid search returned {len(hybrid_results[:top_k])} results "
            f"(bm25={len(bm25_results)}, vector={len(vector_results)})"
        )

        return hybrid_results[:top_k]

    def _rrf_fusion(
        self,
        bm25_results: List[BM25Result],
        vector_results: List[SearchResult],
    ) -> List[HybridResult]:
        """
        RRF (Reciprocal Rank Fusion) 融合

        Score = Σ 1 / (k + rank)

        RRF的优势：
        - 不依赖于原始分数的scale
        - 对排名更敏感
        - 鲁棒性好
        """
        k = self.config.rrf_k

        # 收集所有文档
        doc_scores = {}

        # BM25分数
        for rank, result in enumerate(bm25_results, 1):
            doc_id = result.document_id
            rrf_score = 1.0 / (k + rank)

            if doc_id not in doc_scores:
                doc_scores[doc_id] = {
                    "content": result.document.content,
                    "metadata": result.document.metadata,
                    "bm25_score": result.score,
                    "vector_score": 0.0,
                    "bm25_rrf": rrf_score,
                    "vector_rrf": 0.0,
                }
            else:
                doc_scores[doc_id]["bm25_rrf"] = rrf_score
                doc_scores[doc_id]["bm25_score"] = result.score

        # 向量分数
        for rank, result in enumerate(vector_results, 1):
            doc_id = result.document.id
            rrf_score = 1.0 / (k + rank)

            if doc_id not in doc_scores:
                doc_scores[doc_id] = {
                    "content": result.document.content,
                    "metadata": result.document.metadata,
                    "bm25_score": 0.0,
                    "vector_score": result.score,
                    "bm25_rrf": 0.0,
                    "vector_rrf": rrf_score,
                }
            else:
                doc_scores[doc_id]["vector_rrf"] = rrf_score
                doc_scores[doc_id]["vector_score"] = result.score

        # 计算混合分数
        hybrid_results = []
        for doc_id, scores in doc_scores.items():
            hybrid_score = scores["bm25_rrf"] + scores["vector_rrf"]

            # 确定来源
            source = "both"
            if scores["bm25_score"] == 0:
                source = "vector"
            elif scores["vector_score"] == 0:
                source = "bm25"

            hybrid_results.append(HybridResult(
                document_id=doc_id,
                content=scores["content"],
                bm25_score=scores["bm25_score"],
                vector_score=scores["vector_score"],
                hybrid_score=hybrid_score,
                rank=0,  # 稍后设置
                metadata=scores["metadata"],
                source=source,
            ))

        return hybrid_results

    def _weighted_fusion(
        self,
        bm25_results: List[BM25Result],
        vector_results: List[SearchResult],
    ) -> List[HybridResult]:
        """
        加权融合

        Score = w1 * norm(bm25_score) + w2 * norm(vector_score)
        """
        # 归一化BM25分数
        if bm25_results:
            max_bm25 = max(r.score for r in bm25_results)
            min_bm25 = min(r.score for r in bm25_results)
            bm25_range = max_bm25 - min_bm25 if max_bm25 > min_bm25 else 1.0
        else:
            bm25_range = 1.0
            min_bm25 = 0.0

        # 收集文档
        doc_scores = {}

        for result in bm25_results:
            doc_id = result.document_id
            # 归一化到[0, 1]
            norm_score = (result.score - min_bm25) / bm25_range if self.config.normalize_scores else result.score

            doc_scores[doc_id] = {
                "content": result.document.content,
                "metadata": result.document.metadata,
                "bm25_score": result.score,
                "norm_bm25": norm_score,
                "vector_score": 0.0,
                "norm_vector": 0.0,
            }

        for result in vector_results:
            doc_id = result.document.id

            if doc_id in doc_scores:
                doc_scores[doc_id]["vector_score"] = result.score
                doc_scores[doc_id]["norm_vector"] = result.score  # 向量分数已归一化
            else:
                doc_scores[doc_id] = {
                    "content": result.document.content,
                    "metadata": result.document.metadata,
                    "bm25_score": 0.0,
                    "norm_bm25": 0.0,
                    "vector_score": result.score,
                    "norm_vector": result.score,
                }

        # 计算加权分数
        hybrid_results = []
        for doc_id, scores in doc_scores.items():
            hybrid_score = (
                self.config.bm25_weight * scores["norm_bm25"] +
                self.config.vector_weight * scores["norm_vector"]
            )

            source = "both"
            if scores["bm25_score"] == 0:
                source = "vector"
            elif scores["vector_score"] == 0:
                source = "bm25"

            hybrid_results.append(HybridResult(
                document_id=doc_id,
                content=scores["content"],
                bm25_score=scores["bm25_score"],
                vector_score=scores["vector_score"],
                hybrid_score=hybrid_score,
                rank=0,
                metadata=scores["metadata"],
                source=source,
            ))

        return hybrid_results

    def _distribution_fusion(
        self,
        bm25_results: List[BM25Result],
        vector_results: List[SearchResult],
    ) -> List[HybridResult]:
        """
        基于分布的融合

        根据两种检索方法的分数分布自适应调整权重
        """
        # 计算BM25分数的统计信息
        if bm25_results:
            bm25_scores = [r.score for r in bm25_results]
            bm25_mean = sum(bm25_scores) / len(bm25_scores)
            bm25_std = (sum((x - bm25_mean) ** 2 for x in bm25_scores) / len(bm25_scores)) ** 0.5
        else:
            bm25_mean = 0
            bm25_std = 1

        # 计算向量分数的统计信息
        if vector_results:
            vector_scores = [r.score for r in vector_results]
            vector_mean = sum(vector_scores) / len(vector_scores)
            vector_std = (sum((x - vector_mean) ** 2 for x in vector_scores) / len(vector_scores)) ** 0.5
        else:
            vector_mean = 0
            vector_std = 1

        # 自适应权重（标准差大的方法置信度高）
        if bm25_std + vector_std > 0:
            adaptive_bm25_weight = bm25_std / (bm25_std + vector_std)
            adaptive_vector_weight = vector_std / (bm25_std + vector_std)
        else:
            adaptive_bm25_weight = 0.5
            adaptive_vector_weight = 0.5

        logger.debug(
            f"Adaptive weights: BM25={adaptive_bm25_weight:.3f}, "
            f"Vector={adaptive_vector_weight:.3f}"
        )

        # 使用自适应权重进行加权融合
        # 暂存原始权重
        original_bm25_weight = self.config.bm25_weight
        original_vector_weight = self.config.vector_weight

        # 应用自适应权重
        self.config.bm25_weight = adaptive_bm25_weight
        self.config.vector_weight = adaptive_vector_weight

        # 使用加权融合
        results = self._weighted_fusion(bm25_results, vector_results)

        # 恢复原始权重
        self.config.bm25_weight = original_bm25_weight
        self.config.vector_weight = original_vector_weight

        return results

    def _select_strategy(self, query: str) -> str:
        """
        自适应选择检索策略

        基于查询特征选择最佳策略：
        - 短查询、精确匹配 → BM25
        - 长查询、语义理解 → Vector
        - 一般情况 → Hybrid
        """
        query_tokens = query.split()
        num_tokens = len(query_tokens)

        # 检测是否包含引号（精确匹配）
        has_quotes = '"' in query or "'" in query

        # 短查询且有引号 → BM25
        if num_tokens <= 3 and has_quotes:
            return "bm25"

        # 很长的查询 → 向量（更好的语义理解）
        if num_tokens > 20:
            return "vector"

        # 默认混合
        return "hybrid"

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "bm25_stats": self.bm25.get_stats(),
            "vector_store_stats": self.vector_store.get_stats(),
            "config": {
                "fusion_strategy": self.config.fusion_strategy.value,
                "bm25_weight": self.config.bm25_weight,
                "vector_weight": self.config.vector_weight,
            }
        }
