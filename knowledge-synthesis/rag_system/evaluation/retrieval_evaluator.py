"""
Retrieval Evaluation Framework
检索评估框架 - 评估RAG系统的检索质量
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Set, Callable
import logging
import math
from collections import defaultdict

logger = logging.getLogger(__name__)


@dataclass
class RelevanceJudgment:
    """相关性判断"""
    query_id: str
    document_id: str
    relevance: int  # 0=不相关, 1=相关, 2=高度相关, 3=完美匹配
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """检索结果"""
    query_id: str
    document_id: str
    rank: int
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationMetrics:
    """评估指标"""
    precision_at_k: Dict[int, float] = field(default_factory=dict)
    recall_at_k: Dict[int, float] = field(default_factory=dict)
    f1_at_k: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0  # Mean Reciprocal Rank
    map_score: float = 0.0  # Mean Average Precision
    ndcg_at_k: Dict[int, float] = field(default_factory=dict)
    hit_rate_at_k: Dict[int, float] = field(default_factory=dict)


class RetrievalEvaluator:
    """
    检索评估器

    功能：
    - Precision@K, Recall@K, F1@K
    - Mean Reciprocal Rank (MRR)
    - Mean Average Precision (MAP)
    - Normalized Discounted Cumulative Gain (NDCG)
    - Hit Rate@K
    - A/B测试框架
    """

    def __init__(
        self,
        k_values: List[int] = None,
    ):
        """
        初始化评估器

        Args:
            k_values: 要计算的K值列表（用于@K指标）
        """
        self.k_values = k_values or [1, 3, 5, 10]

        # 存储相关性判断
        self._relevance_judgments: Dict[str, Dict[str, int]] = defaultdict(dict)

        # 存储检索结果
        self._retrieval_results: Dict[str, List[RetrievalResult]] = defaultdict(list)

        self._stats = {
            "queries_evaluated": 0,
            "judgments_added": 0,
        }

        logger.info(f"Retrieval evaluator initialized: k_values={self.k_values}")

    def add_relevance_judgment(
        self,
        query_id: str,
        document_id: str,
        relevance: int,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        添加相关性判断

        Args:
            query_id: 查询ID
            document_id: 文档ID
            relevance: 相关性分数 (0-3)
            metadata: 元数据
        """
        if relevance < 0 or relevance > 3:
            raise ValueError("Relevance must be between 0 and 3")

        self._relevance_judgments[query_id][document_id] = relevance
        self._stats["judgments_added"] += 1

        logger.debug(f"Added relevance judgment: {query_id} -> {document_id} = {relevance}")

    def add_retrieval_results(
        self,
        query_id: str,
        results: List[tuple],  # [(document_id, score), ...]
    ):
        """
        添加检索结果

        Args:
            query_id: 查询ID
            results: 结果列表 [(document_id, score), ...]
        """
        retrieval_results = []

        for rank, (document_id, score) in enumerate(results, 1):
            retrieval_results.append(
                RetrievalResult(
                    query_id=query_id,
                    document_id=document_id,
                    rank=rank,
                    score=score,
                )
            )

        self._retrieval_results[query_id] = retrieval_results

        logger.debug(f"Added {len(results)} retrieval results for query: {query_id}")

    def evaluate(self, query_id: Optional[str] = None) -> EvaluationMetrics:
        """
        评估检索性能

        Args:
            query_id: 特定查询ID（None表示评估所有查询）

        Returns:
            评估指标
        """
        if query_id:
            # 评估单个查询
            return self._evaluate_query(query_id)
        else:
            # 评估所有查询
            return self._evaluate_all_queries()

    def _evaluate_query(self, query_id: str) -> EvaluationMetrics:
        """评估单个查询"""

        if query_id not in self._relevance_judgments:
            logger.warning(f"No relevance judgments for query: {query_id}")
            return EvaluationMetrics()

        if query_id not in self._retrieval_results:
            logger.warning(f"No retrieval results for query: {query_id}")
            return EvaluationMetrics()

        relevance = self._relevance_judgments[query_id]
        results = self._retrieval_results[query_id]

        metrics = EvaluationMetrics()

        # 计算各种指标
        for k in self.k_values:
            metrics.precision_at_k[k] = self._calculate_precision_at_k(results, relevance, k)
            metrics.recall_at_k[k] = self._calculate_recall_at_k(results, relevance, k)
            metrics.f1_at_k[k] = self._calculate_f1_at_k(
                metrics.precision_at_k[k],
                metrics.recall_at_k[k],
            )
            metrics.ndcg_at_k[k] = self._calculate_ndcg_at_k(results, relevance, k)
            metrics.hit_rate_at_k[k] = self._calculate_hit_rate_at_k(results, relevance, k)

        metrics.mrr = self._calculate_mrr(results, relevance)
        metrics.map_score = self._calculate_map(results, relevance)

        return metrics

    def _evaluate_all_queries(self) -> EvaluationMetrics:
        """评估所有查询并计算平均值"""

        all_metrics = []

        for query_id in self._relevance_judgments.keys():
            if query_id in self._retrieval_results:
                query_metrics = self._evaluate_query(query_id)
                all_metrics.append(query_metrics)

        if not all_metrics:
            logger.warning("No queries to evaluate")
            return EvaluationMetrics()

        # 计算平均值
        avg_metrics = EvaluationMetrics()

        for k in self.k_values:
            avg_metrics.precision_at_k[k] = sum(m.precision_at_k.get(k, 0.0) for m in all_metrics) / len(all_metrics)
            avg_metrics.recall_at_k[k] = sum(m.recall_at_k.get(k, 0.0) for m in all_metrics) / len(all_metrics)
            avg_metrics.f1_at_k[k] = sum(m.f1_at_k.get(k, 0.0) for m in all_metrics) / len(all_metrics)
            avg_metrics.ndcg_at_k[k] = sum(m.ndcg_at_k.get(k, 0.0) for m in all_metrics) / len(all_metrics)
            avg_metrics.hit_rate_at_k[k] = sum(m.hit_rate_at_k.get(k, 0.0) for m in all_metrics) / len(all_metrics)

        avg_metrics.mrr = sum(m.mrr for m in all_metrics) / len(all_metrics)
        avg_metrics.map_score = sum(m.map_score for m in all_metrics) / len(all_metrics)

        self._stats["queries_evaluated"] = len(all_metrics)

        return avg_metrics

    def _calculate_precision_at_k(
        self,
        results: List[RetrievalResult],
        relevance: Dict[str, int],
        k: int,
    ) -> float:
        """
        Precision@K = (相关文档数 in top-k) / k

        Args:
            results: 检索结果
            relevance: 相关性判断
            k: K值

        Returns:
            Precision@K分数
        """
        top_k_results = results[:k]

        relevant_count = sum(
            1 for r in top_k_results
            if relevance.get(r.document_id, 0) > 0
        )

        return relevant_count / k if k > 0 else 0.0

    def _calculate_recall_at_k(
        self,
        results: List[RetrievalResult],
        relevance: Dict[str, int],
        k: int,
    ) -> float:
        """
        Recall@K = (相关文档数 in top-k) / (总相关文档数)

        Args:
            results: 检索结果
            relevance: 相关性判断
            k: K值

        Returns:
            Recall@K分数
        """
        top_k_results = results[:k]

        relevant_in_topk = sum(
            1 for r in top_k_results
            if relevance.get(r.document_id, 0) > 0
        )

        total_relevant = sum(1 for rel in relevance.values() if rel > 0)

        return relevant_in_topk / total_relevant if total_relevant > 0 else 0.0

    def _calculate_f1_at_k(self, precision: float, recall: float) -> float:
        """
        F1@K = 2 * (Precision * Recall) / (Precision + Recall)

        Args:
            precision: Precision@K
            recall: Recall@K

        Returns:
            F1@K分数
        """
        if precision + recall == 0:
            return 0.0

        return 2 * (precision * recall) / (precision + recall)

    def _calculate_mrr(
        self,
        results: List[RetrievalResult],
        relevance: Dict[str, int],
    ) -> float:
        """
        Mean Reciprocal Rank = 1 / (第一个相关文档的排名)

        Args:
            results: 检索结果
            relevance: 相关性判断

        Returns:
            MRR分数
        """
        for rank, result in enumerate(results, 1):
            if relevance.get(result.document_id, 0) > 0:
                return 1.0 / rank

        return 0.0

    def _calculate_map(
        self,
        results: List[RetrievalResult],
        relevance: Dict[str, int],
    ) -> float:
        """
        Mean Average Precision

        Args:
            results: 检索结果
            relevance: 相关性判断

        Returns:
            MAP分数
        """
        relevant_count = 0
        precision_sum = 0.0

        for rank, result in enumerate(results, 1):
            if relevance.get(result.document_id, 0) > 0:
                relevant_count += 1
                precision_at_rank = relevant_count / rank
                precision_sum += precision_at_rank

        total_relevant = sum(1 for rel in relevance.values() if rel > 0)

        return precision_sum / total_relevant if total_relevant > 0 else 0.0

    def _calculate_ndcg_at_k(
        self,
        results: List[RetrievalResult],
        relevance: Dict[str, int],
        k: int,
    ) -> float:
        """
        Normalized Discounted Cumulative Gain@K

        DCG = sum(rel_i / log2(i + 1))
        NDCG = DCG / IDCG

        Args:
            results: 检索结果
            relevance: 相关性判断
            k: K值

        Returns:
            NDCG@K分数
        """
        top_k_results = results[:k]

        # 计算DCG
        dcg = 0.0
        for i, result in enumerate(top_k_results, 1):
            rel = relevance.get(result.document_id, 0)
            dcg += rel / math.log2(i + 1)

        # 计算IDCG（理想DCG）
        ideal_relevances = sorted(relevance.values(), reverse=True)[:k]
        idcg = sum(rel / math.log2(i + 1) for i, rel in enumerate(ideal_relevances, 1))

        return dcg / idcg if idcg > 0 else 0.0

    def _calculate_hit_rate_at_k(
        self,
        results: List[RetrievalResult],
        relevance: Dict[str, int],
        k: int,
    ) -> float:
        """
        Hit Rate@K = 1 if any relevant document in top-k, else 0

        Args:
            results: 检索结果
            relevance: 相关性判断
            k: K值

        Returns:
            Hit Rate@K分数
        """
        top_k_results = results[:k]

        for result in top_k_results:
            if relevance.get(result.document_id, 0) > 0:
                return 1.0

        return 0.0

    def compare_retrievers(
        self,
        retriever_a_name: str,
        retriever_a_results: Dict[str, List[tuple]],
        retriever_b_name: str,
        retriever_b_results: Dict[str, List[tuple]],
    ) -> Dict[str, Any]:
        """
        A/B测试：比较两个检索器

        Args:
            retriever_a_name: 检索器A名称
            retriever_a_results: 检索器A的结果
            retriever_b_name: 检索器B名称
            retriever_b_results: 检索器B的结果

        Returns:
            比较结果
        """
        logger.info(f"Comparing retrievers: {retriever_a_name} vs {retriever_b_name}")

        # 评估检索器A
        for query_id, results in retriever_a_results.items():
            self.add_retrieval_results(query_id, results)

        metrics_a = self._evaluate_all_queries()

        # 清空结果，评估检索器B
        self._retrieval_results.clear()

        for query_id, results in retriever_b_results.items():
            self.add_retrieval_results(query_id, results)

        metrics_b = self._evaluate_all_queries()

        # 比较
        comparison = {
            "retriever_a": {
                "name": retriever_a_name,
                "metrics": metrics_a,
            },
            "retriever_b": {
                "name": retriever_b_name,
                "metrics": metrics_b,
            },
            "winner": {},
        }

        # 确定每个指标的获胜者
        for k in self.k_values:
            if metrics_a.precision_at_k.get(k, 0) > metrics_b.precision_at_k.get(k, 0):
                comparison["winner"][f"precision@{k}"] = retriever_a_name
            else:
                comparison["winner"][f"precision@{k}"] = retriever_b_name

            if metrics_a.ndcg_at_k.get(k, 0) > metrics_b.ndcg_at_k.get(k, 0):
                comparison["winner"][f"ndcg@{k}"] = retriever_a_name
            else:
                comparison["winner"][f"ndcg@{k}"] = retriever_b_name

        if metrics_a.mrr > metrics_b.mrr:
            comparison["winner"]["mrr"] = retriever_a_name
        else:
            comparison["winner"]["mrr"] = retriever_b_name

        if metrics_a.map_score > metrics_b.map_score:
            comparison["winner"]["map"] = retriever_a_name
        else:
            comparison["winner"]["map"] = retriever_b_name

        return comparison

    def print_metrics(self, metrics: EvaluationMetrics, title: str = "Evaluation Metrics"):
        """
        打印评估指标

        Args:
            metrics: 评估指标
            title: 标题
        """
        print("=" * 60)
        print(title)
        print("=" * 60)

        print("\nPrecision@K:")
        for k, score in sorted(metrics.precision_at_k.items()):
            print(f"  @{k}: {score:.4f}")

        print("\nRecall@K:")
        for k, score in sorted(metrics.recall_at_k.items()):
            print(f"  @{k}: {score:.4f}")

        print("\nF1@K:")
        for k, score in sorted(metrics.f1_at_k.items()):
            print(f"  @{k}: {score:.4f}")

        print("\nNDCG@K:")
        for k, score in sorted(metrics.ndcg_at_k.items()):
            print(f"  @{k}: {score:.4f}")

        print("\nHit Rate@K:")
        for k, score in sorted(metrics.hit_rate_at_k.items()):
            print(f"  @{k}: {score:.4f}")

        print(f"\nMRR: {metrics.mrr:.4f}")
        print(f"MAP: {metrics.map_score:.4f}")

        print("=" * 60)

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "total_queries": len(self._relevance_judgments),
            "total_relevance_judgments": sum(
                len(docs) for docs in self._relevance_judgments.values()
            ),
        }
