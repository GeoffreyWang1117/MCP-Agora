"""
Adaptive Retrieval Strategy Selector
自适应检索策略选择器 - 根据查询特征自动选择最佳检索策略
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable
from enum import Enum
import logging
import re

logger = logging.getLogger(__name__)


class QueryType(Enum):
    """查询类型"""
    KEYWORD = "keyword"          # 关键词查询（适合BM25）
    SEMANTIC = "semantic"        # 语义查询（适合向量检索）
    HYBRID = "hybrid"            # 混合查询
    QUESTION = "question"        # 问题查询
    CODE = "code"                # 代码查询
    MULTIMODAL = "multimodal"    # 多模态查询


class RetrievalStrategy(Enum):
    """检索策略"""
    BM25 = "bm25"
    VECTOR = "vector"
    HYBRID_RRF = "hybrid_rrf"
    HYBRID_WEIGHTED = "hybrid_weighted"
    HIERARCHICAL = "hierarchical"
    MULTIMODAL = "multimodal"


@dataclass
class QueryFeatures:
    """查询特征"""
    query_text: str
    query_type: QueryType
    length: int  # 查询长度（词数）
    has_question_words: bool
    has_code: bool
    has_special_symbols: bool
    has_numbers: bool
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyPerformance:
    """策略性能"""
    strategy: RetrievalStrategy
    success_count: int = 0
    total_count: int = 0
    avg_precision: float = 0.0
    avg_recall: float = 0.0
    avg_latency: float = 0.0  # 平均延迟（秒）

    @property
    def success_rate(self) -> float:
        return self.success_count / self.total_count if self.total_count > 0 else 0.0


class AdaptiveRetriever:
    """
    自适应检索器

    功能：
    - 查询特征提取
    - 查询类型分类
    - 策略自动选择
    - 性能跟踪和学习
    - 动态优化
    """

    def __init__(
        self,
        available_strategies: Optional[List[RetrievalStrategy]] = None,
        learning_enabled: bool = True,
        min_samples_for_learning: int = 10,
    ):
        """
        初始化自适应检索器

        Args:
            available_strategies: 可用的检索策略
            learning_enabled: 是否启用学习
            min_samples_for_learning: 学习所需的最小样本数
        """
        self.available_strategies = available_strategies or [
            RetrievalStrategy.BM25,
            RetrievalStrategy.VECTOR,
            RetrievalStrategy.HYBRID_RRF,
        ]

        self.learning_enabled = learning_enabled
        self.min_samples_for_learning = min_samples_for_learning

        # 策略性能跟踪
        self._strategy_performance: Dict[QueryType, Dict[RetrievalStrategy, StrategyPerformance]] = {}

        for qtype in QueryType:
            self._strategy_performance[qtype] = {}
            for strategy in self.available_strategies:
                self._strategy_performance[qtype][strategy] = StrategyPerformance(
                    strategy=strategy
                )

        # 默认策略规则
        self._default_rules = {
            QueryType.KEYWORD: RetrievalStrategy.BM25,
            QueryType.SEMANTIC: RetrievalStrategy.VECTOR,
            QueryType.HYBRID: RetrievalStrategy.HYBRID_RRF,
            QueryType.QUESTION: RetrievalStrategy.HYBRID_RRF,
            QueryType.CODE: RetrievalStrategy.BM25,
            QueryType.MULTIMODAL: RetrievalStrategy.MULTIMODAL,
        }

        self._stats = {
            "queries_processed": 0,
            "strategy_selections": {},
        }

        logger.info(
            f"Adaptive retriever initialized: "
            f"strategies={[s.value for s in self.available_strategies]}, "
            f"learning={learning_enabled}"
        )

    def extract_query_features(self, query: str) -> QueryFeatures:
        """
        提取查询特征

        Args:
            query: 查询文本

        Returns:
            查询特征
        """
        # 1. 基本特征
        words = query.split()
        length = len(words)

        # 2. 问题词检测
        question_words = {
            "what", "when", "where", "who", "why", "how",
            "which", "whose", "whom",
            "什么", "为什么", "怎么", "如何", "哪个", "谁",
        }
        has_question_words = any(
            qw in query.lower() for qw in question_words
        ) or query.strip().endswith("?")

        # 3. 代码检测
        code_patterns = [
            r'\bdef\b', r'\bclass\b', r'\bfunction\b',
            r'\bimport\b', r'\breturn\b',
            r'[\{\}\[\]\(\)]',  # 括号
            r'[;=]',  # 分号和等号
        ]
        has_code = any(
            re.search(pattern, query) for pattern in code_patterns
        )

        # 4. 特殊符号检测
        special_symbols = ['@', '#', '$', '%', '&', '*']
        has_special_symbols = any(sym in query for sym in special_symbols)

        # 5. 数字检测
        has_numbers = bool(re.search(r'\d+', query))

        # 6. 确定查询类型
        query_type = self._classify_query_type(
            query,
            has_question_words,
            has_code,
            has_special_symbols,
        )

        return QueryFeatures(
            query_text=query,
            query_type=query_type,
            length=length,
            has_question_words=has_question_words,
            has_code=has_code,
            has_special_symbols=has_special_symbols,
            has_numbers=has_numbers,
        )

    def _classify_query_type(
        self,
        query: str,
        has_question_words: bool,
        has_code: bool,
        has_special_symbols: bool,
    ) -> QueryType:
        """
        分类查询类型

        Args:
            query: 查询文本
            has_question_words: 是否有问题词
            has_code: 是否包含代码
            has_special_symbols: 是否有特殊符号

        Returns:
            查询类型
        """
        # 代码查询
        if has_code:
            return QueryType.CODE

        # 多模态查询检测
        multimodal_keywords = [
            "image", "figure", "diagram", "chart", "table",
            "screenshot", "graph", "plot",
            "图", "图片", "表格", "图表",
        ]
        if any(kw in query.lower() for kw in multimodal_keywords):
            return QueryType.MULTIMODAL

        # 问题查询
        if has_question_words:
            return QueryType.QUESTION

        # 关键词查询（短查询，特殊符号）
        words = query.split()
        if len(words) <= 3 or has_special_symbols:
            return QueryType.KEYWORD

        # 语义查询（长自然语言查询）
        if len(words) >= 7:
            return QueryType.SEMANTIC

        # 默认：混合
        return QueryType.HYBRID

    def select_strategy(
        self,
        query: str,
        use_learning: bool = True,
    ) -> RetrievalStrategy:
        """
        选择最佳检索策略

        Args:
            query: 查询文本
            use_learning: 是否使用学习到的性能数据

        Returns:
            推荐的检索策略
        """
        self._stats["queries_processed"] += 1

        # 提取查询特征
        features = self.extract_query_features(query)

        logger.debug(
            f"Query features: type={features.query_type.value}, "
            f"length={features.length}"
        )

        # 如果启用学习且有足够样本，使用性能数据
        if (
            use_learning and
            self.learning_enabled and
            self._has_enough_samples(features.query_type)
        ):
            strategy = self._select_by_performance(features.query_type)
            logger.info(f"Selected strategy by learning: {strategy.value}")
        else:
            # 使用默认规则
            strategy = self._default_rules.get(
                features.query_type,
                RetrievalStrategy.HYBRID_RRF,
            )
            logger.info(f"Selected strategy by rules: {strategy.value}")

        # 更新统计
        strategy_name = strategy.value
        self._stats["strategy_selections"][strategy_name] = (
            self._stats["strategy_selections"].get(strategy_name, 0) + 1
        )

        return strategy

    def _has_enough_samples(self, query_type: QueryType) -> bool:
        """检查是否有足够的学习样本"""
        total_samples = sum(
            perf.total_count
            for perf in self._strategy_performance[query_type].values()
        )

        return total_samples >= self.min_samples_for_learning

    def _select_by_performance(self, query_type: QueryType) -> RetrievalStrategy:
        """
        根据性能数据选择策略

        使用加权评分：
        - 成功率：50%
        - 精确度：30%
        - 延迟（负向）：20%

        Args:
            query_type: 查询类型

        Returns:
            最佳策略
        """
        best_strategy = None
        best_score = -float('inf')

        for strategy, perf in self._strategy_performance[query_type].items():
            if strategy not in self.available_strategies:
                continue

            if perf.total_count == 0:
                continue

            # 计算综合得分
            success_score = perf.success_rate * 0.5
            precision_score = perf.avg_precision * 0.3

            # 延迟分数（归一化到0-1，越低越好）
            latency_score = 0.0
            if perf.avg_latency > 0:
                # 假设1秒是可接受的延迟
                latency_penalty = min(perf.avg_latency / 1.0, 1.0)
                latency_score = (1.0 - latency_penalty) * 0.2

            total_score = success_score + precision_score + latency_score

            if total_score > best_score:
                best_score = total_score
                best_strategy = strategy

        # 如果没有找到合适的策略，使用默认
        if best_strategy is None:
            best_strategy = self._default_rules.get(
                query_type,
                RetrievalStrategy.HYBRID_RRF,
            )

        return best_strategy

    def record_performance(
        self,
        query: str,
        strategy: RetrievalStrategy,
        success: bool,
        precision: float = 0.0,
        recall: float = 0.0,
        latency: float = 0.0,
    ):
        """
        记录策略性能

        Args:
            query: 查询文本
            strategy: 使用的策略
            success: 是否成功（用户是否满意）
            precision: 精确度
            recall: 召回率
            latency: 延迟（秒）
        """
        if not self.learning_enabled:
            return

        # 提取查询类型
        features = self.extract_query_features(query)
        query_type = features.query_type

        # 更新性能数据
        perf = self._strategy_performance[query_type][strategy]

        perf.total_count += 1
        if success:
            perf.success_count += 1

        # 更新平均值（增量更新）
        n = perf.total_count

        perf.avg_precision = (
            (perf.avg_precision * (n - 1) + precision) / n
        )

        perf.avg_recall = (
            (perf.avg_recall * (n - 1) + recall) / n
        )

        perf.avg_latency = (
            (perf.avg_latency * (n - 1) + latency) / n
        )

        logger.debug(
            f"Recorded performance: {query_type.value} + {strategy.value} = "
            f"success={success}, p={precision:.3f}, r={recall:.3f}"
        )

    def get_performance_report(self) -> Dict[str, Any]:
        """
        获取性能报告

        Returns:
            性能报告
        """
        report = {}

        for query_type in QueryType:
            report[query_type.value] = {}

            for strategy, perf in self._strategy_performance[query_type].items():
                if perf.total_count > 0:
                    report[query_type.value][strategy.value] = {
                        "success_rate": perf.success_rate,
                        "avg_precision": perf.avg_precision,
                        "avg_recall": perf.avg_recall,
                        "avg_latency": perf.avg_latency,
                        "total_samples": perf.total_count,
                    }

        return report

    def print_performance_report(self):
        """打印性能报告"""
        print("=" * 80)
        print("Adaptive Retriever Performance Report")
        print("=" * 80)

        for query_type in QueryType:
            print(f"\n{query_type.value.upper()}:")
            print("-" * 60)

            strategies = self._strategy_performance[query_type]

            for strategy, perf in strategies.items():
                if perf.total_count == 0:
                    continue

                print(f"\n  {strategy.value}:")
                print(f"    Samples: {perf.total_count}")
                print(f"    Success Rate: {perf.success_rate:.2%}")
                print(f"    Avg Precision: {perf.avg_precision:.4f}")
                print(f"    Avg Recall: {perf.avg_recall:.4f}")
                print(f"    Avg Latency: {perf.avg_latency:.3f}s")

        print("\n" + "=" * 80)

    def reset_performance_data(self):
        """重置性能数据"""
        for qtype in QueryType:
            for strategy in self.available_strategies:
                self._strategy_performance[qtype][strategy] = StrategyPerformance(
                    strategy=strategy
                )

        logger.info("Performance data reset")

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "learning_enabled": self.learning_enabled,
            "min_samples": self.min_samples_for_learning,
        }
