"""
BM25 Retriever
BM25关键词检索器
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging
import math

logger = logging.getLogger(__name__)


@dataclass
class BM25Document:
    """BM25文档"""
    id: str
    content: str
    tokens: List[str]
    metadata: Dict[str, Any]


@dataclass
class BM25Result:
    """BM25检索结果"""
    document_id: str
    score: float
    document: BM25Document
    rank: int


class BM25Retriever:
    """
    BM25检索器

    BM25 (Best Matching 25) 是一种经典的关键词检索算法

    特性：
    - 精确匹配能力强
    - 处理稀有词效果好
    - 快速检索
    - 无需训练
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ):
        """
        初始化BM25检索器

        Args:
            k1: Term frequency saturation parameter (默认1.5)
            b: Length normalization parameter (默认0.75)
            epsilon: Floor value for IDF (默认0.25)
        """
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon

        self.documents: List[BM25Document] = []
        self.doc_freqs: Dict[str, int] = {}  # 文档频率
        self.idf: Dict[str, float] = {}  # 逆文档频率
        self.avg_doc_length = 0.0

        self._stats = {
            "total_documents": 0,
            "total_searches": 0,
            "vocab_size": 0,
        }

    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        添加文档到BM25索引

        Args:
            documents: 文档列表 [{"id": str, "content": str, "metadata": dict}, ...]
        """
        for doc in documents:
            tokens = self._tokenize(doc["content"])

            bm25_doc = BM25Document(
                id=doc.get("id", f"doc_{len(self.documents)}"),
                content=doc["content"],
                tokens=tokens,
                metadata=doc.get("metadata", {}),
            )

            self.documents.append(bm25_doc)

            # 更新文档频率
            unique_tokens = set(tokens)
            for token in unique_tokens:
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1

        # 更新统计
        self._stats["total_documents"] = len(self.documents)

        # 计算平均文档长度
        if self.documents:
            total_length = sum(len(doc.tokens) for doc in self.documents)
            self.avg_doc_length = total_length / len(self.documents)

        # 计算IDF
        self._compute_idf()

        self._stats["vocab_size"] = len(self.doc_freqs)

        logger.info(
            f"BM25 index updated: {len(documents)} documents added, "
            f"total={self._stats['total_documents']}, "
            f"vocab={self._stats['vocab_size']}"
        )

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[BM25Result]:
        """
        BM25检索

        Args:
            query: 查询文本
            top_k: 返回top-k结果
            filter_metadata: 元数据过滤

        Returns:
            BM25结果列表
        """
        self._stats["total_searches"] += 1

        # 分词
        query_tokens = self._tokenize(query)

        # 计算每个文档的BM25分数
        scores = []
        for doc in self.documents:
            # 元数据过滤
            if filter_metadata and not self._match_filter(doc.metadata, filter_metadata):
                continue

            score = self._bm25_score(query_tokens, doc)
            scores.append((doc.id, score, doc))

        # 排序
        scores.sort(key=lambda x: x[1], reverse=True)

        # 构建结果
        results = []
        for rank, (doc_id, score, doc) in enumerate(scores[:top_k], 1):
            results.append(BM25Result(
                document_id=doc_id,
                score=score,
                document=doc,
                rank=rank,
            ))

        logger.debug(f"BM25 search returned {len(results)} results")

        return results

    def _tokenize(self, text: str) -> List[str]:
        """
        简单分词

        实际应用中可以使用更复杂的分词器（如jieba, nltk等）
        """
        # 转小写
        text = text.lower()

        # 简单按空格分词（可改进）
        tokens = text.split()

        # 移除标点
        tokens = [
            ''.join(c for c in token if c.isalnum())
            for token in tokens
        ]

        # 移除空字符串
        tokens = [t for t in tokens if t]

        return tokens

    def _compute_idf(self):
        """计算IDF (Inverse Document Frequency)"""
        num_docs = len(self.documents)

        for term, freq in self.doc_freqs.items():
            # IDF = log((N - n + 0.5) / (n + 0.5) + 1)
            # 其中 N 是总文档数，n 是包含该词的文档数
            idf = math.log(
                (num_docs - freq + 0.5) / (freq + 0.5) + 1
            )

            # 应用 epsilon floor
            self.idf[term] = max(idf, self.epsilon)

    def _bm25_score(self, query_tokens: List[str], document: BM25Document) -> float:
        """
        计算BM25分数

        BM25(q, d) = Σ IDF(qi) * (f(qi, d) * (k1 + 1)) / (f(qi, d) + k1 * (1 - b + b * |d| / avgdl))

        其中：
        - qi: 查询中的词
        - d: 文档
        - f(qi, d): 词qi在文档d中的频率
        - |d|: 文档d的长度
        - avgdl: 平均文档长度
        - k1, b: 参数
        """
        score = 0.0
        doc_length = len(document.tokens)

        # 计算词频
        term_freqs = {}
        for token in document.tokens:
            term_freqs[token] = term_freqs.get(token, 0) + 1

        for term in query_tokens:
            if term not in self.idf:
                continue

            # TF (term frequency)
            tf = term_freqs.get(term, 0)

            # IDF
            idf = self.idf[term]

            # Length normalization
            norm = 1 - self.b + self.b * (doc_length / self.avg_doc_length)

            # BM25 score for this term
            term_score = idf * (tf * (self.k1 + 1)) / (tf + self.k1 * norm)

            score += term_score

        return score

    def _match_filter(
        self,
        metadata: Dict[str, Any],
        filter_metadata: Dict[str, Any]
    ) -> bool:
        """检查元数据是否匹配过滤条件"""
        for key, value in filter_metadata.items():
            if key not in metadata or metadata[key] != value:
                return False
        return True

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "avg_doc_length": self.avg_doc_length,
            "k1": self.k1,
            "b": self.b,
        }

    def clear(self):
        """清空索引"""
        self.documents.clear()
        self.doc_freqs.clear()
        self.idf.clear()
        self.avg_doc_length = 0.0
        self._stats["total_documents"] = 0
        self._stats["vocab_size"] = 0

        logger.info("BM25 index cleared")
