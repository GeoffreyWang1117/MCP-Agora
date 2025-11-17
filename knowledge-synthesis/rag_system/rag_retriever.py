"""
RAG Retriever
RAG检索器 - 整合向量检索、重排序、上下文生成
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import logging

from shared_infrastructure.vector_stores.base_vector_store import (
    BaseVectorStore, Document, SearchResult
)
from shared_infrastructure.embeddings.base_embedder import BaseEmbedder
from .document_processor import DocumentProcessor, TextChunk
from .reranker import Reranker

logger = logging.getLogger(__name__)


@dataclass
class RAGConfig:
    """RAG配置"""
    top_k: int = 5  # 初始检索数量
    rerank_top_k: int = 3  # 重排序后保留数量
    use_reranking: bool = True
    include_metadata: bool = True
    context_window: int = 3  # 相邻块数量
    min_relevance_score: float = 0.5  # 最小相关性分数
    metadata: Dict[str, Any] = field(default_factory=dict)


class RAGRetriever:
    """
    RAG检索器

    功能：
    - 语义检索
    - 结果重排序
    - 上下文扩展
    - 相关性过滤
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedder: BaseEmbedder,
        config: RAGConfig,
        reranker: Optional[Reranker] = None,
    ):
        """
        初始化RAG检索器

        Args:
            vector_store: 向量数据库
            embedder: 嵌入生成器
            config: RAG配置
            reranker: 重排序器（可选）
        """
        self.vector_store = vector_store
        self.embedder = embedder
        self.config = config
        self.reranker = reranker

        self._stats = {
            "total_queries": 0,
            "avg_results": 0.0,
            "reranking_improvements": 0,
        }

        logger.info("RAGRetriever initialized")

    async def retrieve(
        self,
        query: str,
        filter: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
    ) -> List[SearchResult]:
        """
        检索相关文档

        Args:
            query: 查询文本
            filter: 元数据过滤
            top_k: 返回数量

        Returns:
            搜索结果列表
        """
        self._stats["total_queries"] += 1

        # 生成查询嵌入
        logger.debug(f"Generating embedding for query: {query[:100]}...")
        query_embedding = await self.embedder.embed_with_cache(query)

        # 向量检索
        top_k = top_k or self.config.top_k
        logger.debug(f"Searching vector store with top_k={top_k}")

        results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filter=filter,
        )

        logger.info(f"Vector search returned {len(results)} results")

        # 过滤低分结果
        results = [
            r for r in results
            if r.score >= self.config.min_relevance_score
        ]

        # 重排序（如果启用）
        if self.config.use_reranking and self.reranker and results:
            logger.debug("Reranking results...")
            results = await self._rerank_results(query, results)

        # 更新统计
        self._stats["avg_results"] = (
            (self._stats["avg_results"] * (self._stats["total_queries"] - 1) + len(results))
            / self._stats["total_queries"]
        )

        return results[:self.config.rerank_top_k]

    async def retrieve_with_context(
        self,
        query: str,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        检索并添加上下文

        返回格式：
        [
            {
                "content": "主要内容",
                "context_before": "前文",
                "context_after": "后文",
                "metadata": {...},
                "score": 0.95,
            },
            ...
        ]
        """
        # 基础检索
        results = await self.retrieve(query, filter)

        # 添加上下文
        results_with_context = []
        for result in results:
            # 获取相邻块
            chunk_index = result.document.metadata.get("chunk_index", 0)
            doc_id_parts = result.document.id.rsplit('_chunk_', 1)

            if len(doc_id_parts) == 2:
                doc_id_base = doc_id_parts[0]

                # 前文
                context_before = []
                for i in range(1, self.config.context_window + 1):
                    prev_id = f"{doc_id_base}_chunk_{chunk_index - i}"
                    prev_doc = await self.vector_store.get_document(prev_id)
                    if prev_doc:
                        context_before.insert(0, prev_doc.content)

                # 后文
                context_after = []
                for i in range(1, self.config.context_window + 1):
                    next_id = f"{doc_id_base}_chunk_{chunk_index + i}"
                    next_doc = await self.vector_store.get_document(next_id)
                    if next_doc:
                        context_after.append(next_doc.content)

                results_with_context.append({
                    "content": result.document.content,
                    "context_before": "\n".join(context_before),
                    "context_after": "\n".join(context_after),
                    "metadata": result.document.metadata if self.config.include_metadata else {},
                    "score": result.score,
                    "rank": result.rank,
                })
            else:
                # 无法获取上下文，仅返回内容
                results_with_context.append({
                    "content": result.document.content,
                    "context_before": "",
                    "context_after": "",
                    "metadata": result.document.metadata if self.config.include_metadata else {},
                    "score": result.score,
                    "rank": result.rank,
                })

        return results_with_context

    async def _rerank_results(
        self,
        query: str,
        results: List[SearchResult],
    ) -> List[SearchResult]:
        """重排序结果"""
        if not self.reranker:
            return results

        # 提取文档内容
        documents = [r.document.content for r in results]

        # 重排序
        rerank_results = await self.reranker.rerank(query, documents)

        # 按新分数排序
        reranked = []
        for rr in rerank_results:
            original_result = results[rr.original_index]

            # 更新分数（可以使用加权平均）
            new_score = 0.6 * rr.score + 0.4 * original_result.score

            reranked.append(SearchResult(
                document=original_result.document,
                score=new_score,
                rank=rr.new_rank,
            ))

        # 排序
        reranked.sort(key=lambda x: x.score, reverse=True)

        # 更新统计
        if reranked[0].score > results[0].score:
            self._stats["reranking_improvements"] += 1

        logger.info("Reranking completed")
        return reranked

    async def add_documents(
        self,
        documents: List[Dict[str, Any]],
        doc_processor: Optional[DocumentProcessor] = None,
    ) -> int:
        """
        添加文档到RAG系统

        Args:
            documents: 文档列表 [{"content": str, "metadata": dict}, ...]
            doc_processor: 文档处理器

        Returns:
            添加的块数量
        """
        # 处理文档
        if not doc_processor:
            doc_processor = DocumentProcessor()

        text_chunks = doc_processor.process_documents(documents)

        logger.info(f"Processed {len(documents)} documents into {len(text_chunks)} chunks")

        # 生成嵌入
        logger.info("Generating embeddings...")
        contents = [chunk.content for chunk in text_chunks]
        embeddings = await self.embedder.embed_documents(contents, show_progress=True)

        # 创建Document对象
        vector_docs = []
        for chunk, embedding in zip(text_chunks, embeddings):
            vector_docs.append(Document(
                id=chunk.id,
                content=chunk.content,
                metadata=chunk.metadata,
                embedding=embedding,
            ))

        # 添加到向量数据库
        logger.info("Adding to vector store...")
        success = await self.vector_store.add_documents(vector_docs)

        if success:
            logger.info(f"Successfully added {len(vector_docs)} chunks to RAG system")
            return len(vector_docs)
        else:
            logger.error("Failed to add documents to vector store")
            return 0

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        rerank_improvement_rate = 0.0
        if self._stats["total_queries"] > 0:
            rerank_improvement_rate = (
                self._stats["reranking_improvements"] / self._stats["total_queries"] * 100
            )

        return {
            **self._stats,
            "rerank_improvement_rate": f"{rerank_improvement_rate:.1f}%",
            "vector_store_stats": self.vector_store.get_stats(),
            "embedder_stats": self.embedder.get_stats(),
        }
