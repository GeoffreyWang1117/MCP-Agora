"""
ChromaDB Vector Store Implementation
ChromaDB向量数据库实现
"""

from typing import List, Dict, Any, Optional
import logging
import asyncio

try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("ChromaDB not installed. Install with: pip install chromadb")

from .base_vector_store import BaseVectorStore, VectorStoreConfig, Document, SearchResult

logger = logging.getLogger(__name__)


class ChromaDBStore(BaseVectorStore):
    """
    ChromaDB向量数据库实现

    特性：
    - 本地持久化存储
    - 高性能向量搜索
    - 元数据过滤
    - 易于开发和调试
    """

    def __init__(self, config: VectorStoreConfig):
        if not CHROMADB_AVAILABLE:
            raise ImportError("ChromaDB not installed")

        super().__init__(config)
        self.client = None
        self.collection = None

    async def initialize(self):
        """初始化ChromaDB"""
        # ChromaDB是同步的，在异步context中运行
        await asyncio.get_event_loop().run_in_executor(
            None,
            self._initialize_sync
        )

    def _initialize_sync(self):
        """同步初始化"""
        # 创建ChromaDB客户端
        if self.config.persist_directory:
            self.client = chromadb.Client(Settings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=self.config.persist_directory,
            ))
        else:
            # 内存模式
            self.client = chromadb.Client()

        # 获取或创建集合
        try:
            self.collection = self.client.get_or_create_collection(
                name=self.config.collection_name,
                metadata={
                    "hnsw:space": self.config.distance_metric,
                    **self.config.metadata,
                }
            )
            logger.info(
                f"ChromaDB collection initialized: {self.config.collection_name}"
            )
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB collection: {e}")
            raise

    async def add_documents(
        self,
        documents: List[Document],
        batch_size: int = 100,
    ) -> bool:
        """添加文档到ChromaDB"""
        if not self.collection:
            raise RuntimeError("Collection not initialized")

        try:
            # 准备数据
            ids = [doc.id for doc in documents]
            embeddings = [doc.embedding for doc in documents]
            contents = [doc.content for doc in documents]
            metadatas = [doc.metadata for doc in documents]

            # 验证embeddings
            if any(emb is None for emb in embeddings):
                raise ValueError("All documents must have embeddings")

            # 批量插入
            for i in range(0, len(documents), batch_size):
                batch_ids = ids[i:i + batch_size]
                batch_embeddings = embeddings[i:i + batch_size]
                batch_contents = contents[i:i + batch_size]
                batch_metadatas = metadatas[i:i + batch_size]

                await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self.collection.add(
                        ids=batch_ids,
                        embeddings=batch_embeddings,
                        documents=batch_contents,
                        metadatas=batch_metadatas,
                    )
                )

            self._update_stats("insert", len(documents))

            logger.info(f"Added {len(documents)} documents to ChromaDB")
            return True

        except Exception as e:
            logger.error(f"Failed to add documents to ChromaDB: {e}")
            return False

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """向量相似度搜索"""
        if not self.collection:
            raise RuntimeError("Collection not initialized")

        try:
            # 执行查询
            results = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=top_k,
                    where=filter,
                )
            )

            self._update_stats("search")

            # 解析结果
            search_results = []
            for i, doc_id in enumerate(results['ids'][0]):
                doc = Document(
                    id=doc_id,
                    content=results['documents'][0][i],
                    metadata=results['metadatas'][0][i] if results['metadatas'] else {},
                )

                search_results.append(SearchResult(
                    document=doc,
                    score=1.0 - results['distances'][0][i],  # ChromaDB返回距离，转换为相似度
                    rank=i + 1,
                ))

            logger.debug(f"ChromaDB search returned {len(search_results)} results")
            return search_results

        except Exception as e:
            logger.error(f"ChromaDB search failed: {e}")
            return []

    async def delete_documents(self, document_ids: List[str]) -> bool:
        """删除文档"""
        if not self.collection:
            raise RuntimeError("Collection not initialized")

        try:
            await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.collection.delete(ids=document_ids)
            )

            self._update_stats("delete", len(document_ids))
            logger.info(f"Deleted {len(document_ids)} documents from ChromaDB")
            return True

        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            return False

    async def get_document(self, document_id: str) -> Optional[Document]:
        """获取文档"""
        if not self.collection:
            raise RuntimeError("Collection not initialized")

        try:
            results = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.collection.get(ids=[document_id])
            )

            if not results['ids']:
                return None

            return Document(
                id=results['ids'][0],
                content=results['documents'][0],
                metadata=results['metadatas'][0] if results['metadatas'] else {},
                embedding=results['embeddings'][0] if results.get('embeddings') else None,
            )

        except Exception as e:
            logger.error(f"Failed to get document: {e}")
            return None

    async def count_documents(self) -> int:
        """获取文档总数"""
        if not self.collection:
            return 0

        try:
            count = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.collection.count()
            )
            return count
        except Exception as e:
            logger.error(f"Failed to count documents: {e}")
            return 0

    async def clear_collection(self) -> bool:
        """清空集合"""
        if not self.collection:
            return False

        try:
            # ChromaDB没有直接的clear方法，删除并重建集合
            await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.client.delete_collection(self.config.collection_name)
            )

            await self.initialize()
            self._stats["total_documents"] = 0

            logger.info(f"ChromaDB collection cleared: {self.config.collection_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            return False

    async def close(self):
        """关闭连接"""
        # ChromaDB客户端不需要显式关闭
        await super().close()
