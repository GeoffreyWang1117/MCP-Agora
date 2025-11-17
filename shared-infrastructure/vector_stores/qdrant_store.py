"""
Qdrant Vector Store Implementation
Qdrant向量数据库实现
"""

from typing import List, Dict, Any, Optional
import logging
import uuid

try:
    from qdrant_client import QdrantClient, models
    from qdrant_client.http.models import Distance, VectorParams, PointStruct
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("Qdrant not installed. Install with: pip install qdrant-client")

from .base_vector_store import BaseVectorStore, VectorStoreConfig, Document, SearchResult

logger = logging.getLogger(__name__)


class QdrantStore(BaseVectorStore):
    """
    Qdrant向量数据库实现

    特性：
    - 高性能向量搜索
    - 支持大规模数据
    - 丰富的过滤功能
    - 生产级可靠性
    """

    def __init__(self, config: VectorStoreConfig):
        if not QDRANT_AVAILABLE:
            raise ImportError("Qdrant client not installed")

        super().__init__(config)
        self.client = None

    async def initialize(self):
        """初始化Qdrant客户端和集合"""
        try:
            # 创建Qdrant客户端
            if self.config.persist_directory:
                # 本地持久化模式
                self.client = QdrantClient(path=self.config.persist_directory)
            else:
                # 连接到Qdrant服务器
                self.client = QdrantClient(
                    host=self.config.host,
                    port=self.config.port,
                )

            # 距离度量映射
            distance_map = {
                "cosine": Distance.COSINE,
                "euclidean": Distance.EUCLID,
                "dot_product": Distance.DOT,
            }

            # 检查集合是否存在
            collections = self.client.get_collections().collections
            collection_names = [c.name for c in collections]

            if self.config.collection_name not in collection_names:
                # 创建集合
                self.client.create_collection(
                    collection_name=self.config.collection_name,
                    vectors_config=VectorParams(
                        size=self.config.embedding_dimension,
                        distance=distance_map.get(
                            self.config.distance_metric,
                            Distance.COSINE
                        ),
                    ),
                )
                logger.info(
                    f"Created Qdrant collection: {self.config.collection_name}"
                )
            else:
                logger.info(
                    f"Using existing Qdrant collection: {self.config.collection_name}"
                )

        except Exception as e:
            logger.error(f"Failed to initialize Qdrant: {e}")
            raise

    async def add_documents(
        self,
        documents: List[Document],
        batch_size: int = 100,
    ) -> bool:
        """添加文档到Qdrant"""
        if not self.client:
            raise RuntimeError("Client not initialized")

        try:
            # 准备points
            points = []
            for doc in documents:
                if doc.embedding is None:
                    raise ValueError(f"Document {doc.id} has no embedding")

                point = PointStruct(
                    id=doc.id if doc.id else str(uuid.uuid4()),
                    vector=doc.embedding,
                    payload={
                        "content": doc.content,
                        **doc.metadata,
                    }
                )
                points.append(point)

            # 批量上传
            for i in range(0, len(points), batch_size):
                batch = points[i:i + batch_size]
                self.client.upsert(
                    collection_name=self.config.collection_name,
                    points=batch,
                )

            self._update_stats("insert", len(documents))

            logger.info(f"Added {len(documents)} documents to Qdrant")
            return True

        except Exception as e:
            logger.error(f"Failed to add documents to Qdrant: {e}")
            return False

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """向量相似度搜索"""
        if not self.client:
            raise RuntimeError("Client not initialized")

        try:
            # 构建过滤条件
            query_filter = None
            if filter:
                # 将简单dict转换为Qdrant Filter
                conditions = []
                for key, value in filter.items():
                    conditions.append(
                        models.FieldCondition(
                            key=key,
                            match=models.MatchValue(value=value)
                        )
                    )
                if conditions:
                    query_filter = models.Filter(must=conditions)

            # 执行搜索
            results = self.client.search(
                collection_name=self.config.collection_name,
                query_vector=query_embedding,
                limit=top_k,
                query_filter=query_filter,
            )

            self._update_stats("search")

            # 转换结果
            search_results = []
            for i, hit in enumerate(results):
                # 提取payload
                content = hit.payload.get("content", "")
                metadata = {
                    k: v for k, v in hit.payload.items()
                    if k != "content"
                }

                doc = Document(
                    id=str(hit.id),
                    content=content,
                    metadata=metadata,
                )

                search_results.append(SearchResult(
                    document=doc,
                    score=hit.score,
                    rank=i + 1,
                ))

            logger.debug(f"Qdrant search returned {len(search_results)} results")
            return search_results

        except Exception as e:
            logger.error(f"Qdrant search failed: {e}")
            return []

    async def delete_documents(self, document_ids: List[str]) -> bool:
        """删除文档"""
        if not self.client:
            raise RuntimeError("Client not initialized")

        try:
            self.client.delete(
                collection_name=self.config.collection_name,
                points_selector=models.PointIdsList(
                    points=document_ids,
                ),
            )

            self._update_stats("delete", len(document_ids))
            logger.info(f"Deleted {len(document_ids)} documents from Qdrant")
            return True

        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            return False

    async def get_document(self, document_id: str) -> Optional[Document]:
        """获取文档"""
        if not self.client:
            raise RuntimeError("Client not initialized")

        try:
            results = self.client.retrieve(
                collection_name=self.config.collection_name,
                ids=[document_id],
            )

            if not results:
                return None

            point = results[0]
            content = point.payload.get("content", "")
            metadata = {
                k: v for k, v in point.payload.items()
                if k != "content"
            }

            return Document(
                id=str(point.id),
                content=content,
                metadata=metadata,
                embedding=point.vector if hasattr(point, 'vector') else None,
            )

        except Exception as e:
            logger.error(f"Failed to get document: {e}")
            return None

    async def count_documents(self) -> int:
        """获取文档总数"""
        if not self.client:
            return 0

        try:
            info = self.client.get_collection(self.config.collection_name)
            return info.points_count

        except Exception as e:
            logger.error(f"Failed to count documents: {e}")
            return 0

    async def clear_collection(self) -> bool:
        """清空集合"""
        if not self.client:
            return False

        try:
            # 删除并重建集合
            self.client.delete_collection(self.config.collection_name)
            await self.initialize()

            self._stats["total_documents"] = 0
            logger.info(f"Qdrant collection cleared: {self.config.collection_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            return False

    async def close(self):
        """关闭连接"""
        if self.client:
            self.client.close()
        await super().close()
