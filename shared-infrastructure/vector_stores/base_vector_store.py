"""
Base Vector Store Interface
向量数据库基础接口
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """文档对象"""
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None


@dataclass
class SearchResult:
    """搜索结果"""
    document: Document
    score: float
    rank: int


@dataclass
class VectorStoreConfig:
    """向量数据库配置"""
    collection_name: str = "default"
    embedding_dimension: int = 1536  # OpenAI ada-002 dimension
    distance_metric: str = "cosine"  # cosine, euclidean, dot_product
    host: str = "localhost"
    port: int = 6333
    persist_directory: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseVectorStore(ABC):
    """
    向量数据库基类

    功能：
    - 文档存储和检索
    - 向量相似度搜索
    - 元数据过滤
    - 批量操作
    """

    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self._stats = {
            "total_documents": 0,
            "total_searches": 0,
            "total_inserts": 0,
            "total_deletes": 0,
        }
        logger.info(f"Vector store initialized: collection={config.collection_name}")

    @abstractmethod
    async def initialize(self):
        """初始化向量数据库连接和集合"""
        pass

    @abstractmethod
    async def add_documents(
        self,
        documents: List[Document],
        batch_size: int = 100,
    ) -> bool:
        """
        添加文档到向量数据库

        Args:
            documents: 文档列表（需要包含embeddings）
            batch_size: 批处理大小

        Returns:
            是否成功
        """
        pass

    @abstractmethod
    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        向量相似度搜索

        Args:
            query_embedding: 查询向量
            top_k: 返回top-k结果
            filter: 元数据过滤条件

        Returns:
            搜索结果列表
        """
        pass

    @abstractmethod
    async def delete_documents(
        self,
        document_ids: List[str],
    ) -> bool:
        """
        删除文档

        Args:
            document_ids: 文档ID列表

        Returns:
            是否成功
        """
        pass

    @abstractmethod
    async def get_document(
        self,
        document_id: str,
    ) -> Optional[Document]:
        """
        根据ID获取文档

        Args:
            document_id: 文档ID

        Returns:
            文档对象或None
        """
        pass

    @abstractmethod
    async def count_documents(self) -> int:
        """获取文档总数"""
        pass

    @abstractmethod
    async def clear_collection(self) -> bool:
        """清空集合"""
        pass

    async def add_document(self, document: Document) -> bool:
        """添加单个文档"""
        return await self.add_documents([document])

    async def search_by_text(
        self,
        query_text: str,
        embedding_function,
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        文本搜索（自动生成embedding）

        Args:
            query_text: 查询文本
            embedding_function: 嵌入函数
            top_k: 返回top-k结果
            filter: 元数据过滤

        Returns:
            搜索结果列表
        """
        # 生成查询向量
        query_embedding = await embedding_function(query_text)

        # 执行搜索
        return await self.search(query_embedding, top_k, filter)

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "collection_name": self.config.collection_name,
            "embedding_dimension": self.config.embedding_dimension,
        }

    def _update_stats(self, operation: str, count: int = 1):
        """更新统计"""
        if operation == "insert":
            self._stats["total_inserts"] += count
            self._stats["total_documents"] += count
        elif operation == "delete":
            self._stats["total_deletes"] += count
            self._stats["total_documents"] -= count
        elif operation == "search":
            self._stats["total_searches"] += 1

    async def close(self):
        """关闭连接"""
        logger.info(f"Vector store closed: {self.config.collection_name}")
