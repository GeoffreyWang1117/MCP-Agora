"""
Multimodal RAG Retriever
多模态RAG检索器 - 支持文本、图片、表格的统一检索
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import logging

from ..document_processor import DocumentProcessor
from ..vector_stores.base_vector_store import BaseVectorStore
from .image_processor import ImageProcessor, ImageDescription
from .table_extractor import TableExtractor, ExtractedTable
from .multimodal_embedder import MultimodalEmbedder, MultimodalEmbedding

logger = logging.getLogger(__name__)


@dataclass
class MultimodalSearchResult:
    """多模态搜索结果"""
    content: str  # 文本表示
    content_type: str  # "text", "image", "table"
    score: float
    metadata: Dict[str, Any]
    source: str  # 来源文档


class MultimodalRAGRetriever:
    """
    多模态RAG检索器

    功能：
    - 处理包含文本、图片、表格的文档
    - 统一的多模态检索
    - 支持跨模态搜索
    - 模态过滤
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        multimodal_embedder: MultimodalEmbedder,
        image_processor: Optional[ImageProcessor] = None,
        table_extractor: Optional[TableExtractor] = None,
        document_processor: Optional[DocumentProcessor] = None,
        collection_name: str = "multimodal_rag",
    ):
        """
        初始化多模态RAG检索器

        Args:
            vector_store: 向量存储
            multimodal_embedder: 多模态嵌入器
            image_processor: 图片处理器
            table_extractor: 表格提取器
            document_processor: 文档处理器
            collection_name: 集合名称
        """
        self.vector_store = vector_store
        self.multimodal_embedder = multimodal_embedder
        self.image_processor = image_processor or ImageProcessor()
        self.table_extractor = table_extractor or TableExtractor()
        self.document_processor = document_processor or DocumentProcessor()
        self.collection_name = collection_name

        self._stats = {
            "documents_indexed": 0,
            "text_chunks_indexed": 0,
            "images_indexed": 0,
            "tables_indexed": 0,
            "queries_processed": 0,
        }

        logger.info(f"Multimodal RAG retriever initialized: collection={collection_name}")

    async def index_pdf_document(
        self,
        pdf_path: str,
        document_id: str,
        llm_adapter=None,
        process_images: bool = True,
        process_tables: bool = True,
    ) -> Dict[str, int]:
        """
        索引PDF文档（包含文本、图片、表格）

        Args:
            pdf_path: PDF文件路径
            document_id: 文档ID
            llm_adapter: LLM适配器（用于图片描述生成）
            process_images: 是否处理图片
            process_tables: 是否处理表格

        Returns:
            索引统计信息
        """
        logger.info(f"Indexing multimodal document: {pdf_path}")

        # 1. 处理文本
        chunks = await self.document_processor.process_document(pdf_path)
        chunk_metadata = [
            {
                "id": f"{document_id}_chunk_{i}",
                "document_id": document_id,
                "chunk_index": i,
                "source": pdf_path,
            }
            for i in range(len(chunks))
        ]

        # 2. 处理图片（如果启用）
        images = []
        if process_images and llm_adapter:
            logger.info("Processing images...")
            images = await self.image_processor.process_images(
                pdf_path,
                llm_adapter=llm_adapter,
            )
            logger.info(f"Extracted {len(images)} images")

        # 3. 处理表格（如果启用）
        tables = []
        if process_tables:
            logger.info("Processing tables...")
            tables = await self.table_extractor.extract_tables_from_pdf(pdf_path)
            logger.info(f"Extracted {len(tables)} tables")

        # 4. 生成多模态嵌入
        multimodal_embeddings = await self.multimodal_embedder.embed_document_with_multimodal(
            text_chunks=chunks,
            images=images,
            tables=tables,
            chunk_metadata=chunk_metadata,
        )

        # 5. 存储到向量数据库
        total_stored = 0

        # 存储文本
        if multimodal_embeddings["text"]:
            await self._store_embeddings(
                multimodal_embeddings["text"],
                document_id,
                "text",
            )
            total_stored += len(multimodal_embeddings["text"])
            self._stats["text_chunks_indexed"] += len(multimodal_embeddings["text"])

        # 存储图片
        if multimodal_embeddings["images"]:
            await self._store_embeddings(
                multimodal_embeddings["images"],
                document_id,
                "image",
            )
            total_stored += len(multimodal_embeddings["images"])
            self._stats["images_indexed"] += len(multimodal_embeddings["images"])

        # 存储表格
        if multimodal_embeddings["tables"]:
            await self._store_embeddings(
                multimodal_embeddings["tables"],
                document_id,
                "table",
            )
            total_stored += len(multimodal_embeddings["tables"])
            self._stats["tables_indexed"] += len(multimodal_embeddings["tables"])

        self._stats["documents_indexed"] += 1

        logger.info(
            f"Indexed document: {total_stored} total embeddings "
            f"({len(chunks)} text, {len(images)} images, {len(tables)} tables)"
        )

        return {
            "total": total_stored,
            "text_chunks": len(chunks),
            "images": len(images),
            "tables": len(tables),
        }

    async def _store_embeddings(
        self,
        embeddings: List[MultimodalEmbedding],
        document_id: str,
        content_type: str,
    ):
        """
        存储嵌入到向量数据库

        Args:
            embeddings: 嵌入列表
            document_id: 文档ID
            content_type: 内容类型
        """
        if not embeddings:
            return

        # 准备数据
        ids = [emb.content_id for emb in embeddings]
        vectors = [emb.embedding for emb in embeddings]
        texts = [emb.text_representation for emb in embeddings]

        metadatas = [
            {
                **emb.metadata,
                "document_id": document_id,
                "content_type": content_type,
            }
            for emb in embeddings
        ]

        # 存储
        await self.vector_store.add_texts(
            texts=texts,
            embeddings=vectors,
            metadatas=metadatas,
            ids=ids,
            collection_name=self.collection_name,
        )

    async def search(
        self,
        query: str,
        top_k: int = 5,
        modality_filter: Optional[str] = None,
        document_filter: Optional[str] = None,
    ) -> List[MultimodalSearchResult]:
        """
        多模态搜索

        Args:
            query: 查询文本
            top_k: 返回结果数量
            modality_filter: 模态过滤（"text", "image", "table", None表示所有）
            document_filter: 文档ID过滤

        Returns:
            搜索结果列表
        """
        logger.info(
            f"Multimodal search: query='{query}', "
            f"top_k={top_k}, modality={modality_filter}"
        )

        # 生成查询嵌入
        query_embedding = await self.multimodal_embedder.text_embedder.embed_text(query)

        # 构建过滤器
        filter_dict = {}
        if modality_filter:
            filter_dict["content_type"] = modality_filter
        if document_filter:
            filter_dict["document_id"] = document_filter

        # 搜索
        results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            collection_name=self.collection_name,
            filter_dict=filter_dict if filter_dict else None,
        )

        # 转换为MultimodalSearchResult
        search_results = []
        for result in results:
            search_results.append(
                MultimodalSearchResult(
                    content=result.text,
                    content_type=result.metadata.get("content_type", "text"),
                    score=result.score,
                    metadata=result.metadata,
                    source=result.metadata.get("document_id", "unknown"),
                )
            )

        self._stats["queries_processed"] += 1

        logger.info(f"Found {len(search_results)} results")

        return search_results

    async def search_by_modality(
        self,
        query: str,
        top_k_per_modality: int = 3,
    ) -> Dict[str, List[MultimodalSearchResult]]:
        """
        按模态分别搜索

        返回每种模态的top-k结果

        Args:
            query: 查询文本
            top_k_per_modality: 每种模态返回的结果数量

        Returns:
            按模态分组的结果
        """
        results = {}

        for modality in ["text", "image", "table"]:
            modality_results = await self.search(
                query=query,
                top_k=top_k_per_modality,
                modality_filter=modality,
            )
            results[modality] = modality_results

        return results

    async def get_document_multimodal_summary(
        self,
        document_id: str,
    ) -> Dict[str, Any]:
        """
        获取文档的多模态摘要

        Args:
            document_id: 文档ID

        Returns:
            文档摘要（包含各模态的统计信息）
        """
        # 搜索文档的所有内容
        all_results = await self.search(
            query="",  # 空查询会返回所有内容
            top_k=1000,  # 足够大的数量
            document_filter=document_id,
        )

        # 按模态分组统计
        summary = {
            "document_id": document_id,
            "total_items": len(all_results),
            "text_chunks": 0,
            "images": 0,
            "tables": 0,
        }

        for result in all_results:
            if result.content_type == "text":
                summary["text_chunks"] += 1
            elif result.content_type == "image":
                summary["images"] += 1
            elif result.content_type == "table":
                summary["tables"] += 1

        return summary

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return self._stats
