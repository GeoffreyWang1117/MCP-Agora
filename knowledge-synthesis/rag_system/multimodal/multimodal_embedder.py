"""
Multimodal Embedder for RAG System
多模态嵌入生成器 - 为文本、图片、表格生成统一的嵌入向量
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Union
import logging
import asyncio

from ..embeddings.base_embedder import BaseEmbedder
from .image_processor import ImageDescription
from .table_extractor import ExtractedTable

logger = logging.getLogger(__name__)


@dataclass
class MultimodalEmbedding:
    """多模态嵌入"""
    content_id: str
    content_type: str  # "text", "image", "table"
    embedding: List[float]
    metadata: Dict[str, Any]
    text_representation: str  # 用于检索的文本表示


class MultimodalEmbedder:
    """
    多模态嵌入生成器

    功能：
    - 为文本、图片、表格生成嵌入
    - 统一的嵌入空间
    - 支持多种嵌入策略
    """

    def __init__(
        self,
        text_embedder: BaseEmbedder,
        use_contrastive_learning: bool = False,
    ):
        """
        初始化多模态嵌入器

        Args:
            text_embedder: 文本嵌入器
            use_contrastive_learning: 是否使用对比学习（CLIP-style）
        """
        self.text_embedder = text_embedder
        self.use_contrastive_learning = use_contrastive_learning

        self._stats = {
            "text_embeddings": 0,
            "image_embeddings": 0,
            "table_embeddings": 0,
        }

        logger.info(
            f"Multimodal embedder initialized: "
            f"contrastive={use_contrastive_learning}"
        )

    async def embed_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MultimodalEmbedding:
        """
        生成文本嵌入

        Args:
            text: 文本内容
            metadata: 元数据

        Returns:
            多模态嵌入
        """
        embedding = await self.text_embedder.embed_text(text)

        self._stats["text_embeddings"] += 1

        return MultimodalEmbedding(
            content_id=metadata.get("id", "text_unknown"),
            content_type="text",
            embedding=embedding,
            metadata=metadata or {},
            text_representation=text,
        )

    async def embed_image(
        self,
        image_desc: ImageDescription,
    ) -> MultimodalEmbedding:
        """
        生成图片嵌入

        策略：将图片描述和标题转换为文本，然后生成嵌入

        Args:
            image_desc: 图片描述对象

        Returns:
            多模态嵌入
        """
        # 构建文本表示
        text_parts = []

        if image_desc.caption:
            text_parts.append(f"Image Caption: {image_desc.caption}")

        text_parts.append(f"Image Description: {image_desc.description}")
        text_parts.append(f"Image Type: {image_desc.image_type}")

        text_representation = "\n".join(text_parts)

        # 生成嵌入
        embedding = await self.text_embedder.embed_text(text_representation)

        self._stats["image_embeddings"] += 1

        return MultimodalEmbedding(
            content_id=image_desc.image_id,
            content_type="image",
            embedding=embedding,
            metadata={
                **image_desc.metadata,
                "page_number": image_desc.page_number,
                "image_type": image_desc.image_type,
                "caption": image_desc.caption,
            },
            text_representation=text_representation,
        )

    async def embed_table(
        self,
        table: ExtractedTable,
    ) -> MultimodalEmbedding:
        """
        生成表格嵌入

        策略：使用表格的文本表示生成嵌入

        Args:
            table: 提取的表格

        Returns:
            多模态嵌入
        """
        # 构建文本表示
        text_parts = []

        if table.caption:
            text_parts.append(f"Table Caption: {table.caption}")

        text_parts.append(table.text_representation)

        text_representation = "\n".join(text_parts)

        # 生成嵌入
        embedding = await self.text_embedder.embed_text(text_representation)

        self._stats["table_embeddings"] += 1

        return MultimodalEmbedding(
            content_id=table.table_id,
            content_type="table",
            embedding=embedding,
            metadata={
                **table.metadata,
                "page_number": table.page_number,
                "num_rows": len(table.rows),
                "num_columns": len(table.headers),
                "caption": table.caption,
            },
            text_representation=text_representation,
        )

    async def embed_batch(
        self,
        items: List[Union[str, ImageDescription, ExtractedTable]],
        metadata_list: Optional[List[Dict[str, Any]]] = None,
    ) -> List[MultimodalEmbedding]:
        """
        批量生成嵌入

        Args:
            items: 要嵌入的项目列表（文本、图片或表格）
            metadata_list: 元数据列表（仅用于文本）

        Returns:
            多模态嵌入列表
        """
        tasks = []

        for i, item in enumerate(items):
            metadata = metadata_list[i] if metadata_list else {}

            if isinstance(item, str):
                tasks.append(self.embed_text(item, metadata))
            elif isinstance(item, ImageDescription):
                tasks.append(self.embed_image(item))
            elif isinstance(item, ExtractedTable):
                tasks.append(self.embed_table(item))
            else:
                logger.warning(f"Unknown item type: {type(item)}")

        embeddings = await asyncio.gather(*tasks)

        return embeddings

    async def embed_document_with_multimodal(
        self,
        text_chunks: List[str],
        images: List[ImageDescription],
        tables: List[ExtractedTable],
        chunk_metadata: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, List[MultimodalEmbedding]]:
        """
        为整个文档（包含文本、图片、表格）生成嵌入

        Args:
            text_chunks: 文本块列表
            images: 图片描述列表
            tables: 表格列表
            chunk_metadata: 文本块元数据

        Returns:
            包含所有类型嵌入的字典
        """
        logger.info(
            f"Embedding multimodal document: "
            f"{len(text_chunks)} text chunks, "
            f"{len(images)} images, "
            f"{len(tables)} tables"
        )

        # 并行生成所有嵌入
        text_embeddings_task = asyncio.create_task(
            self.embed_batch(text_chunks, chunk_metadata)
        )

        image_embeddings_task = asyncio.create_task(
            self.embed_batch(images)
        )

        table_embeddings_task = asyncio.create_task(
            self.embed_batch(tables)
        )

        text_embeddings, image_embeddings, table_embeddings = await asyncio.gather(
            text_embeddings_task,
            image_embeddings_task,
            table_embeddings_task,
        )

        logger.info(
            f"Generated {len(text_embeddings)} text, "
            f"{len(image_embeddings)} image, "
            f"{len(table_embeddings)} table embeddings"
        )

        return {
            "text": text_embeddings,
            "images": image_embeddings,
            "tables": table_embeddings,
        }

    async def cross_modal_search(
        self,
        query: str,
        multimodal_embeddings: Dict[str, List[MultimodalEmbedding]],
        top_k: int = 5,
    ) -> List[MultimodalEmbedding]:
        """
        跨模态搜索

        使用文本查询搜索所有模态的内容

        Args:
            query: 文本查询
            multimodal_embeddings: 所有模态的嵌入
            top_k: 返回结果数量

        Returns:
            最相关的多模态嵌入
        """
        # 生成查询嵌入
        query_embedding = await self.text_embedder.embed_text(query)

        # 收集所有嵌入
        all_embeddings = []
        for content_type, embeddings in multimodal_embeddings.items():
            all_embeddings.extend(embeddings)

        # 计算相似度
        from ..retrieval.similarity import cosine_similarity

        similarities = []
        for emb in all_embeddings:
            sim = cosine_similarity(query_embedding, emb.embedding)
            similarities.append((sim, emb))

        # 排序并返回top-k
        similarities.sort(reverse=True, key=lambda x: x[0])

        top_results = [emb for _, emb in similarities[:top_k]]

        logger.info(
            f"Cross-modal search: found {len(top_results)} results "
            f"from {len(all_embeddings)} total embeddings"
        )

        return top_results

    def filter_by_modality(
        self,
        embeddings: List[MultimodalEmbedding],
        modality: str,
    ) -> List[MultimodalEmbedding]:
        """
        按模态过滤嵌入

        Args:
            embeddings: 嵌入列表
            modality: 模态类型（"text", "image", "table"）

        Returns:
            过滤后的嵌入列表
        """
        return [
            emb for emb in embeddings
            if emb.content_type == modality
        ]

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return self._stats
