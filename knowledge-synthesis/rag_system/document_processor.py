"""
Document Processor
文档处理器 - 文本分块、清理、元数据提取
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import re
import hashlib
import logging

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """文本块"""
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunk_index: int = 0
    total_chunks: int = 1


class DocumentProcessor:
    """
    文档处理器

    功能：
    - 文本清理
    - 智能分块
    - 元数据提取
    - 去重
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_chunk_size: int = 100,
    ):
        """
        初始化文档处理器

        Args:
            chunk_size: 块大小（字符数）
            chunk_overlap: 块重叠（字符数）
            min_chunk_size: 最小块大小
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

        self._stats = {
            "documents_processed": 0,
            "chunks_created": 0,
            "duplicates_removed": 0,
        }

    def process_document(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        document_id: Optional[str] = None,
    ) -> List[TextChunk]:
        """
        处理单个文档

        Args:
            content: 文档内容
            metadata: 元数据
            document_id: 文档ID

        Returns:
            文本块列表
        """
        if not content or not content.strip():
            logger.warning("Empty document content")
            return []

        # 清理文本
        cleaned_content = self._clean_text(content)

        # 分块
        chunks = self._chunk_text(cleaned_content)

        # 创建TextChunk对象
        text_chunks = []
        for i, chunk in enumerate(chunks):
            # 生成chunk ID
            if document_id:
                chunk_id = f"{document_id}_chunk_{i}"
            else:
                chunk_id = self._generate_chunk_id(chunk, i)

            # 合并元数据
            chunk_metadata = {
                **(metadata or {}),
                "chunk_index": i,
                "total_chunks": len(chunks),
                "chunk_size": len(chunk),
            }

            text_chunks.append(TextChunk(
                id=chunk_id,
                content=chunk,
                metadata=chunk_metadata,
                chunk_index=i,
                total_chunks=len(chunks),
            ))

        self._stats["documents_processed"] += 1
        self._stats["chunks_created"] += len(text_chunks)

        logger.info(
            f"Processed document into {len(text_chunks)} chunks "
            f"(avg size: {sum(len(c.content) for c in text_chunks) / len(text_chunks):.0f} chars)"
        )

        return text_chunks

    def process_documents(
        self,
        documents: List[Dict[str, Any]],
    ) -> List[TextChunk]:
        """
        批量处理文档

        Args:
            documents: 文档列表 [{"content": str, "metadata": dict, "id": str}, ...]

        Returns:
            所有文本块
        """
        all_chunks = []

        for doc in documents:
            chunks = self.process_document(
                content=doc.get("content", ""),
                metadata=doc.get("metadata", {}),
                document_id=doc.get("id"),
            )
            all_chunks.extend(chunks)

        # 去重
        all_chunks = self._deduplicate_chunks(all_chunks)

        return all_chunks

    def _clean_text(self, text: str) -> str:
        """清理文本"""
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)

        # 移除特殊字符（保留基本标点）
        # text = re.sub(r'[^\w\s\.\,\!\?\-\:\;]', '', text)

        # 修复句子
        text = re.sub(r'\s+([\.,:;!?])', r'\1', text)

        return text.strip()

    def _chunk_text(self, text: str) -> List[str]:
        """
        智能分块

        策略：
        1. 优先按段落分割
        2. 段落过大按句子分割
        3. 句子过大按字符分割
        4. 保持重叠以保持上下文
        """
        # 按段落分割
        paragraphs = text.split('\n\n')

        chunks = []
        current_chunk = ""

        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue

            # 如果当前块+段落不超过限制，追加
            if len(current_chunk) + len(paragraph) <= self.chunk_size:
                current_chunk += ("\n\n" if current_chunk else "") + paragraph
            else:
                # 保存当前块
                if current_chunk:
                    chunks.append(current_chunk)

                # 段落太大，需要进一步分割
                if len(paragraph) > self.chunk_size:
                    # 按句子分割
                    sentences = self._split_sentences(paragraph)
                    temp_chunk = ""

                    for sentence in sentences:
                        if len(temp_chunk) + len(sentence) <= self.chunk_size:
                            temp_chunk += (" " if temp_chunk else "") + sentence
                        else:
                            if temp_chunk:
                                chunks.append(temp_chunk)
                            temp_chunk = sentence

                    current_chunk = temp_chunk
                else:
                    current_chunk = paragraph

        # 添加最后一块
        if current_chunk and len(current_chunk) >= self.min_chunk_size:
            chunks.append(current_chunk)

        # 添加重叠
        if self.chunk_overlap > 0:
            chunks = self._add_overlap(chunks)

        return chunks

    def _split_sentences(self, text: str) -> List[str]:
        """按句子分割"""
        # 简单的句子分割（基于标点）
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _add_overlap(self, chunks: List[str]) -> List[str]:
        """添加块重叠"""
        if len(chunks) <= 1:
            return chunks

        overlapped_chunks = []

        for i, chunk in enumerate(chunks):
            if i == 0:
                # 第一块，不需要前向重叠
                overlapped_chunks.append(chunk)
            else:
                # 从前一块取后overlap_size字符
                prev_overlap = chunks[i - 1][-self.chunk_overlap:]
                overlapped_chunks.append(prev_overlap + " " + chunk)

        return overlapped_chunks

    def _deduplicate_chunks(self, chunks: List[TextChunk]) -> List[TextChunk]:
        """去除重复块"""
        seen_hashes = set()
        unique_chunks = []

        for chunk in chunks:
            # 计算内容哈希
            content_hash = hashlib.md5(chunk.content.encode()).hexdigest()

            if content_hash not in seen_hashes:
                seen_hashes.add(content_hash)
                unique_chunks.append(chunk)
            else:
                self._stats["duplicates_removed"] += 1

        if self._stats["duplicates_removed"] > 0:
            logger.info(f"Removed {self._stats['duplicates_removed']} duplicate chunks")

        return unique_chunks

    def _generate_chunk_id(self, content: str, index: int) -> str:
        """生成chunk ID"""
        content_hash = hashlib.md5(content.encode()).hexdigest()[:8]
        return f"chunk_{content_hash}_{index}"

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }
