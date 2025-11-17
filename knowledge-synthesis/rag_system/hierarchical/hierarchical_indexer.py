"""
Hierarchical Document Indexer
分层文档索引器 - 支持多层次检索（文档→章节→段落→句子）
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum
import logging
import hashlib

logger = logging.getLogger(__name__)


class IndexLevel(Enum):
    """索引层级"""
    DOCUMENT = "document"  # 文档级
    SECTION = "section"    # 章节级
    CHUNK = "chunk"        # 块级
    SENTENCE = "sentence"  # 句子级


@dataclass
class HierarchicalNode:
    """层次节点"""
    node_id: str
    level: IndexLevel
    content: str
    summary: Optional[str] = None
    embedding: Optional[List[float]] = None
    parent_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_children(self) -> bool:
        return len(self.children_ids) > 0

    @property
    def has_parent(self) -> bool:
        return self.parent_id is not None


@dataclass
class SearchContext:
    """搜索上下文 - 包含节点及其父节点/子节点"""
    node: HierarchicalNode
    parent: Optional[HierarchicalNode] = None
    children: List[HierarchicalNode] = field(default_factory=list)
    siblings: List[HierarchicalNode] = field(default_factory=list)


class HierarchicalIndexer:
    """
    分层文档索引器

    功能：
    - 多层次文档结构
    - 父子节点关系
    - 上下文扩展检索
    - 智能层级选择
    """

    def __init__(
        self,
        use_summaries: bool = True,
        max_summary_length: int = 200,
    ):
        """
        初始化分层索引器

        Args:
            use_summaries: 是否为每个节点生成摘要
            max_summary_length: 摘要最大长度
        """
        self.use_summaries = use_summaries
        self.max_summary_length = max_summary_length

        # 存储所有节点
        self._nodes: Dict[str, HierarchicalNode] = {}

        # 按层级索引节点
        self._level_index: Dict[IndexLevel, List[str]] = {
            level: [] for level in IndexLevel
        }

        self._stats = {
            "documents_indexed": 0,
            "sections_created": 0,
            "chunks_created": 0,
            "sentences_created": 0,
        }

        logger.info(
            f"Hierarchical indexer initialized: "
            f"use_summaries={use_summaries}"
        )

    def _generate_node_id(self, level: IndexLevel, content: str, parent_id: Optional[str] = None) -> str:
        """生成节点ID"""
        hash_input = f"{level.value}:{content[:100]}:{parent_id or ''}"
        hash_value = hashlib.md5(hash_input.encode()).hexdigest()[:12]
        return f"{level.value}_{hash_value}"

    async def index_document(
        self,
        document_id: str,
        full_text: str,
        sections: Optional[List[Tuple[str, str]]] = None,
        embedder=None,
        summarizer=None,
    ) -> HierarchicalNode:
        """
        索引文档（创建完整的层次结构）

        Args:
            document_id: 文档ID
            full_text: 完整文档文本
            sections: 章节列表 [(title, content), ...]
            embedder: 嵌入生成器
            summarizer: 摘要生成器（LLM）

        Returns:
            文档根节点
        """
        logger.info(f"Indexing document hierarchically: {document_id}")

        # 1. 创建文档级节点
        doc_summary = None
        if self.use_summaries and summarizer:
            doc_summary = await self._generate_summary(full_text, summarizer)

        doc_node = HierarchicalNode(
            node_id=document_id,
            level=IndexLevel.DOCUMENT,
            content=full_text,
            summary=doc_summary,
            metadata={"document_id": document_id},
        )

        # 生成文档级嵌入（使用摘要或全文）
        if embedder:
            embed_text = doc_summary if doc_summary else full_text[:1000]
            doc_node.embedding = await embedder.embed_text(embed_text)

        self._add_node(doc_node)
        self._stats["documents_indexed"] += 1

        # 2. 如果提供了章节，创建章节级节点
        if sections:
            for section_title, section_content in sections:
                await self._index_section(
                    document_id=document_id,
                    section_title=section_title,
                    section_content=section_content,
                    embedder=embedder,
                    summarizer=summarizer,
                )
        else:
            # 如果没有明确的章节，直接对全文进行分块
            await self._index_section(
                document_id=document_id,
                section_title="Full Document",
                section_content=full_text,
                embedder=embedder,
                summarizer=summarizer,
            )

        logger.info(
            f"Document indexed: {document_id} with "
            f"{len(doc_node.children_ids)} sections"
        )

        return doc_node

    async def _index_section(
        self,
        document_id: str,
        section_title: str,
        section_content: str,
        embedder,
        summarizer,
    ) -> HierarchicalNode:
        """索引章节"""

        # 创建章节节点
        section_summary = None
        if self.use_summaries and summarizer:
            section_summary = await self._generate_summary(section_content, summarizer)

        section_id = self._generate_node_id(
            IndexLevel.SECTION,
            section_content,
            document_id,
        )

        section_node = HierarchicalNode(
            node_id=section_id,
            level=IndexLevel.SECTION,
            content=section_content,
            summary=section_summary,
            parent_id=document_id,
            metadata={
                "document_id": document_id,
                "section_title": section_title,
            },
        )

        if embedder:
            embed_text = section_summary if section_summary else section_content[:500]
            section_node.embedding = await embedder.embed_text(embed_text)

        self._add_node(section_node)

        # 更新父节点的children_ids
        if document_id in self._nodes:
            self._nodes[document_id].children_ids.append(section_id)

        self._stats["sections_created"] += 1

        # 将章节分成块
        chunks = self._split_into_chunks(section_content)

        for i, chunk_text in enumerate(chunks):
            await self._index_chunk(
                section_id=section_id,
                chunk_text=chunk_text,
                chunk_index=i,
                document_id=document_id,
                embedder=embedder,
            )

        return section_node

    async def _index_chunk(
        self,
        section_id: str,
        chunk_text: str,
        chunk_index: int,
        document_id: str,
        embedder,
    ) -> HierarchicalNode:
        """索引文本块"""

        chunk_id = self._generate_node_id(
            IndexLevel.CHUNK,
            chunk_text,
            section_id,
        )

        chunk_node = HierarchicalNode(
            node_id=chunk_id,
            level=IndexLevel.CHUNK,
            content=chunk_text,
            parent_id=section_id,
            metadata={
                "document_id": document_id,
                "section_id": section_id,
                "chunk_index": chunk_index,
            },
        )

        if embedder:
            chunk_node.embedding = await embedder.embed_text(chunk_text)

        self._add_node(chunk_node)

        # 更新父节点
        if section_id in self._nodes:
            self._nodes[section_id].children_ids.append(chunk_id)

        self._stats["chunks_created"] += 1

        return chunk_node

    def _split_into_chunks(
        self,
        text: str,
        chunk_size: int = 512,
        overlap: int = 50,
    ) -> List[str]:
        """
        将文本分成块

        Args:
            text: 文本内容
            chunk_size: 块大小（字符）
            overlap: 重叠大小

        Returns:
            文本块列表
        """
        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size

            # 尝试在句子边界处分割
            if end < len(text):
                # 查找最近的句号、问号或感叹号
                for punct in ['. ', '? ', '! ', '。', '？', '！']:
                    punct_pos = text.rfind(punct, start, end)
                    if punct_pos != -1:
                        end = punct_pos + len(punct)
                        break

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            start = end - overlap

        return chunks

    async def _generate_summary(
        self,
        text: str,
        summarizer,
    ) -> str:
        """
        生成文本摘要

        Args:
            text: 文本内容
            summarizer: LLM适配器

        Returns:
            摘要文本
        """
        if not summarizer:
            # 如果没有summarizer，使用简单截断
            return text[:self.max_summary_length] + "..."

        # 使用LLM生成摘要
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant that creates concise summaries."
            },
            {
                "role": "user",
                "content": f"Summarize the following text in {self.max_summary_length} characters or less:\n\n{text[:2000]}"
            }
        ]

        try:
            response = await summarizer.complete(messages)
            summary = response.content[:self.max_summary_length]
            return summary
        except Exception as e:
            logger.warning(f"Failed to generate summary: {e}")
            return text[:self.max_summary_length] + "..."

    def _add_node(self, node: HierarchicalNode):
        """添加节点到索引"""
        self._nodes[node.node_id] = node
        self._level_index[node.level].append(node.node_id)

    def get_node(self, node_id: str) -> Optional[HierarchicalNode]:
        """获取节点"""
        return self._nodes.get(node_id)

    def get_parent(self, node_id: str) -> Optional[HierarchicalNode]:
        """获取父节点"""
        node = self.get_node(node_id)
        if node and node.parent_id:
            return self.get_node(node.parent_id)
        return None

    def get_children(self, node_id: str) -> List[HierarchicalNode]:
        """获取子节点"""
        node = self.get_node(node_id)
        if not node:
            return []

        return [
            self.get_node(child_id)
            for child_id in node.children_ids
            if child_id in self._nodes
        ]

    def get_siblings(self, node_id: str) -> List[HierarchicalNode]:
        """获取兄弟节点"""
        node = self.get_node(node_id)
        if not node or not node.parent_id:
            return []

        parent = self.get_parent(node_id)
        if not parent:
            return []

        siblings = []
        for sibling_id in parent.children_ids:
            if sibling_id != node_id and sibling_id in self._nodes:
                siblings.append(self._nodes[sibling_id])

        return siblings

    def get_search_context(self, node_id: str) -> SearchContext:
        """
        获取搜索上下文（节点 + 父节点 + 子节点 + 兄弟节点）

        Args:
            node_id: 节点ID

        Returns:
            搜索上下文
        """
        node = self.get_node(node_id)
        if not node:
            raise ValueError(f"Node not found: {node_id}")

        return SearchContext(
            node=node,
            parent=self.get_parent(node_id),
            children=self.get_children(node_id),
            siblings=self.get_siblings(node_id),
        )

    def get_full_context(self, node_id: str) -> str:
        """
        获取节点的完整上下文

        包括：父节点摘要 + 节点内容 + 子节点摘要

        Args:
            node_id: 节点ID

        Returns:
            完整上下文文本
        """
        context = self.get_search_context(node_id)

        parts = []

        # 添加父节点摘要（提供高层次上下文）
        if context.parent:
            parent_text = context.parent.summary or context.parent.content[:200]
            parts.append(f"[Context from parent]: {parent_text}")

        # 添加节点自身内容
        parts.append(context.node.content)

        # 添加子节点摘要（如果有）
        if context.children:
            child_summaries = []
            for child in context.children[:3]:  # 限制为前3个子节点
                child_text = child.summary or child.content[:100]
                child_summaries.append(child_text)

            if child_summaries:
                parts.append(f"[Related content]: {' | '.join(child_summaries)}")

        return "\n\n".join(parts)

    def get_nodes_by_level(self, level: IndexLevel) -> List[HierarchicalNode]:
        """获取指定层级的所有节点"""
        node_ids = self._level_index.get(level, [])
        return [self._nodes[nid] for nid in node_ids if nid in self._nodes]

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "total_nodes": len(self._nodes),
            "nodes_by_level": {
                level.value: len(self._level_index[level])
                for level in IndexLevel
            },
        }
