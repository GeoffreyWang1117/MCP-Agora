"""
Hierarchical Retriever
分层检索器 - 结合层次索引和向量搜索
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from enum import Enum
import logging

from ..vector_stores.base_vector_store import BaseVectorStore
from .hierarchical_indexer import (
    HierarchicalIndexer,
    HierarchicalNode,
    IndexLevel,
    SearchContext,
)

logger = logging.getLogger(__name__)


class RetrievalStrategy(Enum):
    """检索策略"""
    DIRECT = "direct"              # 直接在目标层级检索
    TOP_DOWN = "top_down"          # 自顶向下（先搜文档，再细化到块）
    BOTTOM_UP = "bottom_up"        # 自底向上（先搜块，再扩展到章节）
    MULTI_LEVEL = "multi_level"    # 多层级融合检索


@dataclass
class HierarchicalSearchResult:
    """分层搜索结果"""
    node: HierarchicalNode
    score: float
    context: SearchContext
    full_context_text: str
    metadata: Dict[str, Any]


class HierarchicalRetriever:
    """
    分层检索器

    功能：
    - 多策略检索（自顶向下、自底向上等）
    - 上下文扩展
    - 智能层级选择
    - 父子节点融合
    """

    def __init__(
        self,
        hierarchical_indexer: HierarchicalIndexer,
        vector_store: BaseVectorStore,
        embedder,
        collection_name: str = "hierarchical_index",
        default_strategy: RetrievalStrategy = RetrievalStrategy.BOTTOM_UP,
    ):
        """
        初始化分层检索器

        Args:
            hierarchical_indexer: 分层索引器
            vector_store: 向量存储
            embedder: 嵌入生成器
            collection_name: 集合名称
            default_strategy: 默认检索策略
        """
        self.indexer = hierarchical_indexer
        self.vector_store = vector_store
        self.embedder = embedder
        self.collection_name = collection_name
        self.default_strategy = default_strategy

        self._stats = {
            "queries_processed": 0,
            "direct_searches": 0,
            "top_down_searches": 0,
            "bottom_up_searches": 0,
            "multi_level_searches": 0,
        }

        logger.info(
            f"Hierarchical retriever initialized: "
            f"strategy={default_strategy.value}"
        )

    async def search(
        self,
        query: str,
        top_k: int = 5,
        strategy: Optional[RetrievalStrategy] = None,
        target_level: Optional[IndexLevel] = None,
        include_context: bool = True,
    ) -> List[HierarchicalSearchResult]:
        """
        分层搜索

        Args:
            query: 查询文本
            top_k: 返回结果数量
            strategy: 检索策略
            target_level: 目标层级（DIRECT策略时使用）
            include_context: 是否包含上下文

        Returns:
            搜索结果列表
        """
        strategy = strategy or self.default_strategy

        logger.info(
            f"Hierarchical search: query='{query}', "
            f"strategy={strategy.value}, top_k={top_k}"
        )

        self._stats["queries_processed"] += 1

        # 根据策略选择搜索方法
        if strategy == RetrievalStrategy.DIRECT:
            results = await self._search_direct(query, top_k, target_level)
            self._stats["direct_searches"] += 1

        elif strategy == RetrievalStrategy.TOP_DOWN:
            results = await self._search_top_down(query, top_k)
            self._stats["top_down_searches"] += 1

        elif strategy == RetrievalStrategy.BOTTOM_UP:
            results = await self._search_bottom_up(query, top_k)
            self._stats["bottom_up_searches"] += 1

        elif strategy == RetrievalStrategy.MULTI_LEVEL:
            results = await self._search_multi_level(query, top_k)
            self._stats["multi_level_searches"] += 1

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # 如果需要，添加上下文
        if include_context:
            for result in results:
                result.context = self.indexer.get_search_context(result.node.node_id)
                result.full_context_text = self.indexer.get_full_context(result.node.node_id)

        logger.info(f"Found {len(results)} results")

        return results

    async def _search_direct(
        self,
        query: str,
        top_k: int,
        target_level: Optional[IndexLevel],
    ) -> List[HierarchicalSearchResult]:
        """
        直接检索（在指定层级搜索）

        Args:
            query: 查询
            top_k: 结果数量
            target_level: 目标层级

        Returns:
            搜索结果
        """
        target_level = target_level or IndexLevel.CHUNK

        # 生成查询嵌入
        query_embedding = await self.embedder.embed_text(query)

        # 在向量存储中搜索
        filter_dict = {"level": target_level.value}

        vector_results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            collection_name=self.collection_name,
            filter_dict=filter_dict,
        )

        # 转换为HierarchicalSearchResult
        results = []
        for vr in vector_results:
            node_id = vr.metadata.get("node_id")
            node = self.indexer.get_node(node_id)

            if node:
                results.append(
                    HierarchicalSearchResult(
                        node=node,
                        score=vr.score,
                        context=None,  # Will be filled later if needed
                        full_context_text="",
                        metadata=vr.metadata,
                    )
                )

        return results

    async def _search_top_down(
        self,
        query: str,
        top_k: int,
    ) -> List[HierarchicalSearchResult]:
        """
        自顶向下检索

        先在文档/章节级别搜索，然后细化到块级别

        Args:
            query: 查询
            top_k: 结果数量

        Returns:
            搜索结果
        """
        # 步骤1: 在文档级别搜索
        doc_results = await self._search_direct(
            query,
            top_k=3,  # 先找到最相关的几个文档
            target_level=IndexLevel.DOCUMENT,
        )

        # 步骤2: 在这些文档的章节中搜索
        section_candidates = []
        for doc_result in doc_results:
            doc_node = doc_result.node
            # 获取所有子章节
            children = self.indexer.get_children(doc_node.node_id)
            section_candidates.extend(children)

        # 步骤3: 对候选章节进行相似度计算
        query_embedding = await self.embedder.embed_text(query)

        from ..retrieval.similarity import cosine_similarity

        section_scores = []
        for section in section_candidates:
            if section.embedding:
                score = cosine_similarity(query_embedding, section.embedding)
                section_scores.append((score, section))

        # 排序并选择top章节
        section_scores.sort(reverse=True, key=lambda x: x[0])
        top_sections = section_scores[:min(3, len(section_scores))]

        # 步骤4: 在选中的章节中搜索块
        chunk_results = []
        for score, section in top_sections:
            chunks = self.indexer.get_children(section.node_id)

            for chunk in chunks:
                if chunk.embedding:
                    chunk_score = cosine_similarity(query_embedding, chunk.embedding)
                    chunk_results.append(
                        HierarchicalSearchResult(
                            node=chunk,
                            score=chunk_score,
                            context=None,
                            full_context_text="",
                            metadata={
                                "section_score": score,
                                "section_id": section.node_id,
                            },
                        )
                    )

        # 排序并返回top-k
        chunk_results.sort(reverse=True, key=lambda x: x.score)

        return chunk_results[:top_k]

    async def _search_bottom_up(
        self,
        query: str,
        top_k: int,
    ) -> List[HierarchicalSearchResult]:
        """
        自底向上检索

        先在块级别搜索，然后扩展到章节和文档上下文

        Args:
            query: 查询
            top_k: 结果数量

        Returns:
            搜索结果
        """
        # 步骤1: 在块级别搜索
        chunk_results = await self._search_direct(
            query,
            top_k=top_k * 2,  # 搜索更多候选，然后重新排序
            target_level=IndexLevel.CHUNK,
        )

        # 步骤2: 扩展上下文并重新评分
        query_embedding = await self.embedder.embed_text(query)

        from ..retrieval.similarity import cosine_similarity

        enhanced_results = []

        for chunk_result in chunk_results:
            chunk_node = chunk_result.node

            # 获取父节点（章节）
            parent = self.indexer.get_parent(chunk_node.node_id)

            # 获取兄弟节点
            siblings = self.indexer.get_siblings(chunk_node.node_id)

            # 计算增强分数（结合父节点和兄弟节点）
            enhanced_score = chunk_result.score

            # 如果父节点相关，增加分数
            if parent and parent.embedding:
                parent_score = cosine_similarity(query_embedding, parent.embedding)
                enhanced_score += parent_score * 0.3  # 父节点权重30%

            # 如果兄弟节点相关，增加分数
            for sibling in siblings:
                if sibling.embedding:
                    sibling_score = cosine_similarity(query_embedding, sibling.embedding)
                    enhanced_score += sibling_score * 0.1  # 每个兄弟节点权重10%

            chunk_result.score = enhanced_score
            chunk_result.metadata["original_score"] = chunk_result.score
            chunk_result.metadata["parent_boost"] = parent is not None

            enhanced_results.append(chunk_result)

        # 重新排序
        enhanced_results.sort(reverse=True, key=lambda x: x.score)

        return enhanced_results[:top_k]

    async def _search_multi_level(
        self,
        query: str,
        top_k: int,
    ) -> List[HierarchicalSearchResult]:
        """
        多层级融合检索

        同时在多个层级搜索，然后融合结果

        Args:
            query: 查询
            top_k: 结果数量

        Returns:
            搜索结果
        """
        query_embedding = await self.embedder.embed_text(query)

        # 在所有层级搜索
        all_results = []

        for level in [IndexLevel.SECTION, IndexLevel.CHUNK]:
            level_results = await self._search_direct(
                query,
                top_k=top_k,
                target_level=level,
            )

            # 为不同层级设置权重
            level_weight = {
                IndexLevel.DOCUMENT: 0.5,
                IndexLevel.SECTION: 0.7,
                IndexLevel.CHUNK: 1.0,
            }.get(level, 1.0)

            for result in level_results:
                result.score *= level_weight
                result.metadata["level_weight"] = level_weight

            all_results.extend(level_results)

        # 去重（同一节点在不同层级可能被检索到）
        seen_nodes = set()
        unique_results = []

        for result in all_results:
            if result.node.node_id not in seen_nodes:
                seen_nodes.add(result.node.node_id)
                unique_results.append(result)

        # 排序并返回top-k
        unique_results.sort(reverse=True, key=lambda x: x.score)

        return unique_results[:top_k]

    async def index_document_hierarchically(
        self,
        document_id: str,
        full_text: str,
        sections: Optional[List[tuple]] = None,
        summarizer=None,
    ) -> HierarchicalNode:
        """
        分层索引文档并存储到向量数据库

        Args:
            document_id: 文档ID
            full_text: 完整文档
            sections: 章节列表
            summarizer: 摘要生成器

        Returns:
            文档根节点
        """
        # 使用hierarchical indexer创建层次结构
        doc_node = await self.indexer.index_document(
            document_id=document_id,
            full_text=full_text,
            sections=sections,
            embedder=self.embedder,
            summarizer=summarizer,
        )

        # 将所有节点的嵌入存储到向量数据库
        await self._store_nodes_to_vector_db(document_id)

        logger.info(f"Document {document_id} indexed hierarchically and stored")

        return doc_node

    async def _store_nodes_to_vector_db(self, document_id: str):
        """将节点存储到向量数据库"""

        # 获取所有节点
        all_nodes = []
        for level in IndexLevel:
            nodes = self.indexer.get_nodes_by_level(level)
            all_nodes.extend([n for n in nodes if n.metadata.get("document_id") == document_id])

        if not all_nodes:
            return

        # 准备数据
        ids = []
        embeddings = []
        texts = []
        metadatas = []

        for node in all_nodes:
            if node.embedding is None:
                continue

            ids.append(node.node_id)
            embeddings.append(node.embedding)

            # 使用摘要（如果有）或内容前500字符
            text = node.summary if node.summary else node.content[:500]
            texts.append(text)

            metadatas.append({
                **node.metadata,
                "node_id": node.node_id,
                "level": node.level.value,
                "has_parent": node.has_parent,
                "has_children": node.has_children,
            })

        # 批量存储
        if ids:
            await self.vector_store.add_texts(
                texts=texts,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids,
                collection_name=self.collection_name,
            )

            logger.info(f"Stored {len(ids)} nodes to vector database")

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "indexer_stats": self.indexer.get_stats(),
        }
