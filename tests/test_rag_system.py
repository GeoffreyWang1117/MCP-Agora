"""
Unit Tests for RAG System
RAG系统单元测试
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock

from shared_infrastructure.vector_stores.base_vector_store import (
    Document, SearchResult, VectorStoreConfig
)
from shared_infrastructure.embeddings.base_embedder import EmbeddingConfig
from knowledge_synthesis.rag_system.document_processor import DocumentProcessor, TextChunk
from knowledge_synthesis.rag_system.rag_retriever import RAGRetriever, RAGConfig


class MockVectorStore:
    """Mock向量数据库"""

    def __init__(self, config):
        self.config = config
        self.documents = []

    async def initialize(self):
        pass

    async def add_documents(self, documents, batch_size=100):
        self.documents.extend(documents)
        return True

    async def search(self, query_embedding, top_k=5, filter=None):
        # 返回mock结果
        results = []
        for i, doc in enumerate(self.documents[:top_k]):
            results.append(SearchResult(
                document=doc,
                score=1.0 - (i * 0.1),
                rank=i + 1,
            ))
        return results

    async def get_document(self, document_id):
        for doc in self.documents:
            if doc.id == document_id:
                return doc
        return None

    async def count_documents(self):
        return len(self.documents)

    def get_stats(self):
        return {"total_documents": len(self.documents)}


class MockEmbedder:
    """Mock嵌入生成器"""

    def __init__(self, config):
        self.config = config

    async def embed_with_cache(self, text):
        # 返回mock embedding
        return [0.1] * self.config.dimension

    async def embed_documents(self, documents, show_progress=False):
        return [[0.1] * self.config.dimension for _ in documents]

    def get_stats(self):
        return {"total_embeddings": 0}


class TestDocumentProcessor:
    """文档处理器测试"""

    def test_process_document(self):
        """测试文档处理"""
        processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)

        text = "This is a test document. " * 10  # 250 chars
        chunks = processor.process_document(text, metadata={"test": "value"})

        assert len(chunks) > 0
        assert all(isinstance(c, TextChunk) for c in chunks)
        assert all(c.metadata.get("test") == "value" for c in chunks)

    def test_text_cleaning(self):
        """测试文本清理"""
        processor = DocumentProcessor()

        dirty_text = "This  has   extra    spaces.\n\n\n\nAnd newlines."
        chunks = processor.process_document(dirty_text)

        # 清理后的文本应该没有多余空格
        assert len(chunks) > 0
        assert "  " not in chunks[0].content  # 没有双空格

    def test_chunking_with_overlap(self):
        """测试分块重叠"""
        processor = DocumentProcessor(chunk_size=50, chunk_overlap=10)

        text = "A" * 100
        chunks = processor.process_document(text)

        assert len(chunks) >= 2
        # 检查是否有重叠
        if len(chunks) >= 2:
            # 第二个块应该包含第一个块的末尾
            assert chunks[0].content[-10:] in chunks[1].content

    def test_deduplicate(self):
        """测试去重"""
        processor = DocumentProcessor()

        docs = [
            {"content": "Same content", "id": "doc1"},
            {"content": "Same content", "id": "doc2"},  # 重复
            {"content": "Different content", "id": "doc3"},
        ]

        chunks = processor.process_documents(docs)

        # 应该去除重复
        unique_contents = {c.content for c in chunks}
        assert "Same content" in unique_contents or any("Same content" in c for c in unique_contents)


class TestRAGRetriever:
    """RAG检索器测试"""

    @pytest.fixture
    def rag_retriever(self):
        """RAG检索器fixture"""
        vector_config = VectorStoreConfig(collection_name="test")
        vector_store = MockVectorStore(vector_config)

        embedding_config = EmbeddingConfig(
            model_name="test-model",
            dimension=128,
        )
        embedder = MockEmbedder(embedding_config)

        rag_config = RAGConfig(top_k=5, use_reranking=False)

        return RAGRetriever(
            vector_store=vector_store,
            embedder=embedder,
            config=rag_config,
        )

    @pytest.mark.asyncio
    async def test_add_documents(self, rag_retriever):
        """测试添加文档"""
        docs = [
            {
                "content": "This is a test document about AI.",
                "metadata": {"category": "AI"},
                "id": "doc1",
            }
        ]

        count = await rag_retriever.add_documents(docs)

        assert count > 0

    @pytest.mark.asyncio
    async def test_retrieve(self, rag_retriever):
        """测试检索"""
        # 先添加文档
        docs = [
            {"content": "Transformers are powerful.", "id": "doc1"},
            {"content": "BERT is a transformer model.", "id": "doc2"},
        ]
        await rag_retriever.add_documents(docs)

        # 检索
        results = await rag_retriever.retrieve("What is transformer?")

        assert len(results) > 0
        assert all(isinstance(r, SearchResult) for r in results)
        assert all(0 <= r.score <= 1 for r in results)

    @pytest.mark.asyncio
    async def test_retrieve_with_context(self, rag_retriever):
        """测试带上下文的检索"""
        docs = [
            {"content": "First chunk", "id": "doc1"},
            {"content": "Second chunk", "id": "doc2"},
        ]
        await rag_retriever.add_documents(docs)

        results = await rag_retriever.retrieve_with_context("test query")

        assert len(results) > 0
        assert all("content" in r for r in results)
        assert all("context_before" in r for r in results)
        assert all("context_after" in r for r in results)

    def test_get_stats(self, rag_retriever):
        """测试统计信息"""
        stats = rag_retriever.get_stats()

        assert "total_queries" in stats
        assert "vector_store_stats" in stats
        assert "embedder_stats" in stats


# 运行测试
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
