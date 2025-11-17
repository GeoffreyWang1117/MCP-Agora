"""
Tests for Multimodal RAG System
多模态RAG系统测试
"""

import pytest
import asyncio
from pathlib import Path
import sys

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from knowledge_synthesis.rag_system.multimodal import (
    ImageProcessor,
    ImageDescription,
    TableExtractor,
    ExtractedTable,
    MultimodalEmbedder,
)
from knowledge_synthesis.rag_system.multimodal.multimodal_rag_retriever import (
    MultimodalRAGRetriever,
)
from shared_infrastructure.embeddings.sentence_transformer_embedder import (
    SentenceTransformerEmbedder,
)
from shared_infrastructure.vector_stores.chroma_store import ChromaVectorStore


@pytest.fixture
def image_processor():
    """创建图片处理器"""
    return ImageProcessor(use_vision_model=False)  # 不使用视觉模型以便测试


@pytest.fixture
def table_extractor():
    """创建表格提取器"""
    return TableExtractor()


@pytest.fixture
async def multimodal_embedder():
    """创建多模态嵌入器"""
    embedder = SentenceTransformerEmbedder()
    return MultimodalEmbedder(text_embedder=embedder)


@pytest.fixture
def sample_image_description():
    """创建示例图片描述"""
    return ImageDescription(
        image_id="img_001",
        page_number=1,
        description="A diagram showing the system architecture with three layers: frontend, backend, and database.",
        caption="Figure 1: System Architecture",
        image_type="diagram",
        metadata={"width": 800, "height": 600},
    )


@pytest.fixture
def sample_table():
    """创建示例表格"""
    return ExtractedTable(
        table_id="table_001",
        page_number=2,
        caption="Table 1: Experimental Results",
        headers=["Method", "Accuracy", "F1-Score"],
        rows=[
            ["Baseline", "0.85", "0.83"],
            ["Proposed", "0.92", "0.90"],
        ],
        text_representation="Table with columns: Method, Accuracy, F1-Score\nRow 1: Method: Baseline, Accuracy: 0.85, F1-Score: 0.83\nRow 2: Method: Proposed, Accuracy: 0.92, F1-Score: 0.90",
    )


class TestImageProcessor:
    """测试图片处理器"""

    def test_initialization(self, image_processor):
        """测试初始化"""
        assert image_processor is not None
        assert not image_processor.use_vision_model

    def test_extract_caption(self, image_processor):
        """测试标题提取"""
        text = "Some text here.\nFigure 1: This is a test figure showing the results.\nMore text."

        caption = image_processor.extract_caption(text)
        assert caption == "This is a test figure showing the results."

    def test_extract_caption_variations(self, image_processor):
        """测试不同格式的标题"""
        test_cases = [
            ("Fig. 2: Test image", "Test image"),
            ("Image 3: Another test", "Another test"),
            ("Diagram 4: System flow", "System flow"),
        ]

        for text, expected in test_cases:
            caption = image_processor.extract_caption(text)
            assert caption == expected

    def test_classify_image_type(self, image_processor):
        """测试图片分类"""
        test_cases = [
            ("This is a bar chart showing the data", "Chart", "chart"),
            ("This diagram shows the architecture", "Diagram", "diagram"),
            ("Screenshot of the user interface", "Screenshot", "screenshot"),
            ("A random image", "Random", "figure"),
        ]

        for description, caption, expected_type in test_cases:
            image_type = image_processor.classify_image_type(description, caption)
            assert image_type == expected_type

    def test_stats_tracking(self, image_processor):
        """测试统计跟踪"""
        stats = image_processor.get_stats()
        assert "images_processed" in stats
        assert "descriptions_generated" in stats
        assert "captions_extracted" in stats


class TestTableExtractor:
    """测试表格提取器"""

    def test_initialization(self, table_extractor):
        """测试初始化"""
        assert table_extractor is not None

    def test_table_to_text(self, table_extractor):
        """测试表格转文本"""
        headers = ["Name", "Age", "City"]
        rows = [
            ["Alice", "30", "NYC"],
            ["Bob", "25", "LA"],
        ]

        text = table_extractor._table_to_text(headers, rows)

        assert "Table with columns: Name, Age, City" in text
        assert "Row 1:" in text
        assert "Alice" in text
        assert "Bob" in text

    def test_table_to_text_truncation(self, table_extractor):
        """测试表格截断（超过10行）"""
        headers = ["Col1", "Col2"]
        rows = [[f"val{i}_1", f"val{i}_2"] for i in range(15)]

        text = table_extractor._table_to_text(headers, rows)

        assert "Row 10:" in text
        assert "... and 5 more rows" in text

    def test_extract_caption(self, table_extractor):
        """测试表格标题提取"""
        text = "Some text.\nTable 1: Performance comparison across models.\nMore text."

        caption = table_extractor.extract_caption(text)
        assert caption == "Performance comparison across models."

    def test_stats_tracking(self, table_extractor):
        """测试统计跟踪"""
        stats = table_extractor.get_stats()
        assert "tables_extracted" in stats
        assert "rows_extracted" in stats


class TestMultimodalEmbedder:
    """测试多模态嵌入器"""

    @pytest.mark.asyncio
    async def test_initialization(self, multimodal_embedder):
        """测试初始化"""
        embedder = await multimodal_embedder
        assert embedder is not None
        assert embedder.text_embedder is not None

    @pytest.mark.asyncio
    async def test_embed_text(self, multimodal_embedder):
        """测试文本嵌入"""
        embedder = await multimodal_embedder

        embedding = await embedder.embed_text(
            "This is a test sentence.",
            metadata={"id": "test_001"},
        )

        assert embedding.content_type == "text"
        assert embedding.content_id == "test_001"
        assert len(embedding.embedding) > 0
        assert embedding.text_representation == "This is a test sentence."

    @pytest.mark.asyncio
    async def test_embed_image(self, multimodal_embedder, sample_image_description):
        """测试图片嵌入"""
        embedder = await multimodal_embedder

        embedding = await embedder.embed_image(sample_image_description)

        assert embedding.content_type == "image"
        assert embedding.content_id == "img_001"
        assert len(embedding.embedding) > 0
        assert "Figure 1: System Architecture" in embedding.text_representation
        assert "diagram" in embedding.text_representation

    @pytest.mark.asyncio
    async def test_embed_table(self, multimodal_embedder, sample_table):
        """测试表格嵌入"""
        embedder = await multimodal_embedder

        embedding = await embedder.embed_table(sample_table)

        assert embedding.content_type == "table"
        assert embedding.content_id == "table_001"
        assert len(embedding.embedding) > 0
        assert "Experimental Results" in embedding.text_representation
        assert embedding.metadata["num_rows"] == 2
        assert embedding.metadata["num_columns"] == 3

    @pytest.mark.asyncio
    async def test_embed_batch(
        self,
        multimodal_embedder,
        sample_image_description,
        sample_table,
    ):
        """测试批量嵌入"""
        embedder = await multimodal_embedder

        items = [
            "Text chunk 1",
            sample_image_description,
            "Text chunk 2",
            sample_table,
        ]

        embeddings = await embedder.embed_batch(items, [{"id": "t1"}, {}, {"id": "t2"}, {}])

        assert len(embeddings) == 4
        assert embeddings[0].content_type == "text"
        assert embeddings[1].content_type == "image"
        assert embeddings[2].content_type == "text"
        assert embeddings[3].content_type == "table"

    @pytest.mark.asyncio
    async def test_embed_document_with_multimodal(
        self,
        multimodal_embedder,
        sample_image_description,
        sample_table,
    ):
        """测试文档多模态嵌入"""
        embedder = await multimodal_embedder

        text_chunks = ["Chunk 1", "Chunk 2", "Chunk 3"]
        images = [sample_image_description]
        tables = [sample_table]

        result = await embedder.embed_document_with_multimodal(
            text_chunks=text_chunks,
            images=images,
            tables=tables,
        )

        assert "text" in result
        assert "images" in result
        assert "tables" in result
        assert len(result["text"]) == 3
        assert len(result["images"]) == 1
        assert len(result["tables"]) == 1

    @pytest.mark.asyncio
    async def test_filter_by_modality(self, multimodal_embedder, sample_image_description):
        """测试按模态过滤"""
        embedder = await multimodal_embedder

        embeddings = await embedder.embed_batch(
            [
                "Text 1",
                sample_image_description,
                "Text 2",
            ],
            [{"id": "t1"}, {}, {"id": "t2"}],
        )

        text_only = embedder.filter_by_modality(embeddings, "text")
        assert len(text_only) == 2
        assert all(e.content_type == "text" for e in text_only)

        image_only = embedder.filter_by_modality(embeddings, "image")
        assert len(image_only) == 1
        assert image_only[0].content_type == "image"

    @pytest.mark.asyncio
    async def test_stats_tracking(self, multimodal_embedder, sample_image_description, sample_table):
        """测试统计跟踪"""
        embedder = await multimodal_embedder

        await embedder.embed_text("Test", {"id": "t1"})
        await embedder.embed_image(sample_image_description)
        await embedder.embed_table(sample_table)

        stats = embedder.get_stats()
        assert stats["text_embeddings"] >= 1
        assert stats["image_embeddings"] >= 1
        assert stats["table_embeddings"] >= 1


class TestMultimodalRAGRetriever:
    """测试多模态RAG检索器"""

    @pytest.fixture
    async def rag_retriever(self, multimodal_embedder):
        """创建RAG检索器"""
        embedder = await multimodal_embedder

        vector_store = ChromaVectorStore(
            persist_directory="./test_data/chroma_test"
        )

        return MultimodalRAGRetriever(
            vector_store=vector_store,
            multimodal_embedder=embedder,
            collection_name="test_multimodal",
        )

    @pytest.mark.asyncio
    async def test_initialization(self, rag_retriever):
        """测试初始化"""
        retriever = await rag_retriever
        assert retriever is not None
        assert retriever.collection_name == "test_multimodal"

    @pytest.mark.asyncio
    async def test_stats_tracking(self, rag_retriever):
        """测试统计跟踪"""
        retriever = await rag_retriever

        stats = retriever.get_stats()
        assert "documents_indexed" in stats
        assert "text_chunks_indexed" in stats
        assert "images_indexed" in stats
        assert "tables_indexed" in stats
        assert "queries_processed" in stats


def test_extracted_table_dataclass():
    """测试ExtractedTable数据类"""
    table = ExtractedTable(
        table_id="t1",
        page_number=1,
        caption="Test table",
        headers=["A", "B"],
        rows=[["1", "2"]],
        text_representation="test",
    )

    assert table.table_id == "t1"
    assert table.page_number == 1
    assert len(table.headers) == 2
    assert len(table.rows) == 1


def test_image_description_dataclass():
    """测试ImageDescription数据类"""
    img = ImageDescription(
        image_id="i1",
        page_number=1,
        description="test desc",
        caption="test caption",
        image_type="diagram",
    )

    assert img.image_id == "i1"
    assert img.image_type == "diagram"
    assert img.metadata == {}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
