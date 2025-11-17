"""
Multimodal RAG Demo
演示如何使用多模态RAG系统处理包含文本、图片、表格的PDF文档
"""

import asyncio
import os
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from shared_infrastructure.vector_stores.chroma_store import ChromaVectorStore
from shared_infrastructure.embeddings.openai_embedder import OpenAIEmbedder
from shared_infrastructure.llm_adapters.openai_llm import OpenAIAdapter, OpenAIConfig
from knowledge_synthesis.rag_system.multimodal import (
    ImageProcessor,
    TableExtractor,
    MultimodalEmbedder,
)
from knowledge_synthesis.rag_system.multimodal.multimodal_rag_retriever import (
    MultimodalRAGRetriever,
)
from knowledge_synthesis.rag_system.document_processor import DocumentProcessor


async def demo_multimodal_rag():
    """演示多模态RAG完整流程"""

    print("=" * 80)
    print("Multimodal RAG Demo - 多模态RAG演示")
    print("=" * 80)
    print()

    # 1. 初始化组件
    print("🔧 Initializing components...")
    print()

    # 向量存储
    vector_store = ChromaVectorStore(
        persist_directory="./data/chroma_multimodal"
    )

    # 文本嵌入器
    embedder = OpenAIEmbedder()

    # LLM适配器（用于图片描述生成）
    llm_config = OpenAIConfig(
        model_name="gpt-4-vision-preview",  # 支持视觉的模型
        temperature=0.3,
    )
    llm_adapter = OpenAIAdapter(llm_config)

    # 多模态组件
    image_processor = ImageProcessor(
        use_vision_model=True,
        vision_model_name="gpt-4-vision-preview",
    )

    table_extractor = TableExtractor()

    multimodal_embedder = MultimodalEmbedder(
        text_embedder=embedder,
        use_contrastive_learning=False,
    )

    document_processor = DocumentProcessor()

    # 多模态RAG检索器
    rag_retriever = MultimodalRAGRetriever(
        vector_store=vector_store,
        multimodal_embedder=multimodal_embedder,
        image_processor=image_processor,
        table_extractor=table_extractor,
        document_processor=document_processor,
        collection_name="research_papers_multimodal",
    )

    print("✅ All components initialized!")
    print()

    # 2. 索引示例PDF文档
    print("📄 Indexing PDF document (with text, images, and tables)...")
    print()

    # 注意: 这里需要提供一个实际的PDF文件路径
    pdf_path = "./data/sample_research_paper.pdf"

    if not os.path.exists(pdf_path):
        print(f"⚠️  Sample PDF not found at: {pdf_path}")
        print("Creating a placeholder notice...")
        print()
        print("To use this demo:")
        print("1. Place a research paper PDF at:", pdf_path)
        print("2. The PDF should ideally contain:")
        print("   - Text content (research findings, methodology)")
        print("   - Figures/diagrams")
        print("   - Data tables")
        print("3. Set OPENAI_API_KEY environment variable")
        print()
        return

    try:
        stats = await rag_retriever.index_pdf_document(
            pdf_path=pdf_path,
            document_id="sample_paper_001",
            llm_adapter=llm_adapter,
            process_images=True,
            process_tables=True,
        )

        print(f"✅ Document indexed successfully!")
        print(f"   📝 Text chunks: {stats['text_chunks']}")
        print(f"   🖼️  Images: {stats['images']}")
        print(f"   📊 Tables: {stats['tables']}")
        print(f"   📦 Total embeddings: {stats['total']}")
        print()

    except Exception as e:
        print(f"❌ Error indexing document: {e}")
        print()
        return

    # 3. 多模态搜索演示
    print("🔍 Performing multimodal searches...")
    print()

    queries = [
        "What is the main methodology used in this research?",
        "Show me diagrams or figures about system architecture",
        "What are the experimental results in the tables?",
    ]

    for i, query in enumerate(queries, 1):
        print(f"Query {i}: {query}")
        print("-" * 80)

        # 搜索所有模态
        results = await rag_retriever.search(
            query=query,
            top_k=5,
        )

        for j, result in enumerate(results, 1):
            print(f"  Result {j} [{result.content_type.upper()}] (score: {result.score:.4f})")
            print(f"  Source: {result.source}")

            # 显示内容预览
            content_preview = result.content[:200].replace("\n", " ")
            if len(result.content) > 200:
                content_preview += "..."

            print(f"  Content: {content_preview}")

            # 显示元数据
            if result.content_type == "image":
                print(f"  Image Type: {result.metadata.get('image_type', 'unknown')}")
                print(f"  Page: {result.metadata.get('page_number', 'unknown')}")
            elif result.content_type == "table":
                print(f"  Rows: {result.metadata.get('num_rows', 'unknown')}")
                print(f"  Columns: {result.metadata.get('num_columns', 'unknown')}")
                print(f"  Page: {result.metadata.get('page_number', 'unknown')}")

            print()

        print()

    # 4. 按模态分别搜索
    print("🎯 Searching by modality...")
    print()

    query = "experimental results and system architecture"
    modality_results = await rag_retriever.search_by_modality(
        query=query,
        top_k_per_modality=2,
    )

    print(f"Query: {query}")
    print("-" * 80)

    for modality, results in modality_results.items():
        print(f"  {modality.upper()} results:")
        for result in results:
            content_preview = result.content[:100].replace("\n", " ")
            if len(result.content) > 100:
                content_preview += "..."
            print(f"    - (score: {result.score:.4f}) {content_preview}")
        print()

    # 5. 文档多模态摘要
    print("📋 Document multimodal summary...")
    print()

    summary = await rag_retriever.get_document_multimodal_summary(
        document_id="sample_paper_001"
    )

    print(f"Document: {summary['document_id']}")
    print(f"  Total items: {summary['total_items']}")
    print(f"  📝 Text chunks: {summary['text_chunks']}")
    print(f"  🖼️  Images: {summary['images']}")
    print(f"  📊 Tables: {summary['tables']}")
    print()

    # 6. 统计信息
    print("📊 System statistics...")
    print()

    stats = rag_retriever.get_stats()
    print(f"Documents indexed: {stats['documents_indexed']}")
    print(f"Text chunks indexed: {stats['text_chunks_indexed']}")
    print(f"Images indexed: {stats['images_indexed']}")
    print(f"Tables indexed: {stats['tables_indexed']}")
    print(f"Queries processed: {stats['queries_processed']}")
    print()

    print("=" * 80)
    print("Demo completed! 演示完成!")
    print("=" * 80)


async def demo_individual_components():
    """演示各个组件的独立功能"""

    print("=" * 80)
    print("Individual Components Demo - 独立组件演示")
    print("=" * 80)
    print()

    pdf_path = "./data/sample_research_paper.pdf"

    if not os.path.exists(pdf_path):
        print(f"⚠️  Sample PDF not found at: {pdf_path}")
        return

    # 1. 图片处理器演示
    print("🖼️  Image Processor Demo...")
    print()

    llm_config = OpenAIConfig(model_name="gpt-4-vision-preview")
    llm_adapter = OpenAIAdapter(llm_config)

    image_processor = ImageProcessor(use_vision_model=True)

    # 提取图片
    images = await image_processor.extract_images_from_pdf(pdf_path, min_size=100)
    print(f"Extracted {len(images)} images from PDF")

    if images:
        # 处理第一张图片
        first_image = images[0]
        print(f"Processing image: {first_image['width']}x{first_image['height']} pixels")

        description = await image_processor.generate_description(
            first_image["image_bytes"],
            llm_adapter=llm_adapter,
        )

        print(f"Description: {description}")
        print()

    # 2. 表格提取器演示
    print("📊 Table Extractor Demo...")
    print()

    table_extractor = TableExtractor()

    tables = await table_extractor.extract_tables_from_pdf(pdf_path)
    print(f"Extracted {len(tables)} tables from PDF")

    if tables:
        # 显示第一个表格
        first_table = tables[0]
        print(f"Table: {first_table.table_id}")
        print(f"Page: {first_table.page_number}")
        print(f"Caption: {first_table.caption}")
        print(f"Dimensions: {len(first_table.rows)} rows x {len(first_table.headers)} columns")
        print()
        print("Text representation:")
        print(first_table.text_representation[:300] + "...")
        print()

    # 3. 统计信息
    img_stats = image_processor.get_stats()
    table_stats = table_extractor.get_stats()

    print("📊 Statistics:")
    print(f"Images processed: {img_stats['images_processed']}")
    print(f"Descriptions generated: {img_stats['descriptions_generated']}")
    print(f"Tables extracted: {table_stats['tables_extracted']}")
    print(f"Rows extracted: {table_stats['rows_extracted']}")
    print()


async def main():
    """主函数"""

    # 检查API密钥
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Warning: OPENAI_API_KEY not set!")
        print("Please set it to use OpenAI models for vision and embeddings.")
        print()
        print("Export it in your shell:")
        print("  export OPENAI_API_KEY='your-api-key-here'")
        print()
        return

    # 选择演示模式
    print("Select demo mode:")
    print("1. Full multimodal RAG demo (完整多模态RAG演示)")
    print("2. Individual components demo (独立组件演示)")
    print()

    choice = input("Enter choice (1 or 2): ").strip()

    if choice == "1":
        await demo_multimodal_rag()
    elif choice == "2":
        await demo_individual_components()
    else:
        print("Invalid choice. Running full demo by default...")
        await demo_multimodal_rag()


if __name__ == "__main__":
    asyncio.run(main())
