"""
Advanced RAG Integration Demo
高级RAG集成演示 - 展示所有先进功能的综合使用
"""

import asyncio
import os
import sys
from pathlib import Path
import time

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from shared_infrastructure.vector_stores.chroma_store import ChromaVectorStore
from shared_infrastructure.embeddings.sentence_transformer_embedder import SentenceTransformerEmbedder
from shared_infrastructure.llm_adapters.openai_llm import OpenAIAdapter, OpenAIConfig

# 高级RAG组件
from knowledge_synthesis.rag_system.hybrid_search import (
    BM25Retriever,
    HybridRetriever,
    FusionStrategy,
)
from knowledge_synthesis.rag_system.query_rewriting import (
    QueryRewriter,
    RewriteStrategy,
)
from knowledge_synthesis.rag_system.multimodal import (
    MultimodalEmbedder,
)
from knowledge_synthesis.rag_system.multimodal.multimodal_rag_retriever import (
    MultimodalRAGRetriever,
)
from knowledge_synthesis.rag_system.hierarchical import (
    HierarchicalIndexer,
    HierarchicalRetriever,
    RetrievalStrategy as HierRetrievalStrategy,
)
from knowledge_synthesis.rag_system.compression import (
    ContextualCompressor,
    CompressionMethod,
)
from knowledge_synthesis.rag_system.citation import (
    CitationTracker,
    Source,
    CitationStyle,
)
from knowledge_synthesis.rag_system.evaluation import (
    RetrievalEvaluator,
)
from knowledge_synthesis.rag_system.adaptive import (
    AdaptiveRetriever,
    QueryType,
    RetrievalStrategy as AdaptiveStrategy,
)


async def demo_advanced_features():
    """演示高级RAG功能集成"""

    print("=" * 80)
    print("Advanced RAG Integration Demo - 高级RAG集成演示")
    print("=" * 80)
    print()

    # ==================== 1. 初始化组件 ====================
    print("🔧 Initializing advanced components...")
    print()

    # 基础组件
    embedder = SentenceTransformerEmbedder()
    vector_store = ChromaVectorStore(persist_directory="./data/chroma_advanced")

    # LLM（可选，用于query rewriting和compression）
    llm_config = OpenAIConfig(model_name="gpt-3.5-turbo", temperature=0.3)
    llm_adapter = OpenAIAdapter(llm_config) if os.getenv("OPENAI_API_KEY") else None

    # 高级组件
    bm25_retriever = BM25Retriever()
    hybrid_retriever = HybridRetriever(
        bm25_retriever=bm25_retriever,
        vector_store=vector_store,
        embedder=embedder,
        default_fusion=FusionStrategy.RRF,
    )

    query_rewriter = QueryRewriter(llm_adapter=llm_adapter)

    hierarchical_indexer = HierarchicalIndexer(use_summaries=True)
    hierarchical_retriever = HierarchicalRetriever(
        hierarchical_indexer=hierarchical_indexer,
        vector_store=vector_store,
        embedder=embedder,
        collection_name="hierarchical_demo",
    )

    compressor = ContextualCompressor(max_tokens=500)

    citation_tracker = CitationTracker(default_style=CitationStyle.APA)

    evaluator = RetrievalEvaluator(k_values=[1, 3, 5, 10])

    adaptive_retriever = AdaptiveRetriever(
        available_strategies=[
            AdaptiveStrategy.BM25,
            AdaptiveStrategy.VECTOR,
            AdaptiveStrategy.HYBRID_RRF,
        ],
        learning_enabled=True,
    )

    print("✅ All components initialized!")
    print()

    # ==================== 2. 索引示例文档 ====================
    print("📚 Indexing sample documents...")
    print()

    # 示例文档
    documents = [
        {
            "id": "doc1",
            "title": "Introduction to Machine Learning",
            "content": """Machine learning is a subset of artificial intelligence that focuses on
            developing algorithms that allow computers to learn from data. The main types of machine
            learning are supervised learning, unsupervised learning, and reinforcement learning.
            Supervised learning uses labeled data to train models, while unsupervised learning finds
            patterns in unlabeled data. Reinforcement learning involves agents learning through
            interaction with an environment.""",
            "authors": ["John Doe", "Jane Smith"],
            "year": 2023,
        },
        {
            "id": "doc2",
            "title": "Deep Learning Fundamentals",
            "content": """Deep learning is a specialized branch of machine learning that uses neural
            networks with multiple layers. These deep neural networks can learn hierarchical
            representations of data. Common deep learning architectures include convolutional neural
            networks (CNNs) for image processing, recurrent neural networks (RNNs) for sequence data,
            and transformers for natural language processing. Training deep networks requires large
            amounts of data and computational resources.""",
            "authors": ["Alice Johnson"],
            "year": 2023,
        },
        {
            "id": "doc3",
            "title": "Natural Language Processing Applications",
            "content": """Natural Language Processing (NLP) enables computers to understand and generate
            human language. Modern NLP systems use transformer architectures like BERT and GPT.
            Applications include machine translation, sentiment analysis, question answering, and text
            summarization. Transfer learning has revolutionized NLP, allowing models pretrained on
            large corpora to be fine-tuned for specific tasks with less data.""",
            "authors": ["Bob Wilson", "Carol Davis"],
            "year": 2024,
        },
    ]

    # 索引到混合检索器
    for doc in documents:
        # BM25索引
        bm25_retriever.add_document(doc["id"], doc["content"])

        # 向量索引
        embedding = await embedder.embed_text(doc["content"])
        await vector_store.add_texts(
            texts=[doc["content"]],
            embeddings=[embedding],
            metadatas=[{"document_id": doc["id"], "title": doc["title"]}],
            ids=[doc["id"]],
            collection_name="hybrid_demo",
        )

        # 层次索引
        await hierarchical_retriever.index_document_hierarchically(
            document_id=doc["id"],
            full_text=doc["content"],
            sections=None,
            summarizer=llm_adapter,
        )

        # 添加来源信息
        citation_tracker.add_source(
            Source(
                source_id=doc["id"],
                title=doc["title"],
                source_type="paper",
                authors=doc["authors"],
                year=doc["year"],
            )
        )

    print(f"✅ Indexed {len(documents)} documents!")
    print()

    # ==================== 3. 自适应查询处理 ====================
    print("🔍 Adaptive Query Processing Demo...")
    print()

    test_queries = [
        "machine learning supervised unsupervised",  # 关键词查询
        "How do neural networks learn from data?",   # 问题查询
        "What are the applications of transformers in NLP?",  # 语义查询
    ]

    for query in test_queries:
        print(f"Query: {query}")
        print("-" * 60)

        # 1. 提取查询特征
        query_features = adaptive_retriever.extract_query_features(query)
        print(f"  Query Type: {query_features.query_type.value}")
        print(f"  Length: {query_features.length} words")
        print(f"  Has Question: {query_features.has_question_words}")
        print()

        # 2. 选择策略
        strategy = adaptive_retriever.select_strategy(query, use_learning=False)
        print(f"  Selected Strategy: {strategy.value}")
        print()

        # 3. 查询重写（如果有LLM）
        if llm_adapter:
            try:
                rewritten_queries = await query_rewriter.rewrite(
                    query,
                    strategy=RewriteStrategy.EXPANSION,
                )
                print(f"  Rewritten Query: {rewritten_queries[0][:100]}...")
                query_to_use = rewritten_queries[0]
            except:
                query_to_use = query
        else:
            query_to_use = query

        print()

    # ==================== 4. 混合检索演示 ====================
    print("🎯 Hybrid Retrieval Demo...")
    print()

    query = "supervised learning with labeled data"
    print(f"Query: {query}")
    print("-" * 60)

    start_time = time.time()
    hybrid_results = await hybrid_retriever.search(
        query=query,
        top_k=3,
        fusion_strategy=FusionStrategy.RRF,
    )
    latency = time.time() - start_time

    print(f"Found {len(hybrid_results)} results (latency: {latency:.3f}s)")
    print()

    for i, result in enumerate(hybrid_results, 1):
        print(f"  Result {i}:")
        print(f"    Document: {result.metadata.get('document_id')}")
        print(f"    Score: {result.score:.4f}")
        print(f"    BM25: {result.metadata.get('bm25_score', 0):.4f}")
        print(f"    Vector: {result.metadata.get('vector_score', 0):.4f}")
        print()

    # ==================== 5. 层次检索演示 ====================
    print("🌳 Hierarchical Retrieval Demo...")
    print()

    hier_results = await hierarchical_retriever.search(
        query="neural networks",
        top_k=2,
        strategy=HierRetrievalStrategy.BOTTOM_UP,
    )

    print(f"Found {len(hier_results)} hierarchical results")
    print()

    for i, result in enumerate(hier_results, 1):
        print(f"  Result {i}:")
        print(f"    Node Level: {result.node.level.value}")
        print(f"    Score: {result.score:.4f}")
        print(f"    Content Preview: {result.node.content[:100]}...")

        if result.context:
            print(f"    Has Parent: {result.context.parent is not None}")
            print(f"    Children Count: {len(result.context.children)}")
        print()

    # ==================== 6. 上下文压缩演示 ====================
    print("📦 Context Compression Demo...")
    print()

    long_context = " ".join([doc["content"] for doc in documents])
    print(f"Original context length: {len(long_context)} characters")

    compressed = await compressor.compress(
        text=long_context,
        query="machine learning and deep learning",
        method=CompressionMethod.EXTRACTIVE,
    )

    print(f"Compressed length: {len(compressed.compressed_text)} characters")
    print(f"Compression ratio: {compressed.compression_ratio:.2%}")
    print(f"Preserved sentences: {len(compressed.preserved_sentences)}")
    print()

    # ==================== 7. 引用跟踪演示 ====================
    print("📝 Citation Tracking Demo...")
    print()

    # 为检索结果添加引用
    for result in hybrid_results[:2]:
        doc_id = result.metadata.get("document_id")
        source = next((s for s in citation_tracker._sources.values() if s.source_id == doc_id), None)

        if source:
            citation_tracker.add_citation(
                source=source,
                quoted_text=result.text[:200],
                context="Retrieved for query about supervised learning",
                relevance_score=result.score,
            )

    # 生成引用
    for cite_id in list(citation_tracker._citations.keys())[:2]:
        citation = citation_tracker.format_citation(cite_id, style=CitationStyle.APA)
        print(f"  {citation}")
    print()

    # 生成参考文献
    bibliography = citation_tracker.generate_bibliography(style=CitationStyle.APA)
    print("Bibliography:")
    print(bibliography)
    print()

    # ==================== 8. 评估演示 ====================
    print("📊 Retrieval Evaluation Demo...")
    print()

    # 添加相关性判断（模拟）
    evaluator.add_relevance_judgment("q1", "doc1", 3)  # 完美匹配
    evaluator.add_relevance_judgment("q1", "doc2", 2)  # 高度相关
    evaluator.add_relevance_judgment("q1", "doc3", 0)  # 不相关

    # 添加检索结果
    evaluator.add_retrieval_results(
        "q1",
        [("doc1", 0.95), ("doc2", 0.85), ("doc3", 0.60)],
    )

    # 评估
    metrics = evaluator.evaluate("q1")

    evaluator.print_metrics(metrics, title="Retrieval Performance Metrics")

    # ==================== 9. 记录性能并学习 ====================
    print("🧠 Performance Learning Demo...")
    print()

    # 记录几次检索性能
    adaptive_retriever.record_performance(
        query="machine learning",
        strategy=AdaptiveStrategy.HYBRID_RRF,
        success=True,
        precision=0.95,
        recall=0.85,
        latency=0.15,
    )

    adaptive_retriever.record_performance(
        query="supervised learning",
        strategy=AdaptiveStrategy.BM25,
        success=True,
        precision=0.80,
        recall=0.75,
        latency=0.05,
    )

    # 打印性能报告
    adaptive_retriever.print_performance_report()

    # ==================== 10. 统计汇总 ====================
    print("\n📈 System Statistics Summary...")
    print("=" * 80)

    print("\nHybrid Retriever:")
    hybrid_stats = hybrid_retriever.get_stats()
    for key, value in hybrid_stats.items():
        print(f"  {key}: {value}")

    print("\nHierarchical Retriever:")
    hier_stats = hierarchical_retriever.get_stats()
    print(f"  {hier_stats}")

    print("\nCompressor:")
    comp_stats = compressor.get_stats()
    for key, value in comp_stats.items():
        print(f"  {key}: {value}")

    print("\nCitation Tracker:")
    cite_stats = citation_tracker.get_stats()
    for key, value in cite_stats.items():
        print(f"  {key}: {value}")

    print("\nAdaptive Retriever:")
    adapt_stats = adaptive_retriever.get_stats()
    for key, value in adapt_stats.items():
        print(f"  {key}: {value}")

    print("\n" + "=" * 80)
    print("Demo completed! 演示完成!")
    print("=" * 80)


async def main():
    """主函数"""
    print("\n🚀 Starting Advanced RAG Integration Demo...\n")

    try:
        await demo_advanced_features()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
