"""
Advanced RAG Demo
高级RAG功能演示 - 混合检索 + 查询改写
"""

import asyncio
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


# 示例文档
SAMPLE_DOCS = [
    {
        "id": "doc1",
        "content": """
        Transformer Architecture: The Transformer is a neural network architecture that relies entirely
        on self-attention mechanisms, dispensing with recurrence and convolutions entirely. It uses
        multi-head attention to jointly attend to information from different representation subspaces.
        The architecture consists of an encoder and decoder, each with 6 identical layers. Each layer
        has two sub-layers: a multi-head self-attention mechanism and a position-wise fully connected
        feed-forward network.
        """,
        "metadata": {"title": "Transformer", "category": "architecture"},
    },
    {
        "id": "doc2",
        "content": """
        Attention Mechanism: Attention allows the model to focus on relevant parts of the input sequence.
        The scaled dot-product attention computes the compatibility of a query with a set of keys,
        producing weights that are used to weight the values. Multi-head attention performs this process
        in parallel across multiple representation subspaces, allowing the model to attend to information
        from different positions and representation subspaces simultaneously.
        """,
        "metadata": {"title": "Attention", "category": "mechanism"},
    },
    {
        "id": "doc3",
        "content": """
        BERT (Bidirectional Encoder Representations from Transformers) is designed to pretrain deep
        bidirectional representations from unlabeled text by jointly conditioning on both left and
        right context in all layers. BERT uses masked language modeling (MLM) and next sentence
        prediction (NSP) as pretraining tasks. Unlike directional models, BERT reads the entire
        sequence of words at once, making it bidirectional.
        """,
        "metadata": {"title": "BERT", "category": "model"},
    },
    {
        "id": "doc4",
        "content": """
        RAG (Retrieval-Augmented Generation) combines parametric and non-parametric memory for
        language generation. It uses a pre-trained seq2seq model as parametric memory and a dense
        vector index as non-parametric memory. For a given query, RAG retrieves relevant documents
        and uses them as additional context for generation. This approach significantly improves
        performance on knowledge-intensive tasks.
        """,
        "metadata": {"title": "RAG", "category": "model"},
    },
    {
        "id": "doc5",
        "content": """
        Self-Attention: In self-attention, each position in the sequence attends to all positions
        in the previous layer. This allows the model to capture long-range dependencies without
        the limitations of recurrent architectures. The self-attention mechanism computes a weighted
        sum of values, where the weights are determined by the compatibility between queries and keys.
        """,
        "metadata": {"title": "Self-Attention", "category": "mechanism"},
    },
]


async def demo_hybrid_search():
    """演示混合检索"""
    print("\n" + "=" * 80)
    print("🔍 Hybrid Search Demo (BM25 + Vector)")
    print("=" * 80)
    print()

    from shared_infrastructure.vector_stores.chroma_store import ChromaDBStore
    from shared_infrastructure.vector_stores.base_vector_store import VectorStoreConfig
    from shared_infrastructure.embeddings.openai_embedder import OpenAIEmbedder
    from shared_infrastructure.embeddings.base_embedder import EmbeddingConfig
    from knowledge_synthesis.rag_system.hybrid_search.bm25_retriever import BM25Retriever
    from knowledge_synthesis.rag_system.hybrid_search.hybrid_retriever import (
        HybridRetriever, HybridConfig, FusionStrategy
    )

    # 1. 设置BM25
    print("📚 Step 1: Setting up BM25 Retriever...")
    bm25 = BM25Retriever(k1=1.5, b=0.75)
    bm25.add_documents(SAMPLE_DOCS)
    print(f"✅ BM25 ready: {bm25.get_stats()}")
    print()

    # 2. 设置向量存储
    print("🗄️  Step 2: Setting up Vector Store...")
    vector_store = ChromaDBStore(VectorStoreConfig(
        collection_name="advanced_demo",
        persist_directory="./advanced_demo_db",
    ))
    await vector_store.initialize()
    print("✅ Vector store ready!")
    print()

    # 3. 设置嵌入器
    print("🧠 Step 3: Setting up Embedder...")
    embedder = OpenAIEmbedder(EmbeddingConfig(
        model_name="text-embedding-ada-002",
        dimension=1536,
    ))
    print("✅ Embedder ready!")
    print()

    # 4. 添加文档到向量库
    print("📥 Step 4: Adding documents to vector store...")
    from shared_infrastructure.vector_stores.base_vector_store import Document

    for doc in SAMPLE_DOCS:
        embedding = await embedder.embed_text(doc["content"])
        await vector_store.add_documents([Document(
            id=doc["id"],
            content=doc["content"],
            metadata=doc["metadata"],
            embedding=embedding,
        )])
    print(f"✅ Added {len(SAMPLE_DOCS)} documents")
    print()

    # 5. 创建混合检索器
    print("🎯 Step 5: Creating Hybrid Retriever...")
    hybrid_config = HybridConfig(
        fusion_strategy=FusionStrategy.RRF,
        bm25_weight=0.5,
        vector_weight=0.5,
        top_k=3,
    )
    hybrid_retriever = HybridRetriever(
        bm25_retriever=bm25,
        vector_store=vector_store,
        embedder=embedder,
        config=hybrid_config,
    )
    print("✅ Hybrid retriever ready!")
    print()

    # 6. 测试不同检索策略
    test_queries = [
        ("transformer architecture", "精确词汇匹配"),
        ("how does attention work?", "语义理解"),
        ("bidirectional language model", "混合查询"),
    ]

    for query, desc in test_queries:
        print("\n" + "-" * 80)
        print(f"Query: '{query}' ({desc})")
        print("-" * 80)

        # BM25 only
        print("\n🔤 BM25 Results:")
        bm25_results = await hybrid_retriever.retrieve(query, strategy="bm25", top_k=3)
        for i, r in enumerate(bm25_results, 1):
            print(f"  [{i}] Score: {r.hybrid_score:.3f} | {r.metadata.get('title', 'N/A')}")
            print(f"      {r.content[:100]}...")

        # Vector only
        print("\n📊 Vector Results:")
        vector_results = await hybrid_retriever.retrieve(query, strategy="vector", top_k=3)
        for i, r in enumerate(vector_results, 1):
            print(f"  [{i}] Score: {r.hybrid_score:.3f} | {r.metadata.get('title', 'N/A')}")
            print(f"      {r.content[:100]}...")

        # Hybrid
        print("\n⚡ Hybrid Results (RRF):")
        hybrid_results = await hybrid_retriever.retrieve(query, strategy="hybrid", top_k=3)
        for i, r in enumerate(hybrid_results, 1):
            print(f"  [{i}] Score: {r.hybrid_score:.3f} | Source: {r.source} | {r.metadata.get('title', 'N/A')}")
            print(f"      BM25: {r.bm25_score:.3f}, Vector: {r.vector_score:.3f}")
            print(f"      {r.content[:100]}...")

    # 统计
    print("\n" + "=" * 80)
    print("📊 Statistics:")
    stats = hybrid_retriever.get_stats()
    print(f"  Total queries: {stats['total_queries']}")
    print(f"  BM25 only: {stats['bm25_only']}")
    print(f"  Vector only: {stats['vector_only']}")
    print(f"  Hybrid: {stats['hybrid']}")
    print()


async def demo_query_rewriting():
    """演示查询改写"""
    print("\n" + "=" * 80)
    print("✍️  Query Rewriting Demo")
    print("=" * 80)
    print()

    from shared_infrastructure.llm_adapters.openai_adapter import OpenAIAdapter
    from shared_infrastructure.llm_adapters.base_llm import LLMConfig
    from knowledge_synthesis.rag_system.query_rewriting.query_rewriter import (
        QueryRewriter, QueryRewriteConfig, RewriteStrategy
    )

    # 设置LLM
    llm = OpenAIAdapter(LLMConfig(
        model_name="gpt-3.5-turbo",
        temperature=0.7,
    ))

    # 创建查询改写器
    rewriter = QueryRewriter(
        llm_adapter=llm,
        config=QueryRewriteConfig(max_expansions=3),
    )

    # 测试不同改写策略
    test_query = "transformer attention"

    # 1. 查询扩展
    print("🔍 Strategy 1: Query Expansion")
    print(f"Original: {test_query}")
    result = await rewriter.rewrite(test_query, RewriteStrategy.EXPANSION)
    print("Expanded queries:")
    for i, q in enumerate(result["expanded_queries"], 1):
        print(f"  {i}. {q}")
    print()

    # 2. 查询分解
    complex_query = "Compare transformer and RNN architectures for machine translation"
    print(f"🔍 Strategy 2: Query Decomposition")
    print(f"Complex query: {complex_query}")
    result = await rewriter.rewrite(complex_query, RewriteStrategy.DECOMPOSITION)
    print("Sub-queries:")
    for i, q in enumerate(result["sub_queries"], 1):
        print(f"  {i}. {q}")
    print()

    # 3. 多查询生成
    print(f"🔍 Strategy 3: Multi-Query Generation")
    print(f"Original: {test_query}")
    result = await rewriter.rewrite(test_query, RewriteStrategy.MULTI_QUERY)
    print("Query variants:")
    for i, q in enumerate(result["query_variants"], 1):
        print(f"  {i}. {q}")
    print()

    # 4. HyDE
    print(f"🔍 Strategy 4: HyDE (Hypothetical Document Embeddings)")
    print(f"Question: {test_query}")
    result = await rewriter.rewrite(test_query, RewriteStrategy.HYDE)
    print(f"Hypothetical document ({len(result['hypothetical_document'])} chars):")
    print(f"  {result['hypothetical_document'][:300]}...")
    print()

    # 统计
    print("📊 Rewriter Statistics:")
    stats = rewriter.get_stats()
    for key, value in stats.items():
        if not isinstance(value, dict):
            print(f"  {key}: {value}")
    print()


async def main():
    """主函数"""
    print()
    print("🚀 Advanced RAG Features Demo")
    print()

    try:
        # 1. 混合检索演示
        await demo_hybrid_search()

        # 2. 查询改写演示
        await demo_query_rewriting()

        print("=" * 80)
        print("✨ Demo completed successfully!")
        print("=" * 80)

    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        print(f"\n❌ Demo failed: {e}")


if __name__ == "__main__":
    asyncio.run(main())
