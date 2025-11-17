"""
Complete RAG System Demo
完整的RAG系统演示
"""

import asyncio
import logging
from pathlib import Path

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


# 示例学术论文内容
SAMPLE_PAPERS = [
    {
        "id": "transformer_paper",
        "content": """
Title: Attention Is All You Need

Abstract:
The dominant sequence transduction models are based on complex recurrent or
convolutional neural networks that include an encoder and a decoder. The best
performing models also connect the encoder and decoder through an attention
mechanism. We propose a new simple network architecture, the Transformer,
based solely on attention mechanisms, dispensing with recurrence and convolutions
entirely.

Introduction:
Recurrent neural networks, long short-term memory and gated recurrent neural
networks in particular, have been firmly established as state of the art approaches
in sequence modeling and transduction problems such as language modeling and
machine translation.

Model Architecture:
The Transformer follows this overall architecture using stacked self-attention and
point-wise, fully connected layers for both the encoder and decoder.

Encoder:
The encoder is composed of a stack of N = 6 identical layers. Each layer has two
sub-layers. The first is a multi-head self-attention mechanism, and the second is
a simple, position-wise fully connected feed-forward network.

Decoder:
The decoder is also composed of a stack of N = 6 identical layers. In addition to
the two sub-layers in each encoder layer, the decoder inserts a third sub-layer,
which performs multi-head attention over the output of the encoder stack.

Attention:
An attention function can be described as mapping a query and a set of key-value
pairs to an output, where the query, keys, values, and output are all vectors.

Multi-Head Attention:
Instead of performing a single attention function with dmodel-dimensional keys,
values and queries, we found it beneficial to linearly project the queries, keys
and values h times with different, learned linear projections to dk, dk and dv
dimensions, respectively.

Results:
On the WMT 2014 English-to-German translation task, the big transformer model
(Transformer (big) in Table 2) achieves a new state-of-the-art BLEU score of 28.4,
improving over the existing best results, including ensembles, by over 2.0 BLEU.
        """,
        "metadata": {
            "title": "Attention Is All You Need",
            "authors": "Vaswani et al.",
            "year": 2017,
            "category": "deep_learning",
        }
    },
    {
        "id": "rag_paper",
        "content": """
Title: Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks

Abstract:
Large pre-trained language models have been shown to store factual knowledge in
their parameters, and achieve state-of-the-art results when fine-tuned on downstream
NLP tasks. However, their ability to access and precisely manipulate knowledge is
still limited, and hence on knowledge-intensive tasks, their performance lags behind
task-specific architectures. Additionally, providing provenance for their decisions
and updating their world knowledge remain open research problems.

Introduction:
Pre-trained neural language models have been shown to learn a substantial amount
of in-depth knowledge from data. They can do so without any access to an external
memory, as the knowledge is encoded in the parameters of the neural network.
While this capability is impressive, there are still many open questions about the
model's ability to access and manipulate knowledge reliably.

RAG Architecture:
We introduce RAG models, which combine parametric and non-parametric memory for
language generation. RAG models use a pre-trained seq2seq model as the parametric
memory, and a dense vector index of Wikipedia as the non-parametric memory.

Retrieval:
We use Maximum Inner Product Search (MIPS) to find the top-k documents. We use a
pre-trained bi-encoder to compute embeddings for both queries and documents.

Generation:
Given a query, we first retrieve support documents, then use them as additional
context for the generator. The generator attends to both the original input and
the retrieved documents.

Results:
RAG models achieve state-of-the-art results on open domain question answering,
fact verification, and fact-checking tasks, outperforming parametric seq2seq
models and task-specific retrieve-and-extract architectures.
        """,
        "metadata": {
            "title": "Retrieval-Augmented Generation",
            "authors": "Lewis et al.",
            "year": 2020,
            "category": "rag",
        }
    },
    {
        "id": "bert_paper",
        "content": """
Title: BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding

Abstract:
We introduce a new language representation model called BERT, which stands for
Bidirectional Encoder Representations from Transformers. Unlike recent language
representation models, BERT is designed to pre-train deep bidirectional
representations from unlabeled text by jointly conditioning on both left and
right context in all layers.

Introduction:
Language model pre-training has been shown to be effective for improving many
natural language processing tasks. There are two existing strategies for applying
pre-trained language representations to downstream tasks: feature-based and
fine-tuning.

Model Architecture:
BERT's model architecture is a multi-layer bidirectional Transformer encoder based
on the original implementation described in Vaswani et al. (2017).

Pre-training:
We pre-train BERT using two unsupervised tasks: Masked Language Model (MLM) and
Next Sentence Prediction (NSP).

Fine-tuning:
For fine-tuning, we simply plug in the task-specific inputs and outputs into BERT
and fine-tune all the parameters end-to-end.

Results:
BERT obtains new state-of-the-art results on eleven natural language processing
tasks, including pushing the GLUE score to 80.5%, MultiNLI accuracy to 86.7%,
SQuAD v1.1 question answering Test F1 to 93.2 and SQuAD v2.0 Test F1 to 83.1.
        """,
        "metadata": {
            "title": "BERT: Bidirectional Encoder Representations",
            "authors": "Devlin et al.",
            "year": 2019,
            "category": "deep_learning",
        }
    },
]


async def setup_rag_system():
    """设置RAG系统"""
    print("=" * 80)
    print("🚀 Setting up RAG System")
    print("=" * 80)
    print()

    from shared_infrastructure.vector_stores.chroma_store import ChromaDBStore
    from shared_infrastructure.vector_stores.base_vector_store import VectorStoreConfig
    from shared_infrastructure.embeddings.openai_embedder import OpenAIEmbedder
    from shared_infrastructure.embeddings.base_embedder import EmbeddingConfig
    from knowledge_synthesis.rag_system.rag_retriever import RAGRetriever, RAGConfig
    from knowledge_synthesis.rag_system.reranker import Reranker

    # 1. 初始化向量数据库
    print("📦 Step 1: Initializing Vector Store (ChromaDB)...")
    vector_config = VectorStoreConfig(
        collection_name="academic_papers",
        embedding_dimension=1536,
        persist_directory="./chroma_db",
    )
    vector_store = ChromaDBStore(vector_config)
    await vector_store.initialize()
    print("✅ Vector store ready!")
    print()

    # 2. 初始化嵌入生成器
    print("🧠 Step 2: Initializing Embedder (OpenAI)...")
    embedding_config = EmbeddingConfig(
        model_name="text-embedding-ada-002",
        dimension=1536,
        batch_size=16,
    )
    embedder = OpenAIEmbedder(embedding_config)
    print("✅ Embedder ready!")
    print()

    # 3. 初始化重排序器（可选）
    print("🔄 Step 3: Initializing Reranker (optional)...")
    try:
        reranker = Reranker()
        if reranker.is_available():
            print("✅ Reranker ready!")
        else:
            reranker = None
            print("⚠️  Reranker not available (using original ranking)")
    except:
        reranker = None
        print("⚠️  Reranker not available")
    print()

    # 4. 创建RAG检索器
    print("🎯 Step 4: Creating RAG Retriever...")
    rag_config = RAGConfig(
        top_k=10,
        rerank_top_k=5,
        use_reranking=reranker is not None,
        include_metadata=True,
    )
    rag_retriever = RAGRetriever(
        vector_store=vector_store,
        embedder=embedder,
        config=rag_config,
        reranker=reranker,
    )
    print("✅ RAG system ready!")
    print()

    return rag_retriever


async def index_documents(rag_retriever):
    """索引文档"""
    print("=" * 80)
    print("📚 Indexing Documents")
    print("=" * 80)
    print()

    from knowledge_synthesis.rag_system.document_processor import DocumentProcessor

    # 创建文档处理器
    doc_processor = DocumentProcessor(
        chunk_size=500,
        chunk_overlap=100,
    )

    print(f"Processing {len(SAMPLE_PAPERS)} papers...")
    print()

    # 添加文档
    added = await rag_retriever.add_documents(SAMPLE_PAPERS, doc_processor)

    print(f"✅ Indexed {added} chunks from {len(SAMPLE_PAPERS)} papers")
    print()

    # 显示统计
    stats = rag_retriever.get_stats()
    print("📊 RAG System Stats:")
    print(f"  Vector Store: {stats['vector_store_stats']}")
    print(f"  Embedder: {stats['embedder_stats']}")
    print()


async def demo_retrieval(rag_retriever):
    """演示检索"""
    print("=" * 80)
    print("🔍 RAG Retrieval Demo")
    print("=" * 80)
    print()

    # 测试查询
    test_queries = [
        "What is the Transformer architecture?",
        "How does attention mechanism work?",
        "Explain RAG (Retrieval-Augmented Generation)",
        "What are the main components of BERT?",
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"\n{'=' * 80}")
        print(f"Query {i}: {query}")
        print('=' * 80)
        print()

        # 检索
        results = await rag_retriever.retrieve_with_context(query)

        print(f"📊 Retrieved {len(results)} relevant chunks:")
        print()

        for j, result in enumerate(results, 1):
            print(f"[Result {j}] (Score: {result['score']:.3f})")
            print(f"Content: {result['content'][:300]}...")
            if result.get('context_before'):
                print(f"Context Before: {result['context_before'][:100]}...")
            print()

        # 暂停以便阅读
        if i < len(test_queries):
            await asyncio.sleep(1)


async def demo_multi_query(rag_retriever):
    """演示多查询检索"""
    print("\n" + "=" * 80)
    print("🔍 Multi-Query Retrieval Demo")
    print("=" * 80)
    print()

    queries = [
        "transformer architecture",
        "attention mechanism",
        "self-attention",
    ]

    print(f"Queries: {queries}")
    print()

    all_results = []
    for query in queries:
        results = await rag_retriever.retrieve(query, top_k=3)
        all_results.extend(results)

    # 去重
    unique_content = {}
    for result in all_results:
        content_key = result.document.content[:100]
        if content_key not in unique_content:
            unique_content[content_key] = result
        elif result.score > unique_content[content_key].score:
            unique_content[content_key] = result

    print(f"📊 Total unique results: {len(unique_content)}")
    print()

    for i, result in enumerate(sorted(unique_content.values(), key=lambda x: x.score, reverse=True)[:5], 1):
        print(f"[Result {i}] (Score: {result.score:.3f})")
        print(f"{result.document.content[:200]}...")
        print()


async def main():
    """主函数"""
    print()
    print("🤖 MCP-Agora RAG System Demo")
    print()

    try:
        # 1. 设置RAG系统
        rag_retriever = await setup_rag_system()

        # 2. 索引文档
        await index_documents(rag_retriever)

        # 3. 演示检索
        await demo_retrieval(rag_retriever)

        # 4. 演示多查询
        await demo_multi_query(rag_retriever)

        # 5. 显示最终统计
        print("\n" + "=" * 80)
        print("📊 Final Statistics")
        print("=" * 80)
        print()

        stats = rag_retriever.get_stats()
        print("RAG System:")
        for key, value in stats.items():
            if isinstance(value, dict):
                print(f"  {key}:")
                for k, v in value.items():
                    print(f"    {k}: {v}")
            else:
                print(f"  {key}: {value}")

        print()
        print("=" * 80)
        print("✨ Demo completed successfully!")
        print("=" * 80)

    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        print(f"\n❌ Demo failed: {e}")


if __name__ == "__main__":
    asyncio.run(main())
