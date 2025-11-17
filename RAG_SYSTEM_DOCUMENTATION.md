# RAG System Documentation

## 🎯 Overview

The RAG (Retrieval-Augmented Generation) system is a production-ready implementation of semantic search and knowledge retrieval, integrated into the MCP-Agora multi-agent system.

## 🏗️ Architecture

### Core Components

```
RAG System
├── Vector Stores (向量数据库)
│   ├── ChromaDB (本地/开发)
│   └── Qdrant (生产/规模化)
│
├── Embeddings (嵌入生成)
│   ├── OpenAI Embeddings
│   └── Sentence Transformers (本地)
│
├── Document Processing (文档处理)
│   ├── Text Chunking
│   ├── Metadata Extraction
│   └── Deduplication
│
├── RAG Retriever (检索器)
│   ├── Semantic Search
│   ├── Context Expansion
│   └── Result Filtering
│
└── Reranker (重排序)
    └── Cross-Encoder Reranking
```

## 📦 Vector Stores

### 1. ChromaDB (Recommended for Development)

```python
from shared_infrastructure.vector_stores.chroma_store import ChromaDBStore
from shared_infrastructure.vector_stores.base_vector_store import VectorStoreConfig

# Configuration
config = VectorStoreConfig(
    collection_name="my_documents",
    embedding_dimension=1536,
    persist_directory="./chroma_db",  # Local persistence
)

# Initialize
store = ChromaDBStore(config)
await store.initialize()

# Add documents
documents = [
    Document(
        id="doc1",
        content="Your text here",
        metadata={"category": "AI"},
        embedding=[0.1, 0.2, ...],  # 1536-dim vector
    )
]
await store.add_documents(documents)

# Search
results = await store.search(
    query_embedding=[0.1, 0.2, ...],
    top_k=5,
    filter={"category": "AI"},
)
```

**Features:**
- ✅ Local persistence (no server needed)
- ✅ Fast for development
- ✅ Easy to setup
- ✅ Good for < 1M documents

### 2. Qdrant (Recommended for Production)

```python
from shared_infrastructure.vector_stores.qdrant_store import QdrantStore

# Configuration
config = VectorStoreConfig(
    collection_name="production_docs",
    embedding_dimension=1536,
    host="localhost",  # or remote server
    port=6333,
)

# Initialize
store = QdrantStore(config)
await store.initialize()
```

**Features:**
- ✅ Production-ready
- ✅ Scalable (billions of vectors)
- ✅ Advanced filtering
- ✅ High performance
- ✅ Distributed deployment

## 🧠 Embeddings

### 1. OpenAI Embeddings

```python
from shared_infrastructure.embeddings.openai_embedder import OpenAIEmbedder
from shared_infrastructure.embeddings.base_embedder import EmbeddingConfig

config = EmbeddingConfig(
    model_name="text-embedding-ada-002",
    dimension=1536,
    batch_size=16,
)

embedder = OpenAIEmbedder(config)

# Single text
embedding = await embedder.embed_text("Your text")

# Batch
embeddings = await embedder.embed_batch(["text1", "text2", "text3"])

# With caching
embedding = await embedder.embed_with_cache("Same text")  # Cached!
```

**Models:**
- `text-embedding-ada-002`: 1536-dim, $0.0001/1K tokens
- `text-embedding-3-small`: 1536-dim, faster
- `text-embedding-3-large`: 3072-dim, best quality

### 2. Sentence Transformers (Local)

```python
from shared_infrastructure.embeddings.sentence_transformer_embedder import SentenceTransformerEmbedder

config = EmbeddingConfig(
    model_name="all-MiniLM-L6-v2",
    dimension=384,
)

embedder = SentenceTransformerEmbedder(config)
```

**Models:**
- `all-MiniLM-L6-v2`: 384-dim, fast, good quality
- `all-mpnet-base-v2`: 768-dim, better quality
- `multi-qa-mpnet-base-dot-v1`: 768-dim, optimized for QA

## 📄 Document Processing

### Text Chunking

```python
from knowledge_synthesis.rag_system.document_processor import DocumentProcessor

processor = DocumentProcessor(
    chunk_size=1000,      # Characters per chunk
    chunk_overlap=200,    # Overlap between chunks
    min_chunk_size=100,   # Minimum chunk size
)

# Process single document
chunks = processor.process_document(
    content="Long document text...",
    metadata={"source": "paper.pdf"},
    document_id="doc123",
)

# Process multiple documents
docs = [
    {"content": "text1", "metadata": {...}, "id": "doc1"},
    {"content": "text2", "metadata": {...}, "id": "doc2"},
]
all_chunks = processor.process_documents(docs)
```

**Chunking Strategy:**
1. **Paragraph-first**: Split by paragraphs
2. **Sentence-level**: Split large paragraphs by sentences
3. **Character-based**: Final fallback for long sentences
4. **Overlap**: Maintain context between chunks

**Features:**
- ✅ Smart chunking (preserves context)
- ✅ Metadata preservation
- ✅ Automatic deduplication
- ✅ Configurable sizes

## 🔍 RAG Retrieval

### Basic Usage

```python
from knowledge_synthesis.rag_system.rag_retriever import RAGRetriever, RAGConfig

# Configuration
config = RAGConfig(
    top_k=10,              # Initial retrieval
    rerank_top_k=5,        # After reranking
    use_reranking=True,
    min_relevance_score=0.5,
)

# Create retriever
retriever = RAGRetriever(
    vector_store=vector_store,
    embedder=embedder,
    config=config,
    reranker=reranker,  # Optional
)

# Add documents
await retriever.add_documents(documents)

# Search
results = await retriever.retrieve(
    query="What is the Transformer architecture?",
    top_k=5,
)

# With context
results_with_context = await retriever.retrieve_with_context(
    query="Explain attention mechanism",
)
```

### Context Expansion

When using `retrieve_with_context()`, the system automatically retrieves adjacent chunks:

```python
{
    "content": "Main chunk content",
    "context_before": "Previous chunks...",  # Up to 3 chunks before
    "context_after": "Following chunks...",  # Up to 3 chunks after
    "metadata": {...},
    "score": 0.95,
}
```

## 🔄 Reranking

### Cross-Encoder Reranking

```python
from knowledge_synthesis.rag_system.reranker import Reranker

reranker = Reranker(
    model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# Rerank results
reranked = await reranker.rerank(
    query="transformer architecture",
    documents=["doc1 text", "doc2 text", "doc3 text"],
    top_k=3,
)
```

**Why Reranking?**
- Initial retrieval uses **bi-encoder** (fast, approximate)
- Reranking uses **cross-encoder** (slower, more accurate)
- Combines speed of retrieval with accuracy of reranking

**Performance:**
- Bi-encoder: ~1000 docs/sec
- Cross-encoder: ~10 docs/sec
- Strategy: Retrieve 10-20, rerank to top 3-5

## 🤖 Knowledge Retriever Agent

### Integration with Multi-Agent System

```python
from paper_reproduction.agents.knowledge_retriever import KnowledgeRetrieverAgent

# Create agent
knowledge_agent = KnowledgeRetrieverAgent(
    config=agent_config,
    llm_adapter=llm_adapter,
    shared_memory=shared_memory,
    experience_store=experience_store,
    rag_retriever=rag_retriever,
)

# Execute retrieval task
result = await knowledge_agent.execute_task(
    task_description="Find information about transformers",
    context={"query": "transformer architecture"},
)

# Access results
results = result.output["results"]
summary = result.output["summary"]  # LLM-generated summary
```

## 📊 Performance Optimization

### 1. Caching

**Embedding Cache:**
```python
# First call: generates embedding
emb1 = await embedder.embed_with_cache("same text")

# Second call: retrieved from cache
emb2 = await embedder.embed_with_cache("same text")  # Instant!
```

**Stats:**
```python
stats = embedder.get_stats()
# {
#     "cache_hits": 50,
#     "cache_misses": 10,
#     "cache_hit_rate": "83.3%",
# }
```

### 2. Batch Processing

```python
# Bad: One by one
for text in texts:
    emb = await embedder.embed_text(text)  # Slow

# Good: Batch
embeddings = await embedder.embed_batch(texts)  # Fast!
```

### 3. Filtering

```python
# Filter by metadata before retrieval
results = await vector_store.search(
    query_embedding=emb,
    top_k=5,
    filter={"category": "AI", "year": 2023},  # Narrow down search
)
```

## 🎯 Use Cases

### 1. Academic Paper Search

```python
# Index papers
papers = [
    {
        "content": paper_text,
        "metadata": {
            "title": "Attention Is All You Need",
            "authors": "Vaswani et al.",
            "year": 2017,
        },
    }
]

await retriever.add_documents(papers)

# Search
results = await retriever.retrieve(
    query="How does self-attention work?",
    filter={"year": {"$gte": 2015}},
)
```

### 2. Code Documentation Search

```python
# Index code and docs
docs = [
    {
        "content": function_docstring,
        "metadata": {
            "type": "function",
            "module": "transformers",
            "language": "python",
        },
    }
]

# Search with reranking
results = await retriever.retrieve_with_context(
    query="How to use BERT for classification?",
)
```

### 3. Multi-Document QA

```python
# Retrieve from multiple sources
results = []
for query in ["transformer", "attention", "encoder"]:
    r = await retriever.retrieve(query, top_k=3)
    results.extend(r)

# Deduplicate and merge
unique_results = deduplicate(results)

# Generate answer using LLM
context = "\n".join([r.document.content for r in unique_results])
answer = await llm.complete(
    f"Based on:\n{context}\n\nQuestion: {user_question}"
)
```

## 📈 Monitoring

### Statistics

```python
stats = retriever.get_stats()
```

**RAG Stats:**
```python
{
    "total_queries": 100,
    "avg_results": 4.5,
    "reranking_improvements": 35,
    "rerank_improvement_rate": "35.0%",
    "vector_store_stats": {...},
    "embedder_stats": {...},
}
```

**Vector Store Stats:**
```python
{
    "total_documents": 1000,
    "total_searches": 100,
    "total_inserts": 50,
}
```

**Embedder Stats:**
```python
{
    "total_embeddings": 500,
    "cache_hits": 200,
    "cache_hit_rate": "40.0%",
    "cache_size": 150,
}
```

## 🧪 Testing

```bash
# Run RAG tests
pytest tests/test_rag_system.py -v

# Run demo
python examples/rag_demo.py
```

## 🚀 Quick Start

```python
import asyncio
from shared_infrastructure.vector_stores.chroma_store import ChromaDBStore
from shared_infrastructure.vector_stores.base_vector_store import VectorStoreConfig
from shared_infrastructure.embeddings.openai_embedder import OpenAIEmbedder
from shared_infrastructure.embeddings.base_embedder import EmbeddingConfig
from knowledge_synthesis.rag_system.rag_retriever import RAGRetriever, RAGConfig

async def quick_start():
    # 1. Setup vector store
    vector_store = ChromaDBStore(VectorStoreConfig(
        collection_name="demo",
        persist_directory="./demo_db",
    ))
    await vector_store.initialize()

    # 2. Setup embedder
    embedder = OpenAIEmbedder(EmbeddingConfig(
        model_name="text-embedding-ada-002",
        dimension=1536,
    ))

    # 3. Create RAG retriever
    retriever = RAGRetriever(
        vector_store=vector_store,
        embedder=embedder,
        config=RAGConfig(top_k=5),
    )

    # 4. Add documents
    docs = [{"content": "AI is amazing", "id": "doc1"}]
    await retriever.add_documents(docs)

    # 5. Search
    results = await retriever.retrieve("What is AI?")
    print(results)

asyncio.run(quick_start())
```

## 📚 Advanced Topics

### Custom Vector Store

```python
from shared_infrastructure.vector_stores.base_vector_store import BaseVectorStore

class MyVectorStore(BaseVectorStore):
    async def initialize(self):
        # Your implementation
        pass

    async def add_documents(self, documents, batch_size=100):
        # Your implementation
        pass

    # ... implement other abstract methods
```

### Custom Embedder

```python
from shared_infrastructure.embeddings.base_embedder import BaseEmbedder

class MyEmbedder(BaseEmbedder):
    async def embed_text(self, text):
        # Your implementation
        return embedding

    async def embed_batch(self, texts):
        # Your implementation
        return embeddings
```

---

**Key Features:**
- ✅ Production-ready RAG implementation
- ✅ Multiple vector store backends
- ✅ Flexible embedding options
- ✅ Smart document processing
- ✅ Context-aware retrieval
- ✅ Cross-encoder reranking
- ✅ Performance optimization
- ✅ Comprehensive monitoring
