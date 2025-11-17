"""
Knowledge Retriever Agent
知识检索智能体 - 基于RAG的智能检索
"""

from typing import Any, Dict, List
import logging

from .base_agent import BaseResearchAgent, AgentRole
from knowledge_synthesis.rag_system.rag_retriever import RAGRetriever
from shared_infrastructure.memory.shared_memory import MemoryType

logger = logging.getLogger(__name__)


class KnowledgeRetrieverAgent(BaseResearchAgent):
    """
    知识检索智能体

    职责：
    - 基于RAG的语义检索
    - 多文档知识整合
    - 上下文感知检索
    - 结果质量评估
    """

    def __init__(
        self,
        config,
        llm_adapter,
        shared_memory,
        experience_store,
        rag_retriever: RAGRetriever,
    ):
        """
        初始化知识检索智能体

        Args:
            rag_retriever: RAG检索器
        """
        super().__init__(config, llm_adapter, shared_memory, experience_store)
        self.rag_retriever = rag_retriever

        logger.info("Knowledge Retriever Agent initialized with RAG")

    async def _execute_task_impl(
        self,
        task_description: str,
        context: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """执行知识检索任务"""

        query = context.get("query", task_description)
        retrieval_mode = kwargs.get("retrieval_mode", "semantic")  # semantic, hybrid, keyword
        include_context = kwargs.get("include_context", True)

        logger.info(f"[{self.config.agent_id}] Retrieving knowledge for: {query[:100]}...")

        # 执行RAG检索
        if include_context:
            results = await self.rag_retriever.retrieve_with_context(query)
        else:
            search_results = await self.rag_retriever.retrieve(query)
            results = [
                {
                    "content": r.document.content,
                    "metadata": r.document.metadata,
                    "score": r.score,
                    "rank": r.rank,
                }
                for r in search_results
            ]

        logger.info(f"Retrieved {len(results)} relevant documents")

        # 生成检索摘要
        summary = await self._generate_retrieval_summary(query, results)

        # 保存到共享内存
        await self.memory.write(
            key="knowledge_retrieval_results",
            value={
                "query": query,
                "results": results,
                "summary": summary,
                "total_results": len(results),
            },
            memory_type=MemoryType.WORKING,
            agent_id=self.config.agent_id,
            ttl=3600,
        )

        return {
            "query": query,
            "results": results,
            "summary": summary,
            "retrieval_stats": self.rag_retriever.get_stats(),
        }

    async def _generate_retrieval_summary(
        self,
        query: str,
        results: List[Dict[str, Any]],
    ) -> str:
        """生成检索结果摘要"""

        if not results:
            return "No relevant documents found."

        # 准备内容
        retrieved_content = "\n\n".join([
            f"[Document {i+1}] (Score: {r.get('score', 0):.2f})\n{r.get('content', '')[:500]}..."
            for i, r in enumerate(results[:3])  # 只用前3个
        ])

        # 使用LLM生成摘要
        system_prompt = """You are a knowledge synthesis expert.
Summarize the retrieved documents in relation to the query.

Focus on:
- Key information relevant to the query
- Common themes across documents
- Important details and insights
- Gaps in the retrieved knowledge

Be concise but comprehensive."""

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Query: {query}\n\nRetrieved Documents:\n{retrieved_content}\n\nProvide a synthesis:"
            },
        ]

        summary = await self._call_llm(messages)

        return summary

    def _get_task_type(self) -> str:
        """获取任务类型"""
        return "knowledge_retrieval"

    async def retrieve_for_query(
        self,
        query: str,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """便捷方法：检索知识"""
        result = await self.execute_task(
            task_description=f"Retrieve knowledge for: {query}",
            context={"query": query},
            top_k=top_k,
        )

        return result.output if result.success else {}

    async def multi_query_retrieve(
        self,
        queries: List[str],
    ) -> Dict[str, Any]:
        """多查询检索"""
        all_results = []

        for query in queries:
            results = await self.rag_retriever.retrieve(query)
            all_results.extend([
                {
                    "query": query,
                    "content": r.document.content,
                    "score": r.score,
                    "metadata": r.document.metadata,
                }
                for r in results
            ])

        # 去重和重排序
        unique_results = self._deduplicate_results(all_results)

        return {
            "queries": queries,
            "results": unique_results,
            "total_queries": len(queries),
            "total_results": len(unique_results),
        }

    def _deduplicate_results(
        self,
        results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """去除重复结果"""
        seen_content = set()
        unique = []

        for result in results:
            content_key = result["content"][:100]  # 使用前100字符作为键
            if content_key not in seen_content:
                seen_content.add(content_key)
                unique.append(result)

        # 按分数排序
        unique.sort(key=lambda x: x.get("score", 0), reverse=True)

        return unique
