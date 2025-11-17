"""
Query Rewriter
查询改写器 - LLM驱动的查询优化
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum
import logging

from shared_infrastructure.llm_adapters.base_llm import BaseLLMAdapter

logger = logging.getLogger(__name__)


class RewriteStrategy(Enum):
    """改写策略"""
    EXPANSION = "expansion"        # 查询扩展
    DECOMPOSITION = "decomposition"  # 查询分解
    CORRECTION = "correction"      # 拼写/语法纠正
    MULTI_QUERY = "multi_query"    # 多查询生成
    HYDE = "hyde"                  # 假设文档嵌入


@dataclass
class QueryRewriteConfig:
    """查询改写配置"""
    default_strategy: RewriteStrategy = RewriteStrategy.EXPANSION
    max_expansions: int = 3
    max_decompositions: int = 5
    temperature: float = 0.7
    use_caching: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


class QueryRewriter:
    """
    查询改写器

    使用LLM改进查询质量：
    1. 查询扩展 - 添加同义词、相关术语
    2. 查询分解 - 将复杂查询拆分为子查询
    3. 拼写纠正 - 修复typos和语法错误
    4. 多查询生成 - 生成多个查询变体
    5. HyDE - 生成假设答案文档
    """

    def __init__(
        self,
        llm_adapter: BaseLLMAdapter,
        config: QueryRewriteConfig,
    ):
        """
        初始化查询改写器

        Args:
            llm_adapter: LLM适配器
            config: 改写配置
        """
        self.llm = llm_adapter
        self.config = config

        self._stats = {
            "total_rewrites": 0,
            "expansions": 0,
            "decompositions": 0,
            "corrections": 0,
            "multi_queries": 0,
            "hyde": 0,
        }

        logger.info("Query Rewriter initialized")

    async def rewrite(
        self,
        query: str,
        strategy: Optional[RewriteStrategy] = None,
    ) -> Dict[str, Any]:
        """
        改写查询

        Args:
            query: 原始查询
            strategy: 改写策略

        Returns:
            改写结果字典
        """
        self._stats["total_rewrites"] += 1
        strategy = strategy or self.config.default_strategy

        if strategy == RewriteStrategy.EXPANSION:
            return await self._expand_query(query)
        elif strategy == RewriteStrategy.DECOMPOSITION:
            return await self._decompose_query(query)
        elif strategy == RewriteStrategy.CORRECTION:
            return await self._correct_query(query)
        elif strategy == RewriteStrategy.MULTI_QUERY:
            return await self._generate_multi_queries(query)
        else:  # HYDE
            return await self._hyde(query)

    async def _expand_query(self, query: str) -> Dict[str, Any]:
        """
        查询扩展

        添加同义词、相关术语、更详细的描述
        """
        self._stats["expansions"] += 1

        system_prompt = """You are a query expansion expert.
Expand the user's query by adding:
- Synonyms and related terms
- More detailed descriptions
- Common variations

Provide 2-3 expanded versions of the query.
Format: Return a JSON array of expanded queries."""

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Original query: {query}\n\nExpand this query:"
            },
        ]

        response = await self.llm.complete(messages)

        # 解析响应
        try:
            import json
            import re

            # 尝试提取JSON
            json_match = re.search(r'\[.*?\]', response.content, re.DOTALL)
            if json_match:
                expanded_queries = json.loads(json_match.group())
            else:
                # 按行分割
                expanded_queries = [
                    line.strip().strip('-').strip()
                    for line in response.content.split('\n')
                    if line.strip() and len(line.strip()) > 10
                ]

            # 限制数量
            expanded_queries = expanded_queries[:self.config.max_expansions]

        except:
            logger.warning("Failed to parse expanded queries, using original")
            expanded_queries = [query]

        logger.info(f"Query expanded: {len(expanded_queries)} variants generated")

        return {
            "original_query": query,
            "expanded_queries": expanded_queries,
            "strategy": "expansion",
        }

    async def _decompose_query(self, query: str) -> Dict[str, Any]:
        """
        查询分解

        将复杂查询分解为多个简单子查询
        """
        self._stats["decompositions"] += 1

        system_prompt = """You are a query decomposition expert.
Break down complex queries into simpler sub-queries that can be answered independently.

For example:
Complex: "Compare transformers and RNNs for machine translation"
Sub-queries:
1. What are transformers in machine translation?
2. What are RNNs in machine translation?
3. How do transformers compare to RNNs?

Return sub-queries as a JSON array."""

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Query: {query}\n\nDecompose into sub-queries:"
            },
        ]

        response = await self.llm.complete(messages)

        # 解析
        try:
            import json
            import re

            # 提取JSON
            json_match = re.search(r'\[.*?\]', response.content, re.DOTALL)
            if json_match:
                sub_queries = json.loads(json_match.group())
            else:
                # 提取编号列表
                sub_queries = []
                for line in response.content.split('\n'):
                    line = line.strip()
                    # 匹配 "1. " 或 "1) " 开头的行
                    match = re.match(r'^\d+[\.)]\s*(.+)$', line)
                    if match:
                        sub_queries.append(match.group(1).strip())

            sub_queries = sub_queries[:self.config.max_decompositions]

        except:
            logger.warning("Failed to parse sub-queries, using original")
            sub_queries = [query]

        logger.info(f"Query decomposed: {len(sub_queries)} sub-queries generated")

        return {
            "original_query": query,
            "sub_queries": sub_queries,
            "strategy": "decomposition",
        }

    async def _correct_query(self, query: str) -> Dict[str, Any]:
        """
        查询纠正

        修复拼写错误和语法问题
        """
        self._stats["corrections"] += 1

        system_prompt = """You are a query correction expert.
Fix spelling, grammar, and formatting issues in the query.
Return only the corrected query, nothing else."""

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Correct this query: {query}"
            },
        ]

        response = await self.llm.complete(messages)
        corrected_query = response.content.strip()

        logger.info(f"Query corrected: '{query}' → '{corrected_query}'")

        return {
            "original_query": query,
            "corrected_query": corrected_query,
            "strategy": "correction",
        }

    async def _generate_multi_queries(self, query: str) -> Dict[str, Any]:
        """
        多查询生成

        生成多个不同角度的查询变体
        """
        self._stats["multi_queries"] += 1

        system_prompt = """You are a multi-query generation expert.
Generate 3-5 different ways to ask the same question, each from a different perspective or angle.

Example:
Original: "How does BERT work?"
Variations:
1. What is the architecture of BERT?
2. Explain the training process of BERT
3. How does BERT differ from previous language models?
4. What are the key components of BERT?

Return as JSON array."""

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Generate query variations for: {query}"
            },
        ]

        response = await self.llm.complete(messages)

        # 解析
        try:
            import json
            import re

            json_match = re.search(r'\[.*?\]', response.content, re.DOTALL)
            if json_match:
                query_variants = json.loads(json_match.group())
            else:
                query_variants = [
                    line.strip().strip('-').strip().strip('0123456789.)').strip()
                    for line in response.content.split('\n')
                    if line.strip() and len(line.strip()) > 10
                ]

            query_variants = query_variants[:5]

        except:
            logger.warning("Failed to parse query variants, using original")
            query_variants = [query]

        logger.info(f"Generated {len(query_variants)} query variants")

        return {
            "original_query": query,
            "query_variants": query_variants,
            "strategy": "multi_query",
        }

    async def _hyde(self, query: str) -> Dict[str, Any]:
        """
        HyDE (Hypothetical Document Embeddings)

        生成假设的答案文档，然后用该文档进行检索
        这通常比直接用问题检索效果更好
        """
        self._stats["hyde"] += 1

        system_prompt = """You are an expert in the domain.
Generate a hypothetical answer to the user's question as if you were writing a passage from a research paper or documentation.
Be detailed and technical. Write 2-3 paragraphs."""

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Question: {query}\n\nGenerate a hypothetical answer:"
            },
        ]

        response = await self.llm.complete(messages)
        hypothetical_doc = response.content.strip()

        logger.info(f"HyDE: Generated {len(hypothetical_doc)} chars hypothetical document")

        return {
            "original_query": query,
            "hypothetical_document": hypothetical_doc,
            "strategy": "hyde",
        }

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "config": {
                "default_strategy": self.config.default_strategy.value,
                "max_expansions": self.config.max_expansions,
            }
        }
