"""
Contextual Compressor for RAG
上下文压缩器 - 压缩检索到的长上下文以适应token限制
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from enum import Enum
import logging
import re

logger = logging.getLogger(__name__)


class CompressionMethod(Enum):
    """压缩方法"""
    EXTRACTIVE = "extractive"      # 提取式（保留最相关的句子）
    ABSTRACTIVE = "abstractive"     # 摘要式（使用LLM生成摘要）
    HYBRID = "hybrid"               # 混合式（先提取，再摘要）
    TRUNCATE = "truncate"           # 截断式（简单截断）


@dataclass
class CompressedContext:
    """压缩后的上下文"""
    original_text: str
    compressed_text: str
    compression_ratio: float
    method: CompressionMethod
    preserved_sentences: List[str]
    metadata: Dict[str, Any]


class ContextualCompressor:
    """
    上下文压缩器

    功能：
    - 提取式压缩（保留最相关句子）
    - 摘要式压缩（LLM生成摘要）
    - Token预算管理
    - 智能句子选择
    """

    def __init__(
        self,
        max_tokens: int = 2000,
        chars_per_token: float = 4.0,  # 平均每个token的字符数
    ):
        """
        初始化上下文压缩器

        Args:
            max_tokens: 最大token数
            chars_per_token: 每个token的平均字符数
        """
        self.max_tokens = max_tokens
        self.chars_per_token = chars_per_token
        self.max_chars = int(max_tokens * chars_per_token)

        self._stats = {
            "compressions": 0,
            "total_original_chars": 0,
            "total_compressed_chars": 0,
        }

        logger.info(
            f"Contextual compressor initialized: "
            f"max_tokens={max_tokens}, max_chars={self.max_chars}"
        )

    async def compress(
        self,
        text: str,
        query: str,
        method: CompressionMethod = CompressionMethod.EXTRACTIVE,
        llm_adapter=None,
    ) -> CompressedContext:
        """
        压缩文本上下文

        Args:
            text: 原始文本
            query: 查询（用于确定相关性）
            method: 压缩方法
            llm_adapter: LLM适配器（摘要式压缩需要）

        Returns:
            压缩后的上下文
        """
        self._stats["compressions"] += 1
        self._stats["total_original_chars"] += len(text)

        # 如果文本已经足够短，直接返回
        if len(text) <= self.max_chars:
            logger.debug("Text already within limit, no compression needed")
            return CompressedContext(
                original_text=text,
                compressed_text=text,
                compression_ratio=1.0,
                method=method,
                preserved_sentences=[text],
                metadata={"skipped": True},
            )

        # 根据方法选择压缩策略
        if method == CompressionMethod.EXTRACTIVE:
            result = await self._compress_extractive(text, query)

        elif method == CompressionMethod.ABSTRACTIVE:
            if not llm_adapter:
                logger.warning("LLM adapter required for abstractive compression, falling back to extractive")
                result = await self._compress_extractive(text, query)
            else:
                result = await self._compress_abstractive(text, query, llm_adapter)

        elif method == CompressionMethod.HYBRID:
            result = await self._compress_hybrid(text, query, llm_adapter)

        elif method == CompressionMethod.TRUNCATE:
            result = await self._compress_truncate(text)

        else:
            raise ValueError(f"Unknown compression method: {method}")

        self._stats["total_compressed_chars"] += len(result.compressed_text)

        logger.info(
            f"Compressed: {len(text)} -> {len(result.compressed_text)} chars "
            f"(ratio: {result.compression_ratio:.2f})"
        )

        return result

    async def _compress_extractive(
        self,
        text: str,
        query: str,
    ) -> CompressedContext:
        """
        提取式压缩

        保留与查询最相关的句子

        Args:
            text: 原始文本
            query: 查询

        Returns:
            压缩结果
        """
        # 1. 分割成句子
        sentences = self._split_into_sentences(text)

        if not sentences:
            return CompressedContext(
                original_text=text,
                compressed_text="",
                compression_ratio=0.0,
                method=CompressionMethod.EXTRACTIVE,
                preserved_sentences=[],
                metadata={},
            )

        # 2. 计算每个句子的相关性分数
        scored_sentences = []

        query_terms = set(self._tokenize(query.lower()))

        for i, sentence in enumerate(sentences):
            score = self._calculate_sentence_relevance(
                sentence,
                query_terms,
                position=i,
                total=len(sentences),
            )
            scored_sentences.append((score, sentence))

        # 3. 按分数排序
        scored_sentences.sort(reverse=True, key=lambda x: x[0])

        # 4. 选择句子直到达到token限制
        selected_sentences = []
        current_chars = 0

        for score, sentence in scored_sentences:
            sentence_chars = len(sentence)

            if current_chars + sentence_chars <= self.max_chars:
                selected_sentences.append(sentence)
                current_chars += sentence_chars
            else:
                # 尝试部分包含（如果还有很多空间）
                remaining = self.max_chars - current_chars
                if remaining > 100:  # 至少100个字符
                    truncated = sentence[:remaining].rsplit(' ', 1)[0] + "..."
                    selected_sentences.append(truncated)
                break

        # 5. 重新排序句子（保持原始顺序）
        selected_with_indices = []
        for selected in selected_sentences:
            for i, original in enumerate(sentences):
                if original == selected or original.startswith(selected.rstrip("...")):
                    selected_with_indices.append((i, selected))
                    break

        selected_with_indices.sort(key=lambda x: x[0])
        ordered_sentences = [s for _, s in selected_with_indices]

        # 6. 组合压缩文本
        compressed = " ".join(ordered_sentences)

        compression_ratio = len(compressed) / len(text) if text else 0.0

        return CompressedContext(
            original_text=text,
            compressed_text=compressed,
            compression_ratio=compression_ratio,
            method=CompressionMethod.EXTRACTIVE,
            preserved_sentences=ordered_sentences,
            metadata={
                "total_sentences": len(sentences),
                "preserved_sentences": len(ordered_sentences),
            },
        )

    async def _compress_abstractive(
        self,
        text: str,
        query: str,
        llm_adapter,
    ) -> CompressedContext:
        """
        摘要式压缩

        使用LLM生成简洁的摘要

        Args:
            text: 原始文本
            query: 查询
            llm_adapter: LLM适配器

        Returns:
            压缩结果
        """
        # 构建提示
        max_words = self.max_tokens // 1.3  # 估算单词数

        system_prompt = f"""You are an expert at creating concise summaries.
Your task is to compress the given text while preserving information relevant to the query.
Keep the summary under {int(max_words)} words."""

        user_prompt = f"""Query: {query}

Text to compress:
{text[:5000]}  # 限制输入长度

Create a concise summary that preserves information relevant to the query."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = await llm_adapter.complete(messages)
            compressed = response.content

            # 确保不超过限制
            if len(compressed) > self.max_chars:
                compressed = compressed[:self.max_chars].rsplit(' ', 1)[0] + "..."

            compression_ratio = len(compressed) / len(text) if text else 0.0

            return CompressedContext(
                original_text=text,
                compressed_text=compressed,
                compression_ratio=compression_ratio,
                method=CompressionMethod.ABSTRACTIVE,
                preserved_sentences=[compressed],
                metadata={"llm_generated": True},
            )

        except Exception as e:
            logger.error(f"Abstractive compression failed: {e}")
            # Fallback to extractive
            return await self._compress_extractive(text, query)

    async def _compress_hybrid(
        self,
        text: str,
        query: str,
        llm_adapter,
    ) -> CompressedContext:
        """
        混合式压缩

        先提取相关句子，再用LLM生成摘要

        Args:
            text: 原始文本
            query: 查询
            llm_adapter: LLM适配器

        Returns:
            压缩结果
        """
        # 步骤1: 提取式压缩（保留更多内容）
        temp_max_chars = self.max_chars * 2  # 暂时允许2倍长度
        original_max = self.max_chars
        self.max_chars = temp_max_chars

        extractive_result = await self._compress_extractive(text, query)

        self.max_chars = original_max  # 恢复原始限制

        # 步骤2: 对提取的内容进行摘要
        if llm_adapter:
            abstractive_result = await self._compress_abstractive(
                extractive_result.compressed_text,
                query,
                llm_adapter,
            )

            return CompressedContext(
                original_text=text,
                compressed_text=abstractive_result.compressed_text,
                compression_ratio=len(abstractive_result.compressed_text) / len(text),
                method=CompressionMethod.HYBRID,
                preserved_sentences=abstractive_result.preserved_sentences,
                metadata={
                    "extractive_ratio": extractive_result.compression_ratio,
                    "abstractive_ratio": abstractive_result.compression_ratio,
                },
            )
        else:
            # 如果没有LLM，只返回提取式结果
            extractive_result.method = CompressionMethod.HYBRID
            return extractive_result

    async def _compress_truncate(self, text: str) -> CompressedContext:
        """
        截断式压缩

        简单地截断到最大长度

        Args:
            text: 原始文本

        Returns:
            压缩结果
        """
        if len(text) <= self.max_chars:
            compressed = text
        else:
            # 在单词边界处截断
            compressed = text[:self.max_chars].rsplit(' ', 1)[0] + "..."

        compression_ratio = len(compressed) / len(text) if text else 0.0

        return CompressedContext(
            original_text=text,
            compressed_text=compressed,
            compression_ratio=compression_ratio,
            method=CompressionMethod.TRUNCATE,
            preserved_sentences=[compressed],
            metadata={},
        )

    def _split_into_sentences(self, text: str) -> List[str]:
        """
        分割成句子

        Args:
            text: 文本

        Returns:
            句子列表
        """
        # 使用正则表达式分割句子
        # 支持英文和中文句号
        pattern = r'([.!?。！？]+[\s"])'

        sentences = re.split(pattern, text)

        # 重新组合句子和标点
        result = []
        for i in range(0, len(sentences) - 1, 2):
            sentence = sentences[i] + (sentences[i + 1] if i + 1 < len(sentences) else "")
            sentence = sentence.strip()
            if sentence:
                result.append(sentence)

        # 添加最后一个句子（如果没有标点结尾）
        if sentences and not re.search(pattern, sentences[-1]):
            last = sentences[-1].strip()
            if last:
                result.append(last)

        return result

    def _tokenize(self, text: str) -> List[str]:
        """
        简单分词

        Args:
            text: 文本

        Returns:
            词列表
        """
        # 简单的空格分词
        words = re.findall(r'\w+', text.lower())
        return words

    def _calculate_sentence_relevance(
        self,
        sentence: str,
        query_terms: set,
        position: int,
        total: int,
    ) -> float:
        """
        计算句子的相关性分数

        Args:
            sentence: 句子
            query_terms: 查询词集合
            position: 句子位置
            total: 总句子数

        Returns:
            相关性分数
        """
        score = 0.0

        # 1. Term overlap（词重叠）
        sentence_terms = set(self._tokenize(sentence.lower()))
        overlap = query_terms & sentence_terms
        term_score = len(overlap) / len(query_terms) if query_terms else 0.0
        score += term_score * 10.0

        # 2. Position bonus（位置加分）
        # 开头和结尾的句子通常更重要
        if position < 2:
            score += 2.0  # 开头句子
        elif position >= total - 2:
            score += 1.5  # 结尾句子

        # 3. Length penalty（长度惩罚）
        # 过短或过长的句子降低分数
        if len(sentence) < 20:
            score -= 1.0
        elif len(sentence) > 500:
            score -= 0.5

        # 4. Keyword bonus（关键词加分）
        keywords = ["important", "significant", "key", "main", "primary", "重要", "关键", "主要"]
        if any(kw in sentence.lower() for kw in keywords):
            score += 1.0

        return score

    async def compress_batch(
        self,
        texts: List[str],
        query: str,
        method: CompressionMethod = CompressionMethod.EXTRACTIVE,
        llm_adapter=None,
    ) -> List[CompressedContext]:
        """
        批量压缩

        Args:
            texts: 文本列表
            query: 查询
            method: 压缩方法
            llm_adapter: LLM适配器

        Returns:
            压缩结果列表
        """
        import asyncio

        tasks = [
            self.compress(text, query, method, llm_adapter)
            for text in texts
        ]

        results = await asyncio.gather(*tasks)

        return results

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        avg_compression = 0.0
        if self._stats["total_original_chars"] > 0:
            avg_compression = (
                self._stats["total_compressed_chars"] /
                self._stats["total_original_chars"]
            )

        return {
            **self._stats,
            "average_compression_ratio": avg_compression,
        }
