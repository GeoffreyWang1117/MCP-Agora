"""
Citation and Source Tracking System
引用和来源追踪系统 - 跟踪和格式化检索结果的来源
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class CitationStyle(Enum):
    """引用格式"""
    APA = "apa"        # American Psychological Association
    MLA = "mla"        # Modern Language Association
    CHICAGO = "chicago"  # Chicago Manual of Style
    IEEE = "ieee"      # Institute of Electrical and Electronics Engineers
    PLAIN = "plain"    # 简单格式


@dataclass
class Source:
    """来源信息"""
    source_id: str
    title: str
    source_type: str  # "paper", "book", "webpage", "document", etc.
    authors: List[str] = field(default_factory=list)
    year: Optional[int] = None
    url: Optional[str] = None
    doi: Optional[str] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Citation:
    """引用"""
    citation_id: str
    source: Source
    quoted_text: str
    context: str
    relevance_score: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class CitationTracker:
    """
    引用追踪器

    功能：
    - 追踪检索结果的来源
    - 生成多种格式的引用
    - 去重和聚合引用
    - 生成参考文献列表
    """

    def __init__(
        self,
        default_style: CitationStyle = CitationStyle.APA,
    ):
        """
        初始化引用追踪器

        Args:
            default_style: 默认引用格式
        """
        self.default_style = default_style

        # 存储所有引用
        self._citations: Dict[str, Citation] = {}

        # 存储所有来源
        self._sources: Dict[str, Source] = {}

        self._stats = {
            "citations_tracked": 0,
            "sources_tracked": 0,
            "citations_formatted": 0,
        }

        logger.info(f"Citation tracker initialized: style={default_style.value}")

    def add_source(self, source: Source) -> str:
        """
        添加来源

        Args:
            source: 来源信息

        Returns:
            来源ID
        """
        if source.source_id not in self._sources:
            self._sources[source.source_id] = source
            self._stats["sources_tracked"] += 1
            logger.debug(f"Added source: {source.source_id}")

        return source.source_id

    def add_citation(
        self,
        source: Source,
        quoted_text: str,
        context: str,
        relevance_score: float,
        citation_id: Optional[str] = None,
    ) -> Citation:
        """
        添加引用

        Args:
            source: 来源
            quoted_text: 引用文本
            context: 上下文
            relevance_score: 相关性分数
            citation_id: 引用ID（可选）

        Returns:
            引用对象
        """
        # 确保来源已添加
        self.add_source(source)

        # 生成引用ID
        if not citation_id:
            citation_id = f"cite_{len(self._citations) + 1}"

        # 创建引用
        citation = Citation(
            citation_id=citation_id,
            source=source,
            quoted_text=quoted_text,
            context=context,
            relevance_score=relevance_score,
        )

        self._citations[citation_id] = citation
        self._stats["citations_tracked"] += 1

        logger.debug(f"Added citation: {citation_id} from source {source.source_id}")

        return citation

    def format_citation(
        self,
        citation_id: str,
        style: Optional[CitationStyle] = None,
        include_quote: bool = False,
    ) -> str:
        """
        格式化引用

        Args:
            citation_id: 引用ID
            style: 引用格式（None表示使用默认格式）
            include_quote: 是否包含引用文本

        Returns:
            格式化的引用文本
        """
        citation = self._citations.get(citation_id)
        if not citation:
            return f"[Citation {citation_id} not found]"

        style = style or self.default_style
        source = citation.source

        self._stats["citations_formatted"] += 1

        # 根据格式生成引用
        if style == CitationStyle.APA:
            formatted = self._format_apa(source)
        elif style == CitationStyle.MLA:
            formatted = self._format_mla(source)
        elif style == CitationStyle.CHICAGO:
            formatted = self._format_chicago(source)
        elif style == CitationStyle.IEEE:
            formatted = self._format_ieee(source)
        else:  # PLAIN
            formatted = self._format_plain(source)

        # 如果需要，添加引用文本
        if include_quote and citation.quoted_text:
            quote_preview = citation.quoted_text[:200]
            if len(citation.quoted_text) > 200:
                quote_preview += "..."
            formatted += f'\n  Quote: "{quote_preview}"'

        return formatted

    def _format_apa(self, source: Source) -> str:
        """APA格式"""
        # Author, A. A. (Year). Title. Source.
        authors_str = self._format_authors_apa(source.authors)
        year_str = f"({source.year})" if source.year else "(n.d.)"

        citation = f"{authors_str} {year_str}. {source.title}."

        if source.url:
            citation += f" Retrieved from {source.url}"
        elif source.doi:
            citation += f" https://doi.org/{source.doi}"

        if source.page_number:
            citation += f" (p. {source.page_number})"

        return citation

    def _format_mla(self, source: Source) -> str:
        """MLA格式"""
        # Author. "Title." Source, Year.
        authors_str = self._format_authors_mla(source.authors)

        citation = f'{authors_str}. "{source.title}."'

        if source.year:
            citation += f" {source.year}."

        if source.url:
            citation += f" <{source.url}>"

        if source.page_number:
            citation += f" {source.page_number}."

        return citation

    def _format_chicago(self, source: Source) -> str:
        """Chicago格式"""
        # Author. Title. Publisher, Year.
        authors_str = self._format_authors_chicago(source.authors)
        year_str = str(source.year) if source.year else "n.d."

        citation = f"{authors_str}. {source.title}. {year_str}."

        if source.page_number:
            citation += f" {source.page_number}."

        return citation

    def _format_ieee(self, source: Source) -> str:
        """IEEE格式"""
        # [1] A. Author, "Title," Source, Year.
        authors_str = self._format_authors_ieee(source.authors)
        year_str = str(source.year) if source.year else "n.d."

        citation = f'{authors_str}, "{source.title}," {year_str}.'

        if source.doi:
            citation += f" doi: {source.doi}."

        return citation

    def _format_plain(self, source: Source) -> str:
        """简单格式"""
        parts = []

        if source.authors:
            parts.append(", ".join(source.authors))

        parts.append(f'"{source.title}"')

        if source.year:
            parts.append(f"({source.year})")

        if source.page_number:
            parts.append(f"p.{source.page_number}")

        if source.url:
            parts.append(source.url)

        return " - ".join(parts)

    def _format_authors_apa(self, authors: List[str]) -> str:
        """APA作者格式"""
        if not authors:
            return "Anonymous"

        if len(authors) == 1:
            return authors[0]
        elif len(authors) == 2:
            return f"{authors[0]} & {authors[1]}"
        else:
            return f"{authors[0]} et al."

    def _format_authors_mla(self, authors: List[str]) -> str:
        """MLA作者格式"""
        if not authors:
            return "Anonymous"

        if len(authors) == 1:
            return authors[0]
        else:
            return f"{authors[0]}, et al"

    def _format_authors_chicago(self, authors: List[str]) -> str:
        """Chicago作者格式"""
        if not authors:
            return "Anonymous"

        if len(authors) == 1:
            return authors[0]
        elif len(authors) == 2:
            return f"{authors[0]} and {authors[1]}"
        else:
            return f"{authors[0]} et al."

    def _format_authors_ieee(self, authors: List[str]) -> str:
        """IEEE作者格式"""
        if not authors:
            return "Anonymous"

        # IEEE uses initials
        formatted = []
        for author in authors[:3]:  # Max 3 authors
            # Simple format (assuming "FirstName LastName")
            parts = author.split()
            if len(parts) >= 2:
                formatted.append(f"{parts[0][0]}. {parts[-1]}")
            else:
                formatted.append(author)

        if len(authors) > 3:
            return ", ".join(formatted) + " et al."
        else:
            return ", ".join(formatted)

    def generate_bibliography(
        self,
        style: Optional[CitationStyle] = None,
        sort_by: str = "author",  # "author", "year", "title"
    ) -> str:
        """
        生成参考文献列表

        Args:
            style: 引用格式
            sort_by: 排序方式

        Returns:
            参考文献列表文本
        """
        style = style or self.default_style

        # 获取所有唯一的来源
        sources = list(self._sources.values())

        # 排序
        if sort_by == "author":
            sources.sort(key=lambda s: s.authors[0] if s.authors else "")
        elif sort_by == "year":
            sources.sort(key=lambda s: s.year if s.year else 0)
        elif sort_by == "title":
            sources.sort(key=lambda s: s.title)

        # 格式化
        bibliography_lines = ["References:", ""]

        for i, source in enumerate(sources, 1):
            # 创建临时引用
            temp_citation = Citation(
                citation_id=f"temp_{i}",
                source=source,
                quoted_text="",
                context="",
                relevance_score=0.0,
            )

            self._citations[f"temp_{i}"] = temp_citation

            formatted = self.format_citation(f"temp_{i}", style)

            if style == CitationStyle.IEEE:
                bibliography_lines.append(f"[{i}] {formatted}")
            else:
                bibliography_lines.append(formatted)

            # 清理临时引用
            del self._citations[f"temp_{i}"]

        return "\n".join(bibliography_lines)

    def get_citations_by_source(self, source_id: str) -> List[Citation]:
        """
        获取特定来源的所有引用

        Args:
            source_id: 来源ID

        Returns:
            引用列表
        """
        return [
            citation
            for citation in self._citations.values()
            if citation.source.source_id == source_id
        ]

    def get_top_sources(self, top_k: int = 5) -> List[tuple]:
        """
        获取被引用最多的来源

        Args:
            top_k: 返回数量

        Returns:
            (来源, 引用次数)列表
        """
        source_counts = {}

        for citation in self._citations.values():
            source_id = citation.source.source_id
            source_counts[source_id] = source_counts.get(source_id, 0) + 1

        # 排序
        sorted_sources = sorted(
            source_counts.items(),
            key=lambda x: x[1],
            reverse=True,
        )

        # 返回top-k
        result = []
        for source_id, count in sorted_sources[:top_k]:
            source = self._sources.get(source_id)
            if source:
                result.append((source, count))

        return result

    def merge_duplicate_sources(self):
        """
        合并重复的来源

        基于title和authors识别重复
        """
        # 创建来源指纹
        fingerprints = {}

        for source_id, source in self._sources.items():
            fingerprint = (
                source.title.lower().strip(),
                tuple(sorted(a.lower() for a in source.authors)),
            )

            if fingerprint not in fingerprints:
                fingerprints[fingerprint] = source_id
            else:
                # 发现重复，更新所有引用
                original_id = fingerprints[fingerprint]

                for citation in self._citations.values():
                    if citation.source.source_id == source_id:
                        citation.source = self._sources[original_id]

                # 删除重复来源
                del self._sources[source_id]

        logger.info(f"Merged duplicate sources, {len(self._sources)} unique sources remain")

    def clear(self):
        """清空所有引用和来源"""
        self._citations.clear()
        self._sources.clear()

        logger.info("Citation tracker cleared")

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "current_citations": len(self._citations),
            "current_sources": len(self._sources),
        }
