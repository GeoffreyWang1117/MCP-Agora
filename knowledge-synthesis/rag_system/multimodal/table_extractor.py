"""
Table Extractor for Multimodal RAG
表格提取器 - 从文档中提取和理解表格
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class ExtractedTable:
    """提取的表格"""
    table_id: str
    page_number: int
    caption: str
    headers: List[str]
    rows: List[List[str]]
    text_representation: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class TableExtractor:
    """
    表格提取器

    功能：
    - 从PDF检测表格
    - 提取表格结构
    - 转换为文本表示
    - 提取表格标题
    """

    def __init__(self):
        """初始化表格提取器"""
        self._stats = {
            "tables_extracted": 0,
            "rows_extracted": 0,
        }

        logger.info("Table extractor initialized")

    async def extract_tables_from_pdf(
        self,
        pdf_path: str,
        pages: Optional[List[int]] = None,
    ) -> List[ExtractedTable]:
        """
        从PDF提取表格

        Args:
            pdf_path: PDF文件路径
            pages: 要处理的页码列表（None表示全部）

        Returns:
            提取的表格列表
        """
        try:
            # 尝试使用camelot（精确度高但慢）
            try:
                import camelot
                use_camelot = True
            except ImportError:
                use_camelot = False
                logger.warning("Camelot not installed, using fallback method")

            if use_camelot:
                return await self._extract_with_camelot(pdf_path, pages)
            else:
                return await self._extract_with_pdfplumber(pdf_path, pages)

        except Exception as e:
            logger.error(f"Failed to extract tables: {e}")
            return []

    async def _extract_with_camelot(
        self,
        pdf_path: str,
        pages: Optional[List[int]],
    ) -> List[ExtractedTable]:
        """使用Camelot提取表格（高质量）"""
        import camelot

        # 确定页码范围
        if pages:
            pages_str = ','.join(str(p) for p in pages)
        else:
            pages_str = 'all'

        # 提取表格
        tables = camelot.read_pdf(pdf_path, pages=pages_str, flavor='lattice')

        extracted_tables = []

        for i, table in enumerate(tables):
            # 获取表格数据
            df = table.df

            # 提取表头（第一行）
            headers = df.iloc[0].tolist()

            # 提取数据行
            rows = df.iloc[1:].values.tolist()

            # 生成文本表示
            text_rep = self._table_to_text(headers, rows)

            # 创建ExtractedTable
            extracted_table = ExtractedTable(
                table_id=f"table_{table.page}_{i}",
                page_number=table.page,
                caption=f"Table on page {table.page}",
                headers=headers,
                rows=rows,
                text_representation=text_rep,
                metadata={
                    "accuracy": table.accuracy,
                    "shape": table.shape,
                }
            )

            extracted_tables.append(extracted_table)
            self._stats["tables_extracted"] += 1
            self._stats["rows_extracted"] += len(rows)

        logger.info(f"Extracted {len(extracted_tables)} tables with Camelot")

        return extracted_tables

    async def _extract_with_pdfplumber(
        self,
        pdf_path: str,
        pages: Optional[List[int]],
    ) -> List[ExtractedTable]:
        """使用pdfplumber提取表格（备用方案）"""
        try:
            import pdfplumber

            extracted_tables = []

            with pdfplumber.open(pdf_path) as pdf:
                pages_to_process = pages if pages else range(len(pdf.pages))

                for page_num in pages_to_process:
                    page = pdf.pages[page_num]
                    tables = page.extract_tables()

                    for i, table in enumerate(tables):
                        if not table or len(table) < 2:
                            continue

                        # 第一行作为表头
                        headers = table[0]
                        rows = table[1:]

                        # 生成文本
                        text_rep = self._table_to_text(headers, rows)

                        extracted_table = ExtractedTable(
                            table_id=f"table_{page_num}_{i}",
                            page_number=page_num + 1,
                            caption=f"Table on page {page_num + 1}",
                            headers=headers,
                            rows=rows,
                            text_representation=text_rep,
                            metadata={}
                        )

                        extracted_tables.append(extracted_table)
                        self._stats["tables_extracted"] += 1
                        self._stats["rows_extracted"] += len(rows)

            logger.info(f"Extracted {len(extracted_tables)} tables with pdfplumber")

            return extracted_tables

        except ImportError:
            logger.error("pdfplumber not installed. Install with: pip install pdfplumber")
            return []

    def _table_to_text(
        self,
        headers: List[str],
        rows: List[List[str]],
    ) -> str:
        """
        将表格转换为文本表示

        格式化为自然语言，便于检索和理解
        """
        lines = []

        # 添加表头
        lines.append("Table with columns: " + ", ".join(headers))
        lines.append("")

        # 添加数据行
        for i, row in enumerate(rows[:10], 1):  # 限制为前10行
            row_text = f"Row {i}: "
            row_items = []

            for header, value in zip(headers, row):
                if value and str(value).strip():
                    row_items.append(f"{header}: {value}")

            row_text += ", ".join(row_items)
            lines.append(row_text)

        if len(rows) > 10:
            lines.append(f"... and {len(rows) - 10} more rows")

        return "\n".join(lines)

    def extract_caption(
        self,
        text_near_table: str,
    ) -> str:
        """
        提取表格标题

        Args:
            text_near_table: 表格附近的文本

        Returns:
            表格标题
        """
        import re

        # 查找表格标题模式
        patterns = [
            r'Table\s+\d+[:.]\s*(.+?)(?:\n|$)',
            r'Tab\.\s*\d+[:.]\s*(.+?)(?:\n|$)',
        ]

        for pattern in patterns:
            match = re.search(pattern, text_near_table, re.IGNORECASE)
            if match:
                return match.group(1).strip()

        return ""

    async def query_table(
        self,
        table: ExtractedTable,
        query: str,
        llm_adapter=None,
    ) -> str:
        """
        对表格进行查询

        Args:
            table: 提取的表格
            query: 查询问题
            llm_adapter: LLM适配器

        Returns:
            查询结果
        """
        if not llm_adapter:
            return "LLM adapter required for table querying"

        # 构建提示
        system_prompt = """You are a table analysis expert.
Answer questions about the table based on the data provided.
Be precise and cite specific values when possible."""

        table_text = table.text_representation

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Table:\n{table_text}\n\nQuestion: {query}\n\nAnswer:"
            }
        ]

        response = await llm_adapter.complete(messages)

        return response.content

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return self._stats
