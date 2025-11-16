"""
Paper Analyzer Agent
论文分析智能体 - 负责深度分析学术论文
"""

from typing import Any, Dict
import logging

from .base_agent import BaseResearchAgent, AgentRole

logger = logging.getLogger(__name__)


class PaperAnalyzerAgent(BaseResearchAgent):
    """
    论文分析智能体

    职责：
    - 提取论文核心方法和架构
    - 识别技术依赖和要求
    - 分析实验设置和数据集
    - 提供现代化建议
    """

    async def _execute_task_impl(
        self,
        task_description: str,
        context: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """执行论文分析任务"""

        paper_content = context.get("paper_content", "")
        analysis_depth = kwargs.get("analysis_depth", "comprehensive")

        # 构建分析提示词
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_analysis_prompt(
            paper_content,
            analysis_depth,
            context.get("best_practices", [])
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # 调用LLM进行分析
        analysis_text = await self._call_llm(messages)

        # 结构化分析结果
        analysis_result = self._parse_analysis(analysis_text)

        # 保存到共享内存供其他智能体使用
        await self.memory.write(
            key="paper_analysis",
            value=analysis_result,
            memory_type="WORKING",
            agent_id=self.config.agent_id,
            ttl=7200,  # 2小时
        )

        logger.info(
            f"[{self.config.agent_id}] Paper analysis completed: "
            f"methods={len(analysis_result.get('methods', []))}, "
            f"dependencies={len(analysis_result.get('dependencies', []))}"
        )

        return analysis_result

    def _build_system_prompt(self) -> str:
        """构建系统提示词"""
        return """You are an expert academic paper analyzer specializing in computer science and AI research.

Your responsibilities:
1. Extract core methodologies and algorithms from academic papers
2. Identify technical dependencies and requirements
3. Analyze experimental setups and datasets
4. Provide modernization suggestions for outdated technologies
5. Structure information for downstream code generation

Output Format:
Provide a structured JSON analysis with the following sections:
- summary: Brief overview of the paper
- core_method: Detailed description of the main approach
- architecture: Technical architecture and components
- algorithms: Key algorithms and their pseudocode
- dependencies: Required libraries and frameworks
- datasets: Datasets used in experiments
- evaluation: Evaluation metrics and results
- modernization_suggestions: How to adapt to modern tech stacks
- implementation_hints: Practical advice for implementation

Be precise, technical, and actionable."""

    def _build_analysis_prompt(
        self,
        paper_content: str,
        analysis_depth: str,
        best_practices: list
    ) -> str:
        """构建分析提示词"""
        prompt = f"""Analyze the following academic paper with {analysis_depth} depth:

PAPER CONTENT:
{paper_content[:8000]}  # Limit to avoid token overflow

"""

        if best_practices:
            prompt += "\nBEST PRACTICES FROM PREVIOUS ANALYSES:\n"
            for i, practice in enumerate(best_practices, 1):
                prompt += f"{i}. {practice.get('action', '')[:200]}\n"

        prompt += """
Please provide a comprehensive analysis following the specified JSON format.
Focus on extracting actionable information that can be used for code reproduction.
"""

        return prompt

    def _parse_analysis(self, analysis_text: str) -> Dict[str, Any]:
        """解析分析结果"""
        import json
        import re

        # 尝试提取JSON
        try:
            # 查找JSON代码块
            json_match = re.search(r'```json\n(.*?)\n```', analysis_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(1))

            # 尝试直接解析
            return json.loads(analysis_text)

        except json.JSONDecodeError:
            # 如果解析失败，返回文本格式
            logger.warning("Failed to parse JSON, returning text analysis")
            return {
                "summary": self._extract_section(analysis_text, "summary"),
                "core_method": self._extract_section(analysis_text, "core_method"),
                "architecture": self._extract_section(analysis_text, "architecture"),
                "algorithms": self._extract_section(analysis_text, "algorithms"),
                "dependencies": self._extract_section(analysis_text, "dependencies"),
                "datasets": self._extract_section(analysis_text, "datasets"),
                "evaluation": self._extract_section(analysis_text, "evaluation"),
                "modernization_suggestions": self._extract_section(
                    analysis_text, "modernization"
                ),
                "implementation_hints": self._extract_section(
                    analysis_text, "implementation"
                ),
                "raw_text": analysis_text,
            }

    def _extract_section(self, text: str, section_name: str) -> str:
        """从文本中提取特定部分"""
        patterns = [
            rf'{section_name}[:\s]+(.*?)(?=\n\n|\n[A-Z]|$)',
            rf'## {section_name}\n(.*?)(?=\n##|\n\n##|$)',
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                return match.group(1).strip()

        return ""

    def _get_task_type(self) -> str:
        """获取任务类型"""
        return "paper_analysis"

    async def analyze_methodology(self, paper_content: str) -> Dict[str, Any]:
        """专门分析论文方法论"""
        return await self.execute_task(
            task_description="Analyze paper methodology",
            context={"paper_content": paper_content},
            analysis_depth="deep"
        )

    async def extract_architecture(self, paper_content: str) -> Dict[str, Any]:
        """提取技术架构"""
        return await self.execute_task(
            task_description="Extract technical architecture",
            context={"paper_content": paper_content},
            analysis_depth="architecture_focused"
        )

    async def identify_dependencies(self, paper_content: str) -> list:
        """识别技术依赖"""
        result = await self.execute_task(
            task_description="Identify technical dependencies",
            context={"paper_content": paper_content},
            analysis_depth="dependencies_focused"
        )

        if result.success:
            return result.output.get("dependencies", [])
        return []
