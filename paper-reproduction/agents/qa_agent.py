"""
Quality Assurance Agent
质量保证智能体 - 代码审查和测试验证
"""

from typing import Any, Dict, List
import logging

from .base_agent import BaseResearchAgent, AgentRole
from shared_infrastructure.memory.shared_memory import MemoryType

logger = logging.getLogger(__name__)


class QualityAssuranceAgent(BaseResearchAgent):
    """
    质量保证智能体

    职责：
    - 代码审查和质量检查
    - 测试覆盖率分析
    - 性能评估
    - 安全性检查
    - 提供改进建议
    """

    async def _execute_task_impl(
        self,
        task_description: str,
        context: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """执行QA任务"""

        # 从共享内存获取生成的代码
        generated_code = await self.memory.read("generated_code")

        if not generated_code:
            raise ValueError("Generated code not found in shared memory")

        # 执行多维度质量检查
        qa_results = {
            "code_quality": await self._check_code_quality(generated_code),
            "test_coverage": await self._analyze_test_coverage(generated_code),
            "performance": await self._evaluate_performance(generated_code),
            "security": await self._check_security(generated_code),
            "documentation": await self._check_documentation(generated_code),
        }

        # 生成综合报告
        report = await self._generate_qa_report(qa_results)

        # 保存到共享内存
        await self.memory.write(
            key="qa_report",
            value=report,
            memory_type=MemoryType.WORKING,
            agent_id=self.config.agent_id,
            ttl=7200,
        )

        logger.info(
            f"[{self.config.agent_id}] QA completed: "
            f"overall_score={report.get('overall_score', 0):.2f}/10"
        )

        return report

    async def _check_code_quality(self, code_data: Dict[str, Any]) -> Dict[str, Any]:
        """检查代码质量"""
        files = code_data.get("files", {})

        system_prompt = """You are a code quality expert.
Analyze code for:
- Code style and conventions
- Design patterns
- Modularity and reusability
- Error handling
- Code complexity

Provide a score (0-10) and specific improvement suggestions."""

        # 收集所有代码
        all_code = "\n\n".join([
            f"# File: {filename}\n{file_data.get('content', '')}"
            for filename, file_data in files.items()
        ])

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze this code:\n\n{all_code[:4000]}"},
        ]

        analysis = await self._call_llm(messages)

        # 解析分数
        score = self._extract_score(analysis)

        return {
            "score": score,
            "analysis": analysis,
            "issues": self._extract_issues(analysis),
        }

    async def _analyze_test_coverage(self, code_data: Dict[str, Any]) -> Dict[str, Any]:
        """分析测试覆盖率"""
        files = code_data.get("files", {})

        # 查找测试文件
        test_files = {
            name: data for name, data in files.items()
            if "test" in name.lower()
        }

        impl_files = {
            name: data for name, data in files.items()
            if "test" not in name.lower() and name.endswith(".py")
        }

        if not test_files:
            return {
                "score": 0,
                "coverage": "0%",
                "analysis": "No test files found",
                "suggestions": ["Add unit tests for all main components"],
            }

        system_prompt = """You are a testing expert.
Analyze test coverage and quality:
- Are critical functions tested?
- Test case diversity
- Edge case coverage
- Test quality and assertions

Provide coverage estimate and score (0-10)."""

        test_content = "\n\n".join([
            f"# {name}\n{data.get('content', '')}"
            for name, data in test_files.items()
        ])

        impl_content = "\n\n".join([
            f"# {name}\n{data.get('content', '')[:500]}"
            for name, data in list(impl_files.items())[:3]
        ])

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Implementation:\n{impl_content}\n\nTests:\n{test_content}"
            },
        ]

        analysis = await self._call_llm(messages)
        score = self._extract_score(analysis)

        return {
            "score": score,
            "analysis": analysis,
            "test_files_count": len(test_files),
            "impl_files_count": len(impl_files),
        }

    async def _evaluate_performance(self, code_data: Dict[str, Any]) -> Dict[str, Any]:
        """评估性能"""
        files = code_data.get("files", {})

        system_prompt = """You are a performance optimization expert.
Analyze code for:
- Time complexity
- Space complexity
- Potential bottlenecks
- Optimization opportunities
- Scalability concerns

Provide performance score (0-10) and suggestions."""

        # 获取主实现文件
        main_files = [
            data.get('content', '') for name, data in files.items()
            if 'main' in name.lower() or 'model' in name.lower()
        ]

        if not main_files:
            main_files = [list(files.values())[0].get('content', '')]

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze performance:\n\n{main_files[0][:4000]}"},
        ]

        analysis = await self._call_llm(messages)
        score = self._extract_score(analysis)

        return {
            "score": score,
            "analysis": analysis,
            "bottlenecks": self._extract_issues(analysis),
        }

    async def _check_security(self, code_data: Dict[str, Any]) -> Dict[str, Any]:
        """安全性检查"""
        files = code_data.get("files", {})

        # 简单的安全检查
        security_issues = []

        for filename, file_data in files.items():
            content = file_data.get('content', '')

            # 检查常见安全问题
            if 'eval(' in content:
                security_issues.append(f"{filename}: Use of eval() is dangerous")
            if 'exec(' in content:
                security_issues.append(f"{filename}: Use of exec() is dangerous")
            if 'pickle.loads' in content and 'untrusted' in content.lower():
                security_issues.append(f"{filename}: Unsafe pickle deserialization")

        score = 10 - min(len(security_issues) * 2, 10)

        return {
            "score": score,
            "issues": security_issues,
            "analysis": f"Found {len(security_issues)} security issues",
        }

    async def _check_documentation(self, code_data: Dict[str, Any]) -> Dict[str, Any]:
        """检查文档质量"""
        files = code_data.get("files", {})

        # 检查README
        has_readme = any("readme" in name.lower() for name in files.keys())

        # 检查docstrings
        docstring_count = 0
        total_functions = 0

        for file_data in files.values():
            content = file_data.get('content', '')
            total_functions += content.count('def ')
            docstring_count += content.count('"""')

        doc_coverage = (docstring_count / max(total_functions, 1)) * 100

        score = min(10, (doc_coverage / 10) + (5 if has_readme else 0))

        return {
            "score": score,
            "has_readme": has_readme,
            "docstring_coverage": f"{doc_coverage:.1f}%",
            "analysis": f"Documentation coverage: {doc_coverage:.1f}%",
        }

    async def _generate_qa_report(self, qa_results: Dict[str, Any]) -> Dict[str, Any]:
        """生成QA报告"""
        # 计算总体分数
        scores = [
            qa_results["code_quality"].get("score", 0),
            qa_results["test_coverage"].get("score", 0),
            qa_results["performance"].get("score", 0),
            qa_results["security"].get("score", 0),
            qa_results["documentation"].get("score", 0),
        ]

        overall_score = sum(scores) / len(scores)

        # 收集所有问题
        all_issues = []
        all_issues.extend(qa_results["code_quality"].get("issues", []))
        all_issues.extend(qa_results["security"].get("issues", []))
        all_issues.extend(qa_results["performance"].get("bottlenecks", []))

        # 生成建议
        recommendations = self._generate_recommendations(qa_results)

        return {
            "overall_score": overall_score,
            "scores_breakdown": {
                "code_quality": qa_results["code_quality"].get("score", 0),
                "test_coverage": qa_results["test_coverage"].get("score", 0),
                "performance": qa_results["performance"].get("score", 0),
                "security": qa_results["security"].get("score", 0),
                "documentation": qa_results["documentation"].get("score", 0),
            },
            "issues": all_issues[:10],  # Top 10 issues
            "recommendations": recommendations,
            "details": qa_results,
            "passed": overall_score >= 7.0,
        }

    def _generate_recommendations(self, qa_results: Dict[str, Any]) -> List[str]:
        """生成改进建议"""
        recommendations = []

        if qa_results["code_quality"].get("score", 0) < 7:
            recommendations.append("Improve code quality by refactoring complex functions")

        if qa_results["test_coverage"].get("score", 0) < 7:
            recommendations.append("Increase test coverage for critical components")

        if qa_results["performance"].get("score", 0) < 7:
            recommendations.append("Optimize performance bottlenecks")

        if qa_results["security"].get("score", 0) < 9:
            recommendations.append("Address security vulnerabilities")

        if qa_results["documentation"].get("score", 0) < 7:
            recommendations.append("Add comprehensive documentation and examples")

        return recommendations

    def _extract_score(self, text: str) -> float:
        """从文本中提取分数"""
        import re

        # 查找 "score: X/10" 或 "X/10" 格式
        patterns = [
            r'score[:\s]+(\d+(?:\.\d+)?)/10',
            r'(\d+(?:\.\d+)?)/10',
            r'score[:\s]+(\d+(?:\.\d+)?)',
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return float(match.group(1))

        # 默认中等分数
        return 5.0

    def _extract_issues(self, text: str) -> List[str]:
        """从文本中提取问题列表"""
        import re

        # 查找列表项
        issues = re.findall(r'[-*•]\s*(.+)', text)

        # 过滤和清理
        cleaned_issues = []
        for issue in issues[:10]:  # 最多10个
            issue = issue.strip()
            if len(issue) > 20:  # 过滤太短的
                cleaned_issues.append(issue)

        return cleaned_issues

    def _get_task_type(self) -> str:
        """获取任务类型"""
        return "quality_assurance"

    async def review_code(self) -> Dict[str, Any]:
        """执行完整代码审查"""
        result = await self.execute_task(
            task_description="Complete code review",
            context={},
        )

        return result.output if result.success else {}
