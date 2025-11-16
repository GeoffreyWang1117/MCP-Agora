"""
Code Generator Agent
代码生成智能体 - 基于论文分析生成现代化代码
"""

from typing import Any, Dict, List
import logging

from .base_agent import BaseResearchAgent, AgentRole
from shared_infrastructure.memory.shared_memory import MemoryType

logger = logging.getLogger(__name__)


class CodeGeneratorAgent(BaseResearchAgent):
    """
    代码生成智能体

    职责：
    - 基于论文分析生成代码实现
    - 现代化技术栈转换
    - 生成配套测试代码
    - 添加文档和注释
    """

    async def _execute_task_impl(
        self,
        task_description: str,
        context: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """执行代码生成任务"""

        # 从共享内存获取论文分析结果
        paper_analysis = await self.memory.read("paper_analysis")

        if not paper_analysis:
            raise ValueError("Paper analysis not found in shared memory")

        target_framework = kwargs.get("target_framework", "pytorch")
        include_tests = kwargs.get("include_tests", True)
        modernize = kwargs.get("modernize", True)

        # 构建代码生成提示词
        system_prompt = self._build_system_prompt(target_framework)
        user_prompt = self._build_generation_prompt(
            paper_analysis,
            target_framework,
            include_tests,
            modernize,
            context.get("best_practices", [])
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # 调用LLM生成代码
        generated_code = await self._call_llm(
            messages,
            max_tokens=self.config.llm_config.max_tokens * 2  # 代码需要更多token
        )

        # 结构化代码结果
        code_result = self._parse_code_output(generated_code)

        # 保存到共享内存
        await self.memory.write(
            key="generated_code",
            value=code_result,
            memory_type=MemoryType.WORKING,
            agent_id=self.config.agent_id,
            ttl=7200,
        )

        logger.info(
            f"[{self.config.agent_id}] Code generation completed: "
            f"framework={target_framework}, "
            f"files={len(code_result.get('files', {}))}"
        )

        return code_result

    def _build_system_prompt(self, framework: str) -> str:
        """构建系统提示词"""
        return f"""You are an expert software engineer specializing in implementing academic research papers in production-quality code.

Target Framework: {framework}
Programming Paradigm: Modern, maintainable, well-documented code

Your responsibilities:
1. Generate clean, production-ready code based on paper analysis
2. Use modern best practices and design patterns
3. Include comprehensive documentation and type hints
4. Generate unit tests for critical components
5. Provide deployment configurations when relevant

Code Quality Standards:
- Follow PEP 8 (Python) or language-specific style guides
- Use type annotations
- Include docstrings for all public functions/classes
- Modular and reusable design
- Error handling and logging
- Performance optimization where applicable

Output Format:
Provide code in a structured format with:
- main_implementation: Core algorithm/model implementation
- utilities: Helper functions and utilities
- tests: Unit tests (if requested)
- config: Configuration files
- deployment: Docker/requirements files
- documentation: README and usage examples
"""

    def _build_generation_prompt(
        self,
        paper_analysis: Dict[str, Any],
        target_framework: str,
        include_tests: bool,
        modernize: bool,
        best_practices: list
    ) -> str:
        """构建代码生成提示词"""
        prompt = f"""Generate production-quality code implementation based on the following paper analysis:

PAPER SUMMARY:
{paper_analysis.get('summary', '')}

CORE METHOD:
{paper_analysis.get('core_method', '')}

ARCHITECTURE:
{paper_analysis.get('architecture', '')}

ALGORITHMS:
{paper_analysis.get('algorithms', '')}

TARGET FRAMEWORK: {target_framework}
INCLUDE TESTS: {include_tests}
MODERNIZE: {modernize}

"""

        if modernize:
            prompt += f"""
MODERNIZATION SUGGESTIONS:
{paper_analysis.get('modernization_suggestions', '')}

Please apply these modernization suggestions to update outdated technologies.
"""

        if paper_analysis.get('implementation_hints'):
            prompt += f"""
IMPLEMENTATION HINTS:
{paper_analysis.get('implementation_hints', '')}
"""

        if best_practices:
            prompt += "\nBEST PRACTICES FROM PREVIOUS CODE GENERATIONS:\n"
            for i, practice in enumerate(best_practices[:3], 1):
                prompt += f"{i}. {practice.get('action', '')[:200]}\n"

        prompt += """
Please generate:
1. main_implementation: Complete implementation of the core algorithm
2. utilities: Supporting utilities and helper functions
"""

        if include_tests:
            prompt += "3. tests: Comprehensive unit tests\n"

        prompt += """4. requirements: Dependencies and requirements.txt
5. readme: Usage documentation and examples
6. config: Configuration files (if needed)

Format each section clearly with markdown code blocks and file names.
"""

        return prompt

    def _parse_code_output(self, code_text: str) -> Dict[str, Any]:
        """解析代码输出"""
        import re

        # 提取代码块
        code_blocks = re.findall(
            r'```(\w+)?\n# ?(?:File|file|FILE): ?(.+?)\n(.*?)```',
            code_text,
            re.DOTALL
        )

        files = {}
        for lang, filename, code in code_blocks:
            filename = filename.strip()
            files[filename] = {
                "language": lang or "python",
                "content": code.strip(),
            }

        # 如果没有找到带文件名的代码块，尝试其他格式
        if not files:
            general_blocks = re.findall(
                r'```(\w+)?\n(.*?)```',
                code_text,
                re.DOTALL
            )

            for i, (lang, code) in enumerate(general_blocks):
                files[f"generated_code_{i}.py"] = {
                    "language": lang or "python",
                    "content": code.strip(),
                }

        # 提取其他元数据
        result = {
            "files": files,
            "framework": self._extract_framework(code_text),
            "dependencies": self._extract_dependencies(code_text),
            "raw_output": code_text,
        }

        return result

    def _extract_framework(self, text: str) -> str:
        """提取使用的框架"""
        frameworks = ["pytorch", "tensorflow", "jax", "scikit-learn", "numpy"]

        text_lower = text.lower()
        for fw in frameworks:
            if fw in text_lower:
                return fw

        return "unknown"

    def _extract_dependencies(self, text: str) -> List[str]:
        """提取依赖"""
        import re

        # 查找requirements.txt部分
        req_match = re.search(
            r'```(?:txt|text)?\n# ?(?:File|file): ?requirements\.txt\n(.*?)```',
            text,
            re.DOTALL | re.IGNORECASE
        )

        if req_match:
            deps_text = req_match.group(1)
            deps = [
                line.strip() for line in deps_text.split('\n')
                if line.strip() and not line.strip().startswith('#')
            ]
            return deps

        # 查找import语句
        imports = re.findall(r'import (\w+)', text)
        imports += re.findall(r'from (\w+)', text)

        return list(set(imports))

    def _get_task_type(self) -> str:
        """获取任务类型"""
        return "code_generation"

    async def generate_implementation(
        self,
        target_framework: str = "pytorch",
        include_tests: bool = True,
    ) -> Dict[str, Any]:
        """生成实现代码"""
        result = await self.execute_task(
            task_description="Generate code implementation",
            context={},
            target_framework=target_framework,
            include_tests=include_tests,
            modernize=True,
        )

        return result.output if result.success else {}

    async def modernize_code(
        self,
        legacy_code: str,
        target_framework: str
    ) -> str:
        """现代化旧代码"""
        system_prompt = f"""You are a code modernization expert.
Convert legacy code to modern {target_framework} with best practices."""

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Modernize this code to {target_framework}:\n\n{legacy_code}"
            },
        ]

        modernized = await self._call_llm(messages)
        return modernized

    async def generate_tests(self, implementation_code: str) -> str:
        """生成测试代码"""
        system_prompt = """You are a testing expert.
Generate comprehensive unit tests with pytest."""

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Generate unit tests for:\n\n{implementation_code}"
            },
        ]

        tests = await self._call_llm(messages)
        return tests
