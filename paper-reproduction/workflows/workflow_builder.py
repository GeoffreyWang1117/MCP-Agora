"""
Workflow Builder for Easy Setup
简化工作流构建的辅助类
"""

from typing import Optional
import os
import logging

from shared_infrastructure.llm_adapters.base_llm import LLMConfig
from shared_infrastructure.llm_adapters.openai_adapter import OpenAIAdapter
from shared_infrastructure.llm_adapters.anthropic_adapter import AnthropicAdapter
from shared_infrastructure.memory.shared_memory import SharedMemory
from shared_infrastructure.memory.experience_store import ExperienceStore

from paper_reproduction.agents.base_agent import AgentConfig, AgentRole
from paper_reproduction.agents.paper_analyzer import PaperAnalyzerAgent
from paper_reproduction.agents.code_generator import CodeGeneratorAgent
from paper_reproduction.agents.qa_agent import QualityAssuranceAgent
from paper_reproduction.agents.coordinator import CoordinatorAgent

from .reproduction_flow import ReproductionWorkflow

logger = logging.getLogger(__name__)


class WorkflowBuilder:
    """
    工作流构建器

    简化多智能体系统和LangGraph工作流的设置过程
    """

    def __init__(
        self,
        llm_provider: str = "openai",
        model_name: str = "gpt-4",
        api_key: Optional[str] = None,
    ):
        """
        初始化工作流构建器

        Args:
            llm_provider: LLM提供商 ("openai" 或 "anthropic")
            model_name: 模型名称
            api_key: API密钥（可选，可从环境变量读取）
        """
        self.llm_provider = llm_provider
        self.model_name = model_name
        self.api_key = api_key

        # 初始化共享基础设施
        self.shared_memory = SharedMemory(max_size=1000)
        self.experience_store = ExperienceStore(max_experiences=500)

        logger.info(
            f"WorkflowBuilder initialized: provider={llm_provider}, "
            f"model={model_name}"
        )

    def _create_llm_adapter(self, config: LLMConfig):
        """创建LLM适配器"""
        if self.llm_provider == "openai":
            return OpenAIAdapter(config)
        elif self.llm_provider == "anthropic":
            return AnthropicAdapter(config)
        else:
            raise ValueError(f"Unknown LLM provider: {self.llm_provider}")

    def build_multi_agent_system(
        self,
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> tuple:
        """
        构建多智能体系统

        Returns:
            (paper_analyzer, code_generator, qa_agent, coordinator)
        """
        logger.info("Building multi-agent system...")

        # 创建LLM配置
        base_llm_config = LLMConfig(
            model_name=self.model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=self.api_key,
            cache_enabled=True,
        )

        # 1. Paper Analyzer Agent
        analyzer_config = AgentConfig(
            agent_id="paper_analyzer_001",
            role=AgentRole.PAPER_ANALYZER,
            llm_config=base_llm_config,
            verbose=True,
        )

        analyzer_llm = self._create_llm_adapter(base_llm_config)
        paper_analyzer = PaperAnalyzerAgent(
            config=analyzer_config,
            llm_adapter=analyzer_llm,
            shared_memory=self.shared_memory,
            experience_store=self.experience_store,
        )

        # 2. Code Generator Agent
        generator_config = AgentConfig(
            agent_id="code_generator_001",
            role=AgentRole.CODE_GENERATOR,
            llm_config=LLMConfig(
                model_name=self.model_name,
                temperature=temperature,
                max_tokens=max_tokens * 2,  # 代码生成需要更多token
                api_key=self.api_key,
                cache_enabled=True,
            ),
            verbose=True,
        )

        generator_llm = self._create_llm_adapter(generator_config.llm_config)
        code_generator = CodeGeneratorAgent(
            config=generator_config,
            llm_adapter=generator_llm,
            shared_memory=self.shared_memory,
            experience_store=self.experience_store,
        )

        # 3. QA Agent
        qa_config = AgentConfig(
            agent_id="qa_specialist_001",
            role=AgentRole.QA_SPECIALIST,
            llm_config=base_llm_config,
            verbose=True,
        )

        qa_llm = self._create_llm_adapter(base_llm_config)
        qa_agent = QualityAssuranceAgent(
            config=qa_config,
            llm_adapter=qa_llm,
            shared_memory=self.shared_memory,
            experience_store=self.experience_store,
        )

        # 4. Coordinator Agent
        coordinator_config = AgentConfig(
            agent_id="coordinator_001",
            role=AgentRole.COORDINATOR,
            llm_config=base_llm_config,
            verbose=True,
        )

        coordinator_llm = self._create_llm_adapter(base_llm_config)
        coordinator = CoordinatorAgent(
            config=coordinator_config,
            llm_adapter=coordinator_llm,
            shared_memory=self.shared_memory,
            experience_store=self.experience_store,
        )

        # 注册智能体到协调者
        coordinator.register_agent(paper_analyzer)
        coordinator.register_agent(code_generator)
        coordinator.register_agent(qa_agent)

        logger.info("✅ Multi-agent system built successfully")

        return paper_analyzer, code_generator, qa_agent, coordinator

    def build_langgraph_workflow(
        self,
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> ReproductionWorkflow:
        """
        构建LangGraph工作流

        Returns:
            ReproductionWorkflow实例
        """
        logger.info("Building LangGraph workflow...")

        # 构建智能体系统
        paper_analyzer, code_generator, qa_agent, coordinator = (
            self.build_multi_agent_system(temperature, max_tokens)
        )

        # 创建工作流
        workflow = ReproductionWorkflow(
            paper_analyzer=paper_analyzer,
            code_generator=code_generator,
            qa_agent=qa_agent,
            coordinator=coordinator,
        )

        logger.info("✅ LangGraph workflow built successfully")

        return workflow

    def get_shared_memory_stats(self):
        """获取共享内存统计"""
        return self.shared_memory.get_stats()

    def get_experience_stats(self):
        """获取经验存储统计"""
        return self.experience_store.get_stats()

    def clear_all_memory(self):
        """清空所有内存"""
        import asyncio

        asyncio.run(self.shared_memory.clear())
        logger.info("All memory cleared")


# 便捷函数
def create_default_workflow(
    llm_provider: str = "openai",
    model_name: str = "gpt-4",
    api_key: Optional[str] = None,
) -> ReproductionWorkflow:
    """
    创建默认工作流

    Args:
        llm_provider: LLM提供商
        model_name: 模型名称
        api_key: API密钥

    Returns:
        配置好的ReproductionWorkflow
    """
    builder = WorkflowBuilder(
        llm_provider=llm_provider,
        model_name=model_name,
        api_key=api_key,
    )

    return builder.build_langgraph_workflow()
