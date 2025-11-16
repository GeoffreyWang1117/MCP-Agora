"""
Base Agent for Multi-Agent System
多智能体系统的基础智能体类
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum
import logging
from datetime import datetime

from shared_infrastructure.llm_adapters.base_llm import BaseLLMAdapter, LLMConfig
from shared_infrastructure.memory.shared_memory import SharedMemory, MemoryType
from shared_infrastructure.memory.experience_store import (
    ExperienceStore, Experience, ExperienceType
)

logger = logging.getLogger(__name__)


class AgentRole(Enum):
    """智能体角色"""
    PAPER_ANALYZER = "paper_analyzer"
    CODE_GENERATOR = "code_generator"
    QA_SPECIALIST = "qa_specialist"
    COORDINATOR = "coordinator"
    RESEARCHER = "researcher"


@dataclass
class AgentConfig:
    """智能体配置"""
    agent_id: str
    role: AgentRole
    llm_config: LLMConfig
    max_iterations: int = 3
    verbose: bool = True
    allow_delegation: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskResult:
    """任务结果"""
    success: bool
    output: Any
    agent_id: str
    task_type: str
    execution_time: float
    iterations: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


class BaseResearchAgent(ABC):
    """
    研究智能体基类

    特性：
    - LLM集成
    - 共享内存访问
    - 经验学习
    - 任务执行追踪
    - 错误处理和重试
    """

    def __init__(
        self,
        config: AgentConfig,
        llm_adapter: BaseLLMAdapter,
        shared_memory: SharedMemory,
        experience_store: ExperienceStore,
    ):
        self.config = config
        self.llm = llm_adapter
        self.memory = shared_memory
        self.experience = experience_store

        self.stats = {
            "tasks_completed": 0,
            "tasks_failed": 0,
            "total_llm_calls": 0,
            "total_tokens": 0,
        }

        logger.info(
            f"Agent initialized: id={config.agent_id}, "
            f"role={config.role.value}"
        )

    async def execute_task(
        self,
        task_description: str,
        context: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> TaskResult:
        """
        执行任务 - 主要接口

        Args:
            task_description: 任务描述
            context: 上下文信息
            **kwargs: 额外参数

        Returns:
            TaskResult对象
        """
        start_time = datetime.now()
        context = context or {}

        logger.info(
            f"[{self.config.agent_id}] Starting task: {task_description[:100]}"
        )

        # 从共享内存获取相关上下文
        await self._load_context_from_memory(context)

        # 从经验库获取最佳实践
        best_practices = self.experience.get_best_practices(
            task_type=self._get_task_type(),
            top_k=3,
        )

        context["best_practices"] = best_practices

        # 执行任务
        result = None
        errors = []
        iterations = 0

        for iteration in range(self.config.max_iterations):
            iterations = iteration + 1

            try:
                if self.config.verbose:
                    logger.info(
                        f"[{self.config.agent_id}] Iteration {iterations}/"
                        f"{self.config.max_iterations}"
                    )

                result = await self._execute_task_impl(
                    task_description,
                    context,
                    **kwargs
                )

                # 任务成功
                self.stats["tasks_completed"] += 1
                break

            except Exception as e:
                error_msg = f"Iteration {iterations} failed: {str(e)}"
                errors.append(error_msg)
                logger.warning(f"[{self.config.agent_id}] {error_msg}")

                if iteration == self.config.max_iterations - 1:
                    # 最后一次尝试失败
                    self.stats["tasks_failed"] += 1
                    result = {"error": str(e), "partial_result": None}

        # 计算执行时间
        execution_time = (datetime.now() - start_time).total_seconds()

        # 保存到共享内存
        await self._save_result_to_memory(task_description, result)

        # 记录经验
        self._record_experience(
            task_description,
            context,
            result,
            success=len(errors) == 0,
        )

        # 构建任务结果
        task_result = TaskResult(
            success=len(errors) == 0,
            output=result,
            agent_id=self.config.agent_id,
            task_type=self._get_task_type(),
            execution_time=execution_time,
            iterations=iterations,
            errors=errors,
            metadata={
                "llm_stats": self.llm.get_stats(),
                "best_practices_used": len(best_practices),
            }
        )

        logger.info(
            f"[{self.config.agent_id}] Task completed: "
            f"success={task_result.success}, "
            f"time={execution_time:.2f}s, "
            f"iterations={iterations}"
        )

        return task_result

    @abstractmethod
    async def _execute_task_impl(
        self,
        task_description: str,
        context: Dict[str, Any],
        **kwargs
    ) -> Any:
        """
        实际的任务执行逻辑 - 子类必须实现

        Args:
            task_description: 任务描述
            context: 上下文（包含best_practices）
            **kwargs: 额外参数

        Returns:
            任务结果
        """
        pass

    @abstractmethod
    def _get_task_type(self) -> str:
        """获取任务类型 - 子类必须实现"""
        pass

    async def _load_context_from_memory(self, context: Dict[str, Any]):
        """从共享内存加载上下文"""
        # 加载相关的工作内存
        working_memory = await self.memory.read_by_type(
            MemoryType.WORKING,
            agent_id=None,  # 读取所有智能体的工作内存
        )

        context["shared_context"] = {
            entry.key: entry.value
            for entry in working_memory
        }

        if self.config.verbose:
            logger.debug(
                f"[{self.config.agent_id}] Loaded {len(working_memory)} "
                f"shared memory entries"
            )

    async def _save_result_to_memory(
        self,
        task_description: str,
        result: Any
    ):
        """保存结果到共享内存"""
        memory_key = f"{self.config.agent_id}:last_result"

        await self.memory.write(
            key=memory_key,
            value={
                "task": task_description[:200],
                "result": result,
                "timestamp": datetime.now().isoformat(),
            },
            memory_type=MemoryType.WORKING,
            agent_id=self.config.agent_id,
            ttl=3600,  # 1小时
        )

    def _record_experience(
        self,
        task_description: str,
        context: Dict[str, Any],
        result: Any,
        success: bool,
    ):
        """记录经验到经验库"""
        experience = Experience(
            task_type=self._get_task_type(),
            context=context,
            action=task_description[:500],
            result=result,
            experience_type=ExperienceType.SUCCESS if success else ExperienceType.FAILURE,
            agent_id=self.config.agent_id,
            feedback_score=1.0 if success else 0.0,
        )

        self.experience.add_experience(experience)

    async def _call_llm(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> str:
        """调用LLM"""
        self.stats["total_llm_calls"] += 1

        response = await self.llm.complete(messages, **kwargs)

        self.stats["total_tokens"] += response.usage.get("total_tokens", 0)

        return response.content

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        success_rate = 0.0
        total_tasks = self.stats["tasks_completed"] + self.stats["tasks_failed"]
        if total_tasks > 0:
            success_rate = self.stats["tasks_completed"] / total_tasks * 100

        return {
            **self.stats,
            "success_rate": f"{success_rate:.1f}%",
            "agent_id": self.config.agent_id,
            "role": self.config.role.value,
        }

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__} "
            f"id={self.config.agent_id} "
            f"role={self.config.role.value}>"
        )
