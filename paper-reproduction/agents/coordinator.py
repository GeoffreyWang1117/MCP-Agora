"""
Coordinator Agent
协调者智能体 - 管理多智能体协作流程
"""

from typing import Any, Dict, List, Optional
import logging
from datetime import datetime

from .base_agent import BaseResearchAgent, AgentRole

logger = logging.getLogger(__name__)


class CoordinatorAgent(BaseResearchAgent):
    """
    协调者智能体

    职责：
    - 任务分解和分配
    - 智能体协作编排
    - 进度监控
    - 结果聚合
    - 决策和冲突解决
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agents: Dict[str, BaseResearchAgent] = {}
        self.workflow_state = {
            "current_phase": "idle",
            "completed_tasks": [],
            "pending_tasks": [],
            "errors": [],
        }

    def register_agent(self, agent: BaseResearchAgent):
        """注册智能体"""
        self.agents[agent.config.agent_id] = agent
        logger.info(
            f"[{self.config.agent_id}] Registered agent: "
            f"{agent.config.agent_id} ({agent.config.role.value})"
        )

    async def _execute_task_impl(
        self,
        task_description: str,
        context: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """执行协调任务"""

        workflow_type = kwargs.get("workflow_type", "paper_reproduction")

        if workflow_type == "paper_reproduction":
            return await self._orchestrate_paper_reproduction(context, **kwargs)
        else:
            raise ValueError(f"Unknown workflow type: {workflow_type}")

    async def _orchestrate_paper_reproduction(
        self,
        context: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """编排论文复现工作流"""

        logger.info(f"[{self.config.agent_id}] Starting paper reproduction workflow")

        workflow_results = {
            "workflow_id": f"reproduction_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "phases": {},
            "overall_success": False,
            "metadata": {},
        }

        try:
            # Phase 1: Paper Analysis
            self.workflow_state["current_phase"] = "paper_analysis"
            logger.info("📄 Phase 1: Paper Analysis")

            analysis_result = await self._delegate_task(
                agent_role=AgentRole.PAPER_ANALYZER,
                task="Analyze paper comprehensively",
                context=context,
            )

            workflow_results["phases"]["analysis"] = analysis_result

            if not analysis_result.get("success", False):
                raise Exception("Paper analysis failed")

            # Phase 2: Code Generation
            self.workflow_state["current_phase"] = "code_generation"
            logger.info("💻 Phase 2: Code Generation")

            generation_result = await self._delegate_task(
                agent_role=AgentRole.CODE_GENERATOR,
                task="Generate implementation code",
                context={},
                target_framework=kwargs.get("target_framework", "pytorch"),
                include_tests=True,
            )

            workflow_results["phases"]["generation"] = generation_result

            if not generation_result.get("success", False):
                raise Exception("Code generation failed")

            # Phase 3: Quality Assurance
            self.workflow_state["current_phase"] = "quality_assurance"
            logger.info("✅ Phase 3: Quality Assurance")

            qa_result = await self._delegate_task(
                agent_role=AgentRole.QA_SPECIALIST,
                task="Review and validate code",
                context={},
            )

            workflow_results["phases"]["qa"] = qa_result

            # 检查QA是否通过
            qa_output = qa_result.get("output", {})
            qa_passed = qa_output.get("passed", False)

            if not qa_passed and kwargs.get("strict_qa", False):
                raise Exception("QA validation failed")

            # Workflow completed successfully
            workflow_results["overall_success"] = True
            self.workflow_state["current_phase"] = "completed"

            logger.info("✨ Workflow completed successfully!")

        except Exception as e:
            error_msg = f"Workflow failed at {self.workflow_state['current_phase']}: {str(e)}"
            logger.error(f"[{self.config.agent_id}] {error_msg}")

            workflow_results["overall_success"] = False
            workflow_results["error"] = error_msg
            self.workflow_state["errors"].append(error_msg)

        # 生成摘要
        workflow_results["summary"] = await self._generate_workflow_summary(
            workflow_results
        )

        # 保存到共享内存
        await self.memory.write(
            key="workflow_results",
            value=workflow_results,
            memory_type="EPISODIC",
            agent_id=self.config.agent_id,
            ttl=86400,  # 24小时
        )

        return workflow_results

    async def _delegate_task(
        self,
        agent_role: AgentRole,
        task: str,
        context: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """委派任务给特定智能体"""

        # 找到对应角色的智能体
        target_agent = None
        for agent in self.agents.values():
            if agent.config.role == agent_role:
                target_agent = agent
                break

        if not target_agent:
            logger.warning(
                f"No agent found for role: {agent_role.value}, "
                f"using fallback LLM"
            )
            return await self._fallback_execution(task, context)

        # 委派任务
        logger.info(
            f"[{self.config.agent_id}] Delegating to "
            f"{target_agent.config.agent_id}: {task}"
        )

        result = await target_agent.execute_task(
            task_description=task,
            context=context,
            **kwargs
        )

        # 记录任务完成
        self.workflow_state["completed_tasks"].append({
            "agent": target_agent.config.agent_id,
            "task": task,
            "success": result.success,
            "timestamp": datetime.now().isoformat(),
        })

        return {
            "success": result.success,
            "output": result.output,
            "agent_id": result.agent_id,
            "execution_time": result.execution_time,
            "metadata": result.metadata,
        }

    async def _fallback_execution(
        self,
        task: str,
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """降级执行（当找不到对应智能体时）"""
        logger.warning("Using fallback execution")

        messages = [
            {
                "role": "system",
                "content": "You are a research assistant. Complete the given task."
            },
            {
                "role": "user",
                "content": f"Task: {task}\n\nContext: {context}"
            },
        ]

        result = await self._call_llm(messages)

        return {
            "success": True,
            "output": {"result": result},
            "agent_id": "fallback",
            "execution_time": 0.0,
        }

    async def _generate_workflow_summary(
        self,
        workflow_results: Dict[str, Any]
    ) -> str:
        """生成工作流摘要"""

        phases = workflow_results.get("phases", {})
        success = workflow_results.get("overall_success", False)

        summary_parts = [
            f"Workflow Status: {'✅ SUCCESS' if success else '❌ FAILED'}",
            f"\nCompleted Phases: {len(phases)}/3",
        ]

        # 添加各阶段摘要
        if "analysis" in phases:
            analysis = phases["analysis"]
            summary_parts.append(
                f"\n📄 Analysis: {'✅' if analysis.get('success') else '❌'} "
                f"({analysis.get('execution_time', 0):.2f}s)"
            )

        if "generation" in phases:
            generation = phases["generation"]
            output = generation.get("output", {})
            files_count = len(output.get("files", {}))
            summary_parts.append(
                f"\n💻 Generation: {'✅' if generation.get('success') else '❌'} "
                f"({files_count} files, {generation.get('execution_time', 0):.2f}s)"
            )

        if "qa" in phases:
            qa = phases["qa"]
            output = qa.get("output", {})
            score = output.get("overall_score", 0)
            summary_parts.append(
                f"\n✅ QA: {score:.1f}/10 "
                f"({'✅ PASSED' if output.get('passed') else '⚠️ NEEDS IMPROVEMENT'})"
            )

        return "\n".join(summary_parts)

    def _get_task_type(self) -> str:
        """获取任务类型"""
        return "coordination"

    async def execute_paper_reproduction(
        self,
        paper_content: str,
        target_framework: str = "pytorch",
        strict_qa: bool = False,
    ) -> Dict[str, Any]:
        """执行完整的论文复现流程"""

        result = await self.execute_task(
            task_description="Complete paper reproduction workflow",
            context={"paper_content": paper_content},
            workflow_type="paper_reproduction",
            target_framework=target_framework,
            strict_qa=strict_qa,
        )

        return result.output if result.success else {}

    def get_workflow_state(self) -> Dict[str, Any]:
        """获取工作流状态"""
        return {
            **self.workflow_state,
            "registered_agents": [
                {
                    "id": agent.config.agent_id,
                    "role": agent.config.role.value,
                }
                for agent in self.agents.values()
            ],
        }

    def get_all_agent_stats(self) -> Dict[str, Any]:
        """获取所有智能体统计"""
        return {
            agent_id: agent.get_stats()
            for agent_id, agent in self.agents.items()
        }
