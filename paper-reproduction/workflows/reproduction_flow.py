"""
Paper Reproduction Workflow using LangGraph
基于LangGraph的论文复现工作流
"""

from typing import Any, Dict, List, TypedDict, Annotated, Sequence
import operator
from langgraph.graph import Graph, StateGraph, END
from dataclasses import dataclass, field
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class WorkflowState(TypedDict):
    """工作流状态"""
    # 输入
    paper_content: str
    target_framework: str
    requirements: Dict[str, Any]

    # 中间结果
    paper_analysis: Dict[str, Any]
    generated_code: Dict[str, Any]
    qa_report: Dict[str, Any]

    # 元数据
    current_phase: str
    messages: Annotated[Sequence[str], operator.add]
    errors: Annotated[Sequence[str], operator.add]
    metadata: Dict[str, Any]

    # 最终结果
    final_result: Dict[str, Any]
    workflow_success: bool


class ReproductionWorkflow:
    """
    论文复现工作流

    使用LangGraph实现的状态机工作流，包含：
    - 条件分支
    - 错误处理
    - 状态持久化
    - 进度追踪
    """

    def __init__(
        self,
        paper_analyzer,
        code_generator,
        qa_agent,
        coordinator=None,
    ):
        self.paper_analyzer = paper_analyzer
        self.code_generator = code_generator
        self.qa_agent = qa_agent
        self.coordinator = coordinator

        # 构建工作流图
        self.workflow = self._build_workflow()

        logger.info("ReproductionWorkflow initialized with LangGraph")

    def _build_workflow(self) -> StateGraph:
        """构建LangGraph工作流"""

        # 创建状态图
        workflow = StateGraph(WorkflowState)

        # 添加节点
        workflow.add_node("analyze_paper", self._analyze_paper_node)
        workflow.add_node("generate_code", self._generate_code_node)
        workflow.add_node("qa_review", self._qa_review_node)
        workflow.add_node("finalize", self._finalize_node)

        # 设置入口点
        workflow.set_entry_point("analyze_paper")

        # 添加边 (analyze -> generate -> qa -> finalize)
        workflow.add_edge("analyze_paper", "generate_code")
        workflow.add_edge("generate_code", "qa_review")

        # 条件边：根据QA结果决定是否需要重新生成
        workflow.add_conditional_edges(
            "qa_review",
            self._should_regenerate,
            {
                "regenerate": "generate_code",  # QA不通过，重新生成
                "finalize": "finalize",         # QA通过，完成
            }
        )

        # 完成节点
        workflow.add_edge("finalize", END)

        return workflow.compile()

    async def _analyze_paper_node(self, state: WorkflowState) -> WorkflowState:
        """节点：分析论文"""
        logger.info("📄 [LangGraph] Analyzing paper...")

        try:
            result = await self.paper_analyzer.execute_task(
                task_description="Comprehensive paper analysis",
                context={"paper_content": state["paper_content"]},
            )

            if result.success:
                state["paper_analysis"] = result.output
                state["messages"] = state.get("messages", []) + [
                    "✅ Paper analysis completed successfully"
                ]
                state["current_phase"] = "analysis_completed"
            else:
                raise Exception("Paper analysis failed")

        except Exception as e:
            error_msg = f"❌ Paper analysis error: {str(e)}"
            logger.error(error_msg)
            state["errors"] = state.get("errors", []) + [error_msg]
            state["workflow_success"] = False

        return state

    async def _generate_code_node(self, state: WorkflowState) -> WorkflowState:
        """节点：生成代码"""
        logger.info("💻 [LangGraph] Generating code...")

        # 检查是否是重新生成
        regenerate_count = state.get("metadata", {}).get("regenerate_count", 0)
        if regenerate_count > 0:
            logger.info(f"🔄 Regenerating code (attempt {regenerate_count + 1})")

        try:
            result = await self.code_generator.execute_task(
                task_description="Generate implementation code",
                context={},
                target_framework=state.get("target_framework", "pytorch"),
                include_tests=True,
                modernize=True,
            )

            if result.success:
                state["generated_code"] = result.output
                state["messages"] = state.get("messages", []) + [
                    f"✅ Code generation completed ({len(result.output.get('files', {}))} files)"
                ]
                state["current_phase"] = "code_generated"

                # 更新重新生成计数
                if "metadata" not in state:
                    state["metadata"] = {}
                state["metadata"]["regenerate_count"] = regenerate_count

            else:
                raise Exception("Code generation failed")

        except Exception as e:
            error_msg = f"❌ Code generation error: {str(e)}"
            logger.error(error_msg)
            state["errors"] = state.get("errors", []) + [error_msg]
            state["workflow_success"] = False

        return state

    async def _qa_review_node(self, state: WorkflowState) -> WorkflowState:
        """节点：QA审查"""
        logger.info("✅ [LangGraph] Performing QA review...")

        try:
            result = await self.qa_agent.execute_task(
                task_description="Review and validate generated code",
                context={},
            )

            if result.success:
                state["qa_report"] = result.output
                score = result.output.get("overall_score", 0)
                passed = result.output.get("passed", False)

                state["messages"] = state.get("messages", []) + [
                    f"✅ QA review completed (score: {score:.1f}/10, "
                    f"{'PASSED' if passed else 'NEEDS IMPROVEMENT'})"
                ]
                state["current_phase"] = "qa_completed"
            else:
                raise Exception("QA review failed")

        except Exception as e:
            error_msg = f"❌ QA review error: {str(e)}"
            logger.error(error_msg)
            state["errors"] = state.get("errors", []) + [error_msg]
            state["workflow_success"] = False

        return state

    def _should_regenerate(self, state: WorkflowState) -> str:
        """条件判断：是否需要重新生成代码"""

        # 如果有错误，直接完成
        if state.get("errors"):
            return "finalize"

        # 检查QA报告
        qa_report = state.get("qa_report", {})
        passed = qa_report.get("passed", False)
        regenerate_count = state.get("metadata", {}).get("regenerate_count", 0)

        # 如果通过QA，或者已经重试过2次，则完成
        if passed or regenerate_count >= 2:
            return "finalize"

        # 否则重新生成
        logger.info("⚠️ QA not passed, regenerating code...")
        state["metadata"]["regenerate_count"] = regenerate_count + 1
        return "regenerate"

    async def _finalize_node(self, state: WorkflowState) -> WorkflowState:
        """节点：最终化结果"""
        logger.info("🎯 [LangGraph] Finalizing workflow...")

        # 检查是否成功
        has_errors = bool(state.get("errors"))
        qa_passed = state.get("qa_report", {}).get("passed", False)

        state["workflow_success"] = not has_errors and qa_passed

        # 构建最终结果
        state["final_result"] = {
            "success": state["workflow_success"],
            "paper_analysis": state.get("paper_analysis", {}),
            "generated_code": state.get("generated_code", {}),
            "qa_report": state.get("qa_report", {}),
            "messages": state.get("messages", []),
            "errors": state.get("errors", []),
            "metadata": {
                **state.get("metadata", {}),
                "total_phases": 3,
                "completed_at": datetime.now().isoformat(),
            },
        }

        state["current_phase"] = "completed"

        # 记录最终状态
        if state["workflow_success"]:
            logger.info("✨ Workflow completed successfully!")
        else:
            logger.warning("⚠️ Workflow completed with issues")

        return state

    async def run(
        self,
        paper_content: str,
        target_framework: str = "pytorch",
        requirements: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """
        运行工作流

        Args:
            paper_content: 论文内容
            target_framework: 目标框架
            requirements: 额外要求

        Returns:
            工作流结果
        """
        logger.info("🚀 Starting LangGraph workflow...")

        # 初始化状态
        initial_state: WorkflowState = {
            "paper_content": paper_content,
            "target_framework": target_framework,
            "requirements": requirements or {},
            "paper_analysis": {},
            "generated_code": {},
            "qa_report": {},
            "current_phase": "initializing",
            "messages": [],
            "errors": [],
            "metadata": {"regenerate_count": 0},
            "final_result": {},
            "workflow_success": False,
        }

        # 运行工作流
        final_state = await self.workflow.ainvoke(initial_state)

        return final_state["final_result"]

    def visualize(self, output_path: str = "workflow_graph.png"):
        """可视化工作流图"""
        try:
            from IPython.display import Image, display

            # 生成Mermaid图
            mermaid = self.workflow.get_graph().draw_mermaid()

            logger.info(f"Workflow graph:\n{mermaid}")

            # 如果在notebook环境，显示图
            try:
                display(Image(self.workflow.get_graph().draw_png()))
            except:
                logger.info("Not in notebook environment, skipping display")

            return mermaid

        except Exception as e:
            logger.warning(f"Failed to visualize workflow: {e}")
            return None

    def get_state_schema(self) -> Dict[str, Any]:
        """获取状态模式"""
        return {
            "paper_content": "str",
            "target_framework": "str",
            "requirements": "Dict[str, Any]",
            "paper_analysis": "Dict[str, Any]",
            "generated_code": "Dict[str, Any]",
            "qa_report": "Dict[str, Any]",
            "current_phase": "str",
            "messages": "List[str]",
            "errors": "List[str]",
            "metadata": "Dict[str, Any]",
            "final_result": "Dict[str, Any]",
            "workflow_success": "bool",
        }
