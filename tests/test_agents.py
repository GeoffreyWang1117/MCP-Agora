"""
Unit Tests for Multi-Agent System
多智能体系统单元测试
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch

from shared_infrastructure.llm_adapters.base_llm import LLMConfig, LLMResponse
from shared_infrastructure.memory.shared_memory import SharedMemory, MemoryType
from shared_infrastructure.memory.experience_store import ExperienceStore, Experience, ExperienceType

from paper_reproduction.agents.base_agent import AgentConfig, AgentRole, BaseResearchAgent


class MockLLMAdapter:
    """Mock LLM适配器用于测试"""

    def __init__(self, config):
        self.config = config

    async def complete(self, messages, **kwargs):
        return LLMResponse(
            content="Mock LLM response",
            model="mock-model",
            usage={"total_tokens": 100},
            cached=False,
        )

    def get_stats(self):
        return {"total_calls": 0, "cache_hits": 0}


class TestAgent(BaseResearchAgent):
    """测试用智能体"""

    async def _execute_task_impl(self, task_description, context, **kwargs):
        return {"result": "success", "task": task_description}

    def _get_task_type(self):
        return "test_task"


@pytest.fixture
def shared_memory():
    """共享内存fixture"""
    return SharedMemory(max_size=100)


@pytest.fixture
def experience_store():
    """经验存储fixture"""
    return ExperienceStore(max_experiences=50)


@pytest.fixture
def agent_config():
    """智能体配置fixture"""
    return AgentConfig(
        agent_id="test_agent",
        role=AgentRole.COORDINATOR,
        llm_config=LLMConfig(
            model_name="test-model",
            temperature=0.7,
        ),
    )


@pytest.fixture
def test_agent(agent_config, shared_memory, experience_store):
    """测试智能体fixture"""
    llm = MockLLMAdapter(agent_config.llm_config)
    return TestAgent(
        config=agent_config,
        llm_adapter=llm,
        shared_memory=shared_memory,
        experience_store=experience_store,
    )


class TestSharedMemory:
    """共享内存测试"""

    @pytest.mark.asyncio
    async def test_write_and_read(self, shared_memory):
        """测试写入和读取"""
        # 写入
        success = await shared_memory.write(
            key="test_key",
            value={"data": "test"},
            memory_type=MemoryType.WORKING,
            agent_id="test_agent",
        )

        assert success is True

        # 读取
        value = await shared_memory.read("test_key")
        assert value == {"data": "test"}

    @pytest.mark.asyncio
    async def test_ttl_expiration(self, shared_memory):
        """测试TTL过期"""
        # 写入带TTL的数据
        await shared_memory.write(
            key="temp_key",
            value="temp_value",
            memory_type=MemoryType.SHORT_TERM,
            agent_id="test_agent",
            ttl=0,  # 立即过期
        )

        # 等待过期
        await asyncio.sleep(0.1)

        # 读取应该返回None
        value = await shared_memory.read("temp_key")
        assert value is None

    @pytest.mark.asyncio
    async def test_read_by_type(self, shared_memory):
        """测试按类型读取"""
        # 写入不同类型的数据
        await shared_memory.write(
            "work1", "data1", MemoryType.WORKING, "agent1"
        )
        await shared_memory.write(
            "work2", "data2", MemoryType.WORKING, "agent2"
        )
        await shared_memory.write(
            "long1", "data3", MemoryType.LONG_TERM, "agent1"
        )

        # 读取WORKING类型
        working_entries = await shared_memory.read_by_type(MemoryType.WORKING)
        assert len(working_entries) == 2


class TestExperienceStore:
    """经验存储测试"""

    def test_add_experience(self, experience_store):
        """测试添加经验"""
        exp = Experience(
            task_type="test_task",
            context={"key": "value"},
            action="test_action",
            result="success",
            experience_type=ExperienceType.SUCCESS,
            agent_id="test_agent",
            feedback_score=0.9,
        )

        experience_store.add_experience(exp)

        stats = experience_store.get_stats()
        assert stats["total_experiences"] == 1

    def test_get_similar_experiences(self, experience_store):
        """测试获取相似经验"""
        # 添加成功经验
        for i in range(3):
            exp = Experience(
                task_type="test_task",
                context={},
                action=f"action_{i}",
                result="success",
                experience_type=ExperienceType.SUCCESS,
                agent_id="test_agent",
                feedback_score=0.8 + i * 0.05,
            )
            experience_store.add_experience(exp)

        # 获取相似经验
        similar = experience_store.get_similar_experiences(
            task_type="test_task",
            experience_type=ExperienceType.SUCCESS,
            limit=2,
        )

        assert len(similar) == 2
        # 应该按分数降序
        assert similar[0].feedback_score >= similar[1].feedback_score

    def test_success_rate(self, experience_store):
        """测试成功率计算"""
        # 添加2个成功，1个失败
        for i in range(2):
            exp = Experience(
                task_type="test_task",
                context={},
                action="success",
                result="ok",
                experience_type=ExperienceType.SUCCESS,
                agent_id="test",
            )
            experience_store.add_experience(exp)

        exp_fail = Experience(
            task_type="test_task",
            context={},
            action="fail",
            result="error",
            experience_type=ExperienceType.FAILURE,
            agent_id="test",
        )
        experience_store.add_experience(exp_fail)

        success_rate = experience_store.get_success_rate(task_type="test_task")
        assert abs(success_rate - 0.666) < 0.01  # 2/3


class TestBaseAgent:
    """基础智能体测试"""

    @pytest.mark.asyncio
    async def test_execute_task(self, test_agent):
        """测试任务执行"""
        result = await test_agent.execute_task(
            task_description="Test task",
            context={"test": "context"},
        )

        assert result.success is True
        assert result.output["result"] == "success"
        assert result.agent_id == "test_agent"

    @pytest.mark.asyncio
    async def test_shared_memory_integration(self, test_agent, shared_memory):
        """测试共享内存集成"""
        # 执行任务
        result = await test_agent.execute_task(
            task_description="Memory test",
            context={},
        )

        # 检查结果是否保存到共享内存
        saved = await shared_memory.read("test_agent:last_result")
        assert saved is not None
        assert "result" in saved

    @pytest.mark.asyncio
    async def test_experience_recording(self, test_agent, experience_store):
        """测试经验记录"""
        initial_count = experience_store.get_stats()["total_experiences"]

        # 执行任务
        await test_agent.execute_task(
            task_description="Experience test",
            context={},
        )

        # 检查经验是否记录
        final_count = experience_store.get_stats()["total_experiences"]
        assert final_count == initial_count + 1

    def test_agent_stats(self, test_agent):
        """测试智能体统计"""
        stats = test_agent.get_stats()

        assert "tasks_completed" in stats
        assert "tasks_failed" in stats
        assert "agent_id" in stats
        assert stats["agent_id"] == "test_agent"


class TestWorkflowIntegration:
    """工作流集成测试"""

    @pytest.mark.asyncio
    async def test_workflow_state_management(self):
        """测试工作流状态管理"""
        # 这里可以添加LangGraph工作流的集成测试
        pass


# 运行测试
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
