"""
Experience Store for Agent Learning
智能体经验学习存储
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class ExperienceType(Enum):
    """经验类型"""
    SUCCESS = "success"
    FAILURE = "failure"
    PARTIAL = "partial"


@dataclass
class Experience:
    """经验条目"""
    task_type: str
    context: Dict[str, Any]
    action: str
    result: Any
    experience_type: ExperienceType
    agent_id: str
    timestamp: datetime = field(default_factory=datetime.now)
    feedback_score: Optional[float] = None  # 0-1分数
    metadata: Dict[str, Any] = field(default_factory=dict)


class ExperienceStore:
    """
    智能体经验存储

    特性：
    - 存储成功/失败经验
    - 经验检索和匹配
    - 经验质量评分
    - 支持从经验中学习
    """

    def __init__(self, max_experiences: int = 1000):
        self.max_experiences = max_experiences
        self._experiences: List[Experience] = []
        self._index_by_task: Dict[str, List[int]] = {}
        self._index_by_agent: Dict[str, List[int]] = {}

    def add_experience(self, experience: Experience):
        """添加经验"""
        if len(self._experiences) >= self.max_experiences:
            # 移除最旧的低分经验
            self._evict_low_quality()

        idx = len(self._experiences)
        self._experiences.append(experience)

        # 更新索引
        if experience.task_type not in self._index_by_task:
            self._index_by_task[experience.task_type] = []
        self._index_by_task[experience.task_type].append(idx)

        if experience.agent_id not in self._index_by_agent:
            self._index_by_agent[experience.agent_id] = []
        self._index_by_agent[experience.agent_id].append(idx)

        logger.debug(
            f"Experience added: task={experience.task_type}, "
            f"type={experience.experience_type.value}, "
            f"agent={experience.agent_id}"
        )

    def get_similar_experiences(
        self,
        task_type: str,
        experience_type: Optional[ExperienceType] = None,
        min_score: Optional[float] = None,
        limit: int = 5,
    ) -> List[Experience]:
        """
        获取相似经验

        Args:
            task_type: 任务类型
            experience_type: 经验类型（成功/失败）
            min_score: 最低分数
            limit: 返回数量

        Returns:
            经验列表
        """
        indices = self._index_by_task.get(task_type, [])
        experiences = [self._experiences[i] for i in indices]

        # 过滤
        if experience_type:
            experiences = [e for e in experiences if e.experience_type == experience_type]

        if min_score is not None:
            experiences = [
                e for e in experiences
                if e.feedback_score is not None and e.feedback_score >= min_score
            ]

        # 按时间和分数排序
        experiences.sort(
            key=lambda x: (
                x.feedback_score or 0,
                x.timestamp
            ),
            reverse=True
        )

        return experiences[:limit]

    def get_success_rate(
        self,
        task_type: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> float:
        """
        计算成功率

        Args:
            task_type: 任务类型（可选）
            agent_id: 智能体ID（可选）

        Returns:
            成功率 (0-1)
        """
        experiences = self._experiences

        if task_type:
            indices = self._index_by_task.get(task_type, [])
            experiences = [self._experiences[i] for i in indices]

        if agent_id:
            experiences = [e for e in experiences if e.agent_id == agent_id]

        if not experiences:
            return 0.0

        success_count = sum(
            1 for e in experiences
            if e.experience_type == ExperienceType.SUCCESS
        )

        return success_count / len(experiences)

    def get_best_practices(
        self,
        task_type: str,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        获取最佳实践

        Args:
            task_type: 任务类型
            top_k: 返回数量

        Returns:
            最佳实践列表
        """
        successful_experiences = self.get_similar_experiences(
            task_type=task_type,
            experience_type=ExperienceType.SUCCESS,
            min_score=0.7,
            limit=top_k * 2,
        )

        # 提取行动模式
        best_practices = []
        seen_actions = set()

        for exp in successful_experiences:
            action_key = exp.action[:100]  # 避免完全相同的行动
            if action_key not in seen_actions:
                best_practices.append({
                    "action": exp.action,
                    "context": exp.context,
                    "score": exp.feedback_score or 0.5,
                    "metadata": exp.metadata,
                })
                seen_actions.add(action_key)

            if len(best_practices) >= top_k:
                break

        return best_practices

    def update_feedback(
        self,
        task_type: str,
        timestamp: datetime,
        score: float,
    ):
        """更新经验反馈分数"""
        for exp in self._experiences:
            if exp.task_type == task_type and exp.timestamp == timestamp:
                exp.feedback_score = score
                logger.info(
                    f"Feedback updated: task={task_type}, score={score}"
                )
                return

    def _evict_low_quality(self):
        """驱逐低质量经验"""
        if not self._experiences:
            return

        # 找到分数最低的失败经验
        failures = [
            (i, e) for i, e in enumerate(self._experiences)
            if e.experience_type == ExperienceType.FAILURE
        ]

        if failures:
            # 按分数排序，移除最低分
            idx_to_remove = min(
                failures,
                key=lambda x: x[1].feedback_score or 0
            )[0]
        else:
            # 移除最旧的
            idx_to_remove = 0

        removed = self._experiences.pop(idx_to_remove)

        # 重建索引
        self._rebuild_indices()

        logger.debug(f"Evicted experience: task={removed.task_type}")

    def _rebuild_indices(self):
        """重建索引"""
        self._index_by_task.clear()
        self._index_by_agent.clear()

        for idx, exp in enumerate(self._experiences):
            if exp.task_type not in self._index_by_task:
                self._index_by_task[exp.task_type] = []
            self._index_by_task[exp.task_type].append(idx)

            if exp.agent_id not in self._index_by_agent:
                self._index_by_agent[exp.agent_id] = []
            self._index_by_agent[exp.agent_id].append(idx)

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        type_counts = {
            "success": 0,
            "failure": 0,
            "partial": 0,
        }

        for exp in self._experiences:
            type_counts[exp.experience_type.value] += 1

        avg_score = 0.0
        scored_count = sum(1 for e in self._experiences if e.feedback_score is not None)
        if scored_count > 0:
            avg_score = sum(
                e.feedback_score for e in self._experiences
                if e.feedback_score is not None
            ) / scored_count

        return {
            "total_experiences": len(self._experiences),
            "type_distribution": type_counts,
            "average_score": round(avg_score, 3),
            "unique_tasks": len(self._index_by_task),
            "unique_agents": len(self._index_by_agent),
        }
