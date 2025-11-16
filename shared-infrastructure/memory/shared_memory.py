"""
Shared Memory for Inter-Agent Communication
智能体间共享内存实现
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from enum import Enum
import asyncio
import logging

logger = logging.getLogger(__name__)


class MemoryType(Enum):
    """内存类型"""
    SHORT_TERM = "short_term"  # 短期内存（当前任务）
    LONG_TERM = "long_term"    # 长期内存（跨任务）
    WORKING = "working"        # 工作内存（临时计算）
    EPISODIC = "episodic"      # 情节记忆（历史事件）


@dataclass
class MemoryEntry:
    """内存条目"""
    key: str
    value: Any
    memory_type: MemoryType
    agent_id: str
    timestamp: datetime = field(default_factory=datetime.now)
    ttl: Optional[int] = None  # 生存时间（秒）
    metadata: Dict[str, Any] = field(default_factory=dict)
    access_count: int = 0


class SharedMemory:
    """
    智能体共享内存系统

    特性：
    - 支持多种内存类型
    - 异步访问控制
    - 自动过期清理
    - 访问统计
    - 内存隔离（可选）
    """

    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self._memory: Dict[str, MemoryEntry] = {}
        self._locks: Dict[str, asyncio.Lock] = {}
        self._global_lock = asyncio.Lock()
        self._stats = {
            "total_writes": 0,
            "total_reads": 0,
            "cache_evictions": 0,
        }

    async def write(
        self,
        key: str,
        value: Any,
        memory_type: MemoryType,
        agent_id: str,
        ttl: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        写入内存

        Args:
            key: 内存键
            value: 内存值
            memory_type: 内存类型
            agent_id: 智能体ID
            ttl: 生存时间（秒）
            metadata: 元数据

        Returns:
            是否写入成功
        """
        async with self._global_lock:
            # 检查是否需要驱逐
            if len(self._memory) >= self.max_size and key not in self._memory:
                await self._evict_oldest()

            entry = MemoryEntry(
                key=key,
                value=value,
                memory_type=memory_type,
                agent_id=agent_id,
                ttl=ttl,
                metadata=metadata or {},
            )

            self._memory[key] = entry
            self._stats["total_writes"] += 1

            logger.debug(
                f"Memory written: key={key}, type={memory_type.value}, "
                f"agent={agent_id}"
            )

            return True

    async def read(
        self,
        key: str,
        agent_id: Optional[str] = None,
    ) -> Optional[Any]:
        """
        读取内存

        Args:
            key: 内存键
            agent_id: 智能体ID（用于访问控制）

        Returns:
            内存值或None
        """
        async with self._global_lock:
            entry = self._memory.get(key)

            if not entry:
                return None

            # 检查是否过期
            if entry.ttl:
                elapsed = (datetime.now() - entry.timestamp).total_seconds()
                if elapsed > entry.ttl:
                    del self._memory[key]
                    logger.debug(f"Memory expired: key={key}")
                    return None

            # 更新访问统计
            entry.access_count += 1
            self._stats["total_reads"] += 1

            logger.debug(
                f"Memory read: key={key}, agent={agent_id}, "
                f"access_count={entry.access_count}"
            )

            return entry.value

    async def read_by_type(
        self,
        memory_type: MemoryType,
        agent_id: Optional[str] = None,
    ) -> List[MemoryEntry]:
        """
        按类型读取内存

        Args:
            memory_type: 内存类型
            agent_id: 智能体ID（仅返回该智能体的内存）

        Returns:
            内存条目列表
        """
        async with self._global_lock:
            entries = [
                entry for entry in self._memory.values()
                if entry.memory_type == memory_type
                and (agent_id is None or entry.agent_id == agent_id)
            ]

            # 清理过期条目
            valid_entries = []
            for entry in entries:
                if entry.ttl:
                    elapsed = (datetime.now() - entry.timestamp).total_seconds()
                    if elapsed > entry.ttl:
                        del self._memory[entry.key]
                        continue
                valid_entries.append(entry)

            return valid_entries

    async def update(
        self,
        key: str,
        value: Any,
        agent_id: str,
    ) -> bool:
        """更新内存值"""
        async with self._global_lock:
            entry = self._memory.get(key)

            if not entry:
                logger.warning(f"Memory update failed: key={key} not found")
                return False

            entry.value = value
            entry.timestamp = datetime.now()
            entry.metadata["updated_by"] = agent_id
            entry.metadata["update_count"] = entry.metadata.get("update_count", 0) + 1

            logger.debug(f"Memory updated: key={key}, agent={agent_id}")
            return True

    async def delete(self, key: str) -> bool:
        """删除内存条目"""
        async with self._global_lock:
            if key in self._memory:
                del self._memory[key]
                logger.debug(f"Memory deleted: key={key}")
                return True
            return False

    async def clear(self, memory_type: Optional[MemoryType] = None):
        """清空内存"""
        async with self._global_lock:
            if memory_type:
                # 清空特定类型
                keys_to_delete = [
                    key for key, entry in self._memory.items()
                    if entry.memory_type == memory_type
                ]
                for key in keys_to_delete:
                    del self._memory[key]
                logger.info(f"Cleared {len(keys_to_delete)} {memory_type.value} entries")
            else:
                # 清空全部
                count = len(self._memory)
                self._memory.clear()
                logger.info(f"Cleared all {count} memory entries")

    async def _evict_oldest(self):
        """驱逐最旧的条目"""
        if not self._memory:
            return

        # 找到最旧的SHORT_TERM或WORKING内存
        candidates = [
            (key, entry) for key, entry in self._memory.items()
            if entry.memory_type in [MemoryType.SHORT_TERM, MemoryType.WORKING]
        ]

        if not candidates:
            # 如果没有临时内存，驱逐最旧的任何类型
            candidates = list(self._memory.items())

        # 按时间排序，驱逐最旧的
        oldest_key = min(candidates, key=lambda x: x[1].timestamp)[0]
        del self._memory[oldest_key]
        self._stats["cache_evictions"] += 1

        logger.debug(f"Evicted oldest memory: key={oldest_key}")

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        type_counts = {}
        for entry in self._memory.values():
            type_name = entry.memory_type.value
            type_counts[type_name] = type_counts.get(type_name, 0) + 1

        return {
            **self._stats,
            "current_size": len(self._memory),
            "max_size": self.max_size,
            "type_distribution": type_counts,
        }

    async def get_recent_entries(
        self,
        limit: int = 10,
        memory_type: Optional[MemoryType] = None,
    ) -> List[MemoryEntry]:
        """获取最近的条目"""
        async with self._global_lock:
            entries = list(self._memory.values())

            if memory_type:
                entries = [e for e in entries if e.memory_type == memory_type]

            entries.sort(key=lambda x: x.timestamp, reverse=True)
            return entries[:limit]
