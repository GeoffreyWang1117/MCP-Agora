"""
Base LLM Adapter with Caching and Performance Optimization
带缓存和性能优化的LLM适配器基类
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, AsyncIterator
import hashlib
import json
import logging
from datetime import datetime, timedelta
import asyncio

logger = logging.getLogger(__name__)


@dataclass
class LLMConfig:
    """LLM配置"""
    model_name: str
    temperature: float = 0.7
    max_tokens: int = 2000
    timeout: int = 60
    max_retries: int = 3
    cache_enabled: bool = True
    cache_ttl: int = 3600  # 1小时缓存
    streaming: bool = False
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    """LLM响应"""
    content: str
    model: str
    usage: Dict[str, int]
    cached: bool = False
    latency_ms: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseLLMAdapter(ABC):
    """LLM适配器基类 - 支持缓存、重试、流式输出"""

    def __init__(self, config: LLMConfig):
        self.config = config
        self._cache: Dict[str, tuple[LLMResponse, datetime]] = {}
        self._stats = {
            "total_calls": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
            "errors": 0,
        }

    def _generate_cache_key(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """生成缓存key"""
        cache_data = {
            "messages": messages,
            "model": self.config.model_name,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            **kwargs
        }
        cache_str = json.dumps(cache_data, sort_keys=True)
        return hashlib.sha256(cache_str.encode()).hexdigest()

    def _get_from_cache(self, cache_key: str) -> Optional[LLMResponse]:
        """从缓存获取"""
        if not self.config.cache_enabled:
            return None

        if cache_key in self._cache:
            response, timestamp = self._cache[cache_key]
            if datetime.now() - timestamp < timedelta(seconds=self.config.cache_ttl):
                self._stats["cache_hits"] += 1
                response.cached = True
                logger.info(f"Cache HIT for key: {cache_key[:16]}...")
                return response
            else:
                # 缓存过期，删除
                del self._cache[cache_key]

        self._stats["cache_misses"] += 1
        return None

    def _save_to_cache(self, cache_key: str, response: LLMResponse):
        """保存到缓存"""
        if self.config.cache_enabled:
            self._cache[cache_key] = (response, datetime.now())
            logger.debug(f"Cached response for key: {cache_key[:16]}...")

    async def _call_with_retry(self, func, *args, **kwargs) -> Any:
        """带重试的调用"""
        last_error = None
        for attempt in range(self.config.max_retries):
            try:
                return await func(*args, **kwargs)
            except Exception as e:
                last_error = e
                wait_time = 2 ** attempt  # 指数退避
                logger.warning(
                    f"Attempt {attempt + 1}/{self.config.max_retries} failed: {e}. "
                    f"Retrying in {wait_time}s..."
                )
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(wait_time)

        self._stats["errors"] += 1
        raise last_error

    async def complete(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> LLMResponse:
        """
        完成对话 - 主要接口

        Args:
            messages: 对话消息列表
            **kwargs: 额外参数

        Returns:
            LLMResponse对象
        """
        self._stats["total_calls"] += 1

        # 检查缓存
        cache_key = self._generate_cache_key(messages, **kwargs)
        cached_response = self._get_from_cache(cache_key)
        if cached_response:
            return cached_response

        # 调用实际LLM
        start_time = datetime.now()
        response = await self._call_with_retry(
            self._complete_impl,
            messages,
            **kwargs
        )

        # 记录延迟
        response.latency_ms = (datetime.now() - start_time).total_seconds() * 1000

        # 更新统计
        self._stats["total_tokens"] += response.usage.get("total_tokens", 0)

        # 保存到缓存
        self._save_to_cache(cache_key, response)

        logger.info(
            f"LLM call completed: model={response.model}, "
            f"tokens={response.usage.get('total_tokens', 0)}, "
            f"latency={response.latency_ms:.0f}ms, "
            f"cached={response.cached}"
        )

        return response

    async def stream_complete(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> AsyncIterator[str]:
        """
        流式完成对话

        Args:
            messages: 对话消息列表
            **kwargs: 额外参数

        Yields:
            字符串片段
        """
        async for chunk in self._stream_complete_impl(messages, **kwargs):
            yield chunk

    @abstractmethod
    async def _complete_impl(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> LLMResponse:
        """实际的LLM调用实现 - 子类必须实现"""
        pass

    @abstractmethod
    async def _stream_complete_impl(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> AsyncIterator[str]:
        """实际的流式LLM调用实现 - 子类必须实现"""
        pass

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        cache_hit_rate = (
            self._stats["cache_hits"] / max(self._stats["total_calls"], 1) * 100
        )
        return {
            **self._stats,
            "cache_hit_rate": f"{cache_hit_rate:.1f}%",
            "cache_size": len(self._cache),
        }

    def clear_cache(self):
        """清空缓存"""
        self._cache.clear()
        logger.info("Cache cleared")
