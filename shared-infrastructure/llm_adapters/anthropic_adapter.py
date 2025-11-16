"""
Anthropic LLM Adapter Implementation
Anthropic适配器实现
"""

from typing import List, Dict, AsyncIterator
import os
from anthropic import AsyncAnthropic
from .base_llm import BaseLLMAdapter, LLMConfig, LLMResponse
import logging

logger = logging.getLogger(__name__)


class AnthropicAdapter(BaseLLMAdapter):
    """Anthropic Claude适配器"""

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        api_key = config.api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Anthropic API key not provided")

        self.client = AsyncAnthropic(
            api_key=api_key,
            timeout=config.timeout,
        )

    def _convert_messages(self, messages: List[Dict[str, str]]) -> tuple[str, List[Dict]]:
        """转换消息格式为Anthropic格式"""
        system_message = ""
        claude_messages = []

        for msg in messages:
            if msg["role"] == "system":
                system_message = msg["content"]
            else:
                claude_messages.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })

        return system_message, claude_messages

    async def _complete_impl(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> LLMResponse:
        """实现Anthropic调用"""
        try:
            system_message, claude_messages = self._convert_messages(messages)

            response = await self.client.messages.create(
                model=self.config.model_name,
                system=system_message,
                messages=claude_messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                **kwargs
            )

            return LLMResponse(
                content=response.content[0].text,
                model=response.model,
                usage={
                    "prompt_tokens": response.usage.input_tokens,
                    "completion_tokens": response.usage.output_tokens,
                    "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
                },
                cached=False,
            )

        except Exception as e:
            logger.error(f"Anthropic API error: {e}")
            raise

    async def _stream_complete_impl(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> AsyncIterator[str]:
        """实现Anthropic流式调用"""
        try:
            system_message, claude_messages = self._convert_messages(messages)

            async with self.client.messages.stream(
                model=self.config.model_name,
                system=system_message,
                messages=claude_messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                **kwargs
            ) as stream:
                async for text in stream.text_stream:
                    yield text

        except Exception as e:
            logger.error(f"Anthropic streaming error: {e}")
            raise
