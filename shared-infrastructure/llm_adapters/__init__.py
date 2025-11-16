"""
LLM Adapters for Multi-Agent System
支持多种LLM后端的适配器
"""

from .base_llm import BaseLLMAdapter, LLMConfig
from .openai_adapter import OpenAIAdapter
from .anthropic_adapter import AnthropicAdapter

__all__ = [
    "BaseLLMAdapter",
    "LLMConfig",
    "OpenAIAdapter",
    "AnthropicAdapter",
]
