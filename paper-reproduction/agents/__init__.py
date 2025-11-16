"""
Multi-Agent System for Paper Reproduction
基于CrewAI的多智能体论文复现系统
"""

from .base_agent import BaseResearchAgent, AgentRole
from .paper_analyzer import PaperAnalyzerAgent
from .code_generator import CodeGeneratorAgent
from .qa_agent import QualityAssuranceAgent
from .coordinator import CoordinatorAgent

__all__ = [
    "BaseResearchAgent",
    "AgentRole",
    "PaperAnalyzerAgent",
    "CodeGeneratorAgent",
    "QualityAssuranceAgent",
    "CoordinatorAgent",
]
