"""
MCP-Agora: AI Research Assistant 2025
基于MCP协议的下一代AI研究助手

Author: Geoffrey Wang
GitHub: https://github.com/GeoffreyWang1117/MCP-Agora
"""

__version__ = "0.1.0"
__author__ = "Geoffrey Wang"
__email__ = "geoffrey.wang1117@gmail.com"

from .protocols.research_protocol import (
    MCPResourceType,
    MCPResource,
    MCPResearchServer,
    MCPResearchClient,
)

__all__ = [
    "MCPResourceType",
    "MCPResource", 
    "MCPResearchServer",
    "MCPResearchClient",
]
