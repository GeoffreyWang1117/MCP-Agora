#!/usr/bin/env python3
"""
MCP-Agora 快速开始示例
演示基础的MCP协议功能

Usage:
    python examples/quick_start.py
"""

import asyncio
import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from mcp_core.protocols.research_protocol import MCPResearchServer, MCPResearchClient
except ImportError:
    # 开发环境下的导入路径
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mcp-core'))
    from protocols.research_protocol import MCPResearchServer, MCPResearchClient


async def demo_mcp_research():
    """演示MCP研究助手的基础功能"""
    
    print("🚀 MCP-Agora 快速开始演示")
    print("=" * 50)
    
    # 1. 初始化MCP研究服务器
    server = MCPResearchServer()
    print("✅ MCP研究服务器已初始化")
    
    # 2. 初始化MCP客户端
    client = MCPResearchClient()
    await client.connect()
    print("✅ MCP客户端已连接")
    
    # 3. 演示论文分析功能
    print("\n📚 演示论文分析功能:")
    paper_content = "这是一篇关于Transformer架构的论文..."
    analysis = await server.analyze_paper(paper_content, "comprehensive")
    print(f"   论文摘要: {analysis['summary']}")
    print(f"   研究方法: {analysis['methodology']}")
    
    # 4. 演示代码生成功能
    print("\n💻 演示代码生成功能:")
    code_result = await server.generate_code(analysis, "pytorch")
    print(f"   实现代码: {code_result['main_implementation']}")
    print(f"   测试用例: {code_result['test_cases']}")
    
    # 5. 演示知识综合功能
    print("\n🧠 演示知识综合功能:")
    documents = ["论文1.pdf", "论文2.pdf", "论文3.pdf"]
    query = "Transformer架构的演进历程"
    synthesis = await server.synthesize_knowledge(documents, query)
    print(f"   综合分析: {synthesis['synthesis']}")
    print(f"   关联关系: {synthesis['connections']}")
    
    # 6. 演示完整复现流程
    print("\n🔄 演示完整论文复现流程:")
    reproduction_result = await client.reproduce_paper(
        "attention_is_all_you_need.pdf", 
        "pytorch"
    )
    print(f"   复现状态: {reproduction_result['mcp_metadata']['tools_used']}")
    
    print("\n🎉 MCP-Agora 演示完成!")
    print("📖 查看 README.md 了解更多功能")
    print("🌐 启动Web界面: streamlit run web-interface/streamlit_app.py")


if __name__ == "__main__":
    try:
        asyncio.run(demo_mcp_research())
    except KeyboardInterrupt:
        print("\n👋 演示已停止")
    except Exception as e:
        print(f"❌ 演示出错: {e}")
        sys.exit(1)
