# MCP-Agora: AI Research Assistant 2025

🚀 **基于MCP协议的下一代AI研究助手**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![CrewAI](https://img.shields.io/badge/CrewAI-0.102.0-green.svg)](https://crewai.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-Latest-orange.svg)](https://langchain.com/langgraph)
[![MCP](https://img.shields.io/badge/MCP-Protocol-red.svg)](https://modelcontextprotocol.io)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/GeoffreyWang1117/MCP-Agora/blob/main/LICENSE)

## 🎯 项目简介

MCP-Agora是一个采用2025年最新技术栈的AI研究助手，专注于解决学术研究中的两大核心痛点：

1. **📚 论文快速复现** - 自动分析论文并生成现代化代码实现
2. **🧠 多文档知识综合** - 深度理解和综合多篇相关文献

### 🔥 技术亮点

- **MCP Protocol** - 首批采用Anthropic最新Model Context Protocol标准
- **CrewAI + LangGraph** - 下一代多智能体协作框架
- **智能缓存** - Redis驱动的LLM调用优化
- **多向量引擎** - ChromaDB/Qdrant双引擎支持

## 🏗️ 核心功能

### 📖 论文复现助手
- 🔍 **智能论文解析** - 自动提取方法、架构、实现细节
- 🔄 **技术栈现代化** - 将传统代码转换为当前主流框架
- 🧪 **自动测试生成** - 生成完整的测试用例和验证脚本
- 📦 **一键部署** - Docker化部署和CI/CD配置

### 🧠 知识综合分析
- 📚 **多文档RAG** - 基于向量数据库的语义检索
- 🕸️ **知识图谱构建** - 自动发现概念关联和研究脉络
- 💡 **洞察生成** - 跨文档的深度分析和趋势识别
- 🎨 **可视化展示** - 交互式知识图谱和分析结果

## 🚀 快速开始

### 环境要求
- Python 3.11+
- Docker (可选)
- Redis (推荐)

### 安装步骤

```bash
# 1. 克隆项目
git clone https://github.com/GeoffreyWang1117/MCP-Agora.git
cd MCP-Agora

# 2. 创建虚拟环境
conda create -n mcp-agora python=3.11
conda activate mcp-agora

# 3. 安装依赖
pip install -r requirements.txt

# 4. 启动Redis (可选但推荐)
docker run -d --name redis -p 6379:6379 redis:alpine

# 5. 运行演示
python examples/quick_start.py
```

### 🌐 Web界面启动

```bash
# Streamlit界面
streamlit run web-interface/streamlit_app.py

# 或FastAPI服务
uvicorn web-interface.api.main:app --reload
```

## 📁 项目结构

```
MCP-Agora/
├── 📁 mcp-core/                    # 🔥 MCP协议核心
│   ├── protocols/                 # 协议定义
│   ├── servers/                   # MCP服务器
│   └── clients/                   # MCP客户端
├── 📁 paper-reproduction/          # 📚 论文复现系统
│   ├── agents/                    # 智能体实现
│   ├── workflows/                 # LangGraph工作流
│   └── templates/                 # 代码模板
├── 📁 knowledge-synthesis/         # 🧠 知识综合系统
│   ├── rag_system/               # RAG实现
│   ├── knowledge_graph/          # 知识图谱
│   └── synthesis/                # 综合分析
├── 📁 shared-infrastructure/       # 🔧 共享基础设施
│   ├── llm_adapters/             # LLM适配器
│   ├── vector_stores/            # 向量数据库
│   └── utils/                    # 工具函数
├── 📁 web-interface/              # 🌐 Web界面
│   ├── streamlit_app.py          # Streamlit应用
│   └── api/                      # FastAPI接口
└── 📁 examples/                   # 📋 示例案例
    ├── paper-cases/              # 论文复现案例
    └── research-cases/           # 研究案例
```

## 🎯 使用案例

### 案例1: Transformer论文复现

```python
from mcp_core.clients.mcp_client import MCPResearchClient
from paper_reproduction.workflows.reproduction_flow import ReproductionFlow

# 初始化客户端
client = MCPResearchClient()
flow = ReproductionFlow(client)

# 复现经典Transformer论文
result = await flow.reproduce_paper(
    paper_path="papers/attention_is_all_you_need.pdf",
    target_framework="pytorch",
    modernize=True
)

print(f"生成代码: {result['implementation']}")
print(f"测试用例: {result['tests']}")
print(f"部署配置: {result['deployment']}")
```

### 案例2: 多文档知识综合

```python
from knowledge_synthesis.synthesis.multi_doc_analyzer import MultiDocAnalyzer

# 分析多篇RAG相关论文
analyzer = MultiDocAnalyzer()
synthesis = await analyzer.synthesize_documents([
    "papers/rag_original.pdf",
    "papers/rag_improvements.pdf", 
    "papers/advanced_rag.pdf"
], query="RAG技术发展趋势和最佳实践")

print(f"综合分析: {synthesis['insights']}")
print(f"技术演进: {synthesis['evolution']}")
print(f"实践建议: {synthesis['recommendations']}")
```

## 🔧 配置说明

### 环境变量配置

```bash
# .env 文件
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
REDIS_URL=redis://localhost:6379
QDRANT_URL=http://localhost:6333
```

### MCP服务器配置

```python
# config/mcp_config.py
MCP_CONFIG = {
    "server_port": 3000,
    "max_connections": 100,
    "tools": [
        "paper_analysis",
        "code_generation", 
        "knowledge_synthesis",
        "reproduction_guide"
    ]
}
```

## 📊 性能优化

### 缓存策略
- **LLM调用缓存** - Redis存储，减少API成本
- **向量检索缓存** - 常用查询结果缓存
- **文档解析缓存** - PDF解析结果持久化

### 并发处理
- **异步处理** - asyncio支持高并发
- **任务队列** - Celery处理长时间任务
- **负载均衡** - 多实例部署支持

## 🤝 贡献指南

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 查看远程仓库了解详情

## 👨‍💻 作者

**Geoffrey Wang** - [GitHub](https://github.com/GeoffreyWang1117)

- 📧 Email: [联系邮箱]
- 💼 LinkedIn: [LinkedIn档案]
- 🐦 Twitter: [@GeoffreyWang]

## 🌟 致谢

- [Anthropic](https://anthropic.com) - MCP Protocol
- [CrewAI](https://crewai.com) - 多智能体框架
- [LangChain](https://langchain.com) - LLM应用框架
- [ChromaDB](https://chromadb.com) - 向量数据库

## 📈 项目路线图

- [x] MCP协议核心实现
- [x] 基础论文复现功能
- [ ] 高级多智能体协作
- [ ] 知识图谱可视化
- [ ] 云端部署支持
- [ ] 多模态文档处理

---

⭐ 如果这个项目对你有帮助，请给个 Star！

📢 欢迎关注我的其他AI项目：[GitHub主页](https://github.com/GeoffreyWang1117)
