# 🤖 MCP-Agora: Deep Multi-Agent System

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-Latest-orange.svg)](https://langchain.com/langgraph)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **简历级多智能体协作系统** - 展示生产级LLM应用、工作流编排和分布式智能体技术

## 🎯 项目定位

这是一个**生产级多智能体系统**，专注于学术论文的自动化分析和代码复现。项目采用2025年最新技术栈，完整实现了：

- ✅ **4个专业化智能体**的深度协作
- ✅ **LangGraph状态机**工作流编排
- ✅ **共享内存系统**实现智能体间通信
- ✅ **经验学习机制**持续优化性能
- ✅ **企业级代码质量**和工程实践

## 🔥 核心技术亮点

### 1. 深度多智能体协作

```python
4个专业化智能体：
📄 Paper Analyzer   - 论文深度分析专家
💻 Code Generator   - 现代化代码生成专家
✅ QA Specialist    - 质量保证专家
🎯 Coordinator      - 任务协调专家

特性：
✓ 角色专业化与任务分工
✓ 智能协调和动态调度
✓ 共享知识库和经验学习
✓ 容错机制和失败重试
```

### 2. LangGraph工作流编排

```python
状态机工作流：
Start → Analyze → Generate → QA Review → Finalize
           ↑         ↓
           └─(retry)─┘

特性：
✓ 声明式工作流定义
✓ 条件分支和动态路由
✓ 状态持久化和追踪
✓ 自动错误恢复
```

### 3. 先进的LLM工程实践

```python
优化技术：
✓ 智能缓存 (SHA256键值缓存)
✓ 指数退避重试机制
✓ 流式输出支持
✓ 成本和性能追踪
✓ 多LLM后端 (OpenAI, Anthropic)
```

### 4. 共享基础设施

```python
核心组件：
✓ 共享内存系统 - 智能体间通信
✓ 经验存储系统 - 持续学习优化
✓ LLM适配器层 - 统一接口
✓ 监控和统计 - 性能追踪
```

## 🚀 快速开始

### 安装依赖

```bash
# 克隆项目
git clone https://github.com/GeoffreyWang1117/MCP-Agora.git
cd MCP-Agora

# 切换到多智能体分支
git checkout claude/deep-multi-agent-system-01FkN7sh7Ay8gA9b2E421F1g

# 安装依赖
pip install -r requirements.txt

# 设置API密钥
export OPENAI_API_KEY=your_key_here
# 或
export ANTHROPIC_API_KEY=your_key_here
```

### 运行演示

```bash
# 1. 命令行演示
python examples/complete_demo.py

# 2. Streamlit可视化界面
streamlit run web-interface/streamlit_app.py
```

### 代码示例

```python
from paper_reproduction.workflows.workflow_builder import create_default_workflow

# 创建工作流
workflow = create_default_workflow(
    llm_provider="openai",
    model_name="gpt-4"
)

# 运行论文分析
result = await workflow.run(
    paper_content=your_paper_text,
    target_framework="pytorch",
    requirements={
        "include_tests": True,
        "modernize": True,
    }
)

# 查看结果
print(f"成功: {result['success']}")
print(f"生成文件: {len(result['generated_code']['files'])}")
print(f"QA分数: {result['qa_report']['overall_score']}/10")
```

## 📁 项目结构

```
MCP-Agora/
├── shared-infrastructure/          # 🔧 共享基础设施
│   ├── llm_adapters/              # LLM适配器 (OpenAI, Anthropic)
│   │   ├── base_llm.py           # 基类 (缓存、重试、监控)
│   │   ├── openai_adapter.py     # OpenAI实现
│   │   └── anthropic_adapter.py  # Anthropic实现
│   └── memory/                    # 内存系统
│       ├── shared_memory.py      # 共享内存 (智能体通信)
│       └── experience_store.py   # 经验存储 (学习系统)
│
├── paper-reproduction/             # 📚 论文复现系统
│   ├── agents/                    # 智能体实现
│   │   ├── base_agent.py         # 基础智能体类
│   │   ├── paper_analyzer.py     # 论文分析智能体
│   │   ├── code_generator.py     # 代码生成智能体
│   │   ├── qa_agent.py           # 质量保证智能体
│   │   └── coordinator.py        # 协调者智能体
│   └── workflows/                 # LangGraph工作流
│       ├── reproduction_flow.py  # 复现工作流
│       └── workflow_builder.py   # 工作流构建器
│
├── web-interface/                  # 🌐 Web界面
│   └── streamlit_app.py           # Streamlit可视化面板
│
├── examples/                       # 📋 示例代码
│   └── complete_demo.py           # 完整演示
│
└── tests/                          # 🧪 测试
    └── test_agents.py             # 单元测试
```

## 🎨 系统架构

详见 [DEEP_MULTI_AGENT_ARCHITECTURE.md](DEEP_MULTI_AGENT_ARCHITECTURE.md)

### 核心架构图

```
┌─────────────────────────────────────────────────────────────┐
│                   Coordinator Agent                         │
│              (任务分配 & 结果聚合)                            │
└───────────────────┬─────────────────────────────────────────┘
                    │
        ┌───────────┼───────────┐
        │           │           │
   ┌────▼────┐ ┌───▼────┐ ┌───▼─────┐
   │ Paper   │ │ Code   │ │   QA    │
   │Analyzer │ │Generator│ │Specialist│
   └────┬────┘ └───┬────┘ └───┬─────┘
        │          │           │
        └──────────┼───────────┘
                   │
        ┌──────────▼──────────┐
        │  Shared Memory      │
        │  Experience Store   │
        │  LLM Adapters       │
        └─────────────────────┘
```

## 📊 核心功能演示

### 1. Paper Analyzer Agent

```python
analyzer = PaperAnalyzerAgent(...)

result = await analyzer.execute_task(
    task_description="Analyze Transformer paper",
    context={"paper_content": paper_text}
)

# 输出结构化分析
{
    "summary": "论文摘要",
    "core_method": "核心方法",
    "architecture": "技术架构",
    "dependencies": ["torch", "numpy"],
    "modernization_suggestions": "现代化建议"
}
```

### 2. Code Generator Agent

```python
generator = CodeGeneratorAgent(...)

result = await generator.generate_implementation(
    target_framework="pytorch",
    include_tests=True
)

# 生成生产级代码
{
    "files": {
        "model.py": {...},
        "train.py": {...},
        "test_model.py": {...}
    },
    "dependencies": [...],
    "framework": "pytorch"
}
```

### 3. QA Specialist Agent

```python
qa = QualityAssuranceAgent(...)

report = await qa.review_code()

# 多维度质量报告
{
    "overall_score": 8.5,
    "scores_breakdown": {
        "code_quality": 9.0,
        "test_coverage": 8.0,
        "performance": 8.5,
        "security": 9.0,
        "documentation": 8.0
    },
    "recommendations": [...]
}
```

### 4. LangGraph Workflow

```python
workflow = ReproductionWorkflow(
    paper_analyzer, code_generator, qa_agent
)

# 运行完整工作流
result = await workflow.run(
    paper_content=paper,
    target_framework="pytorch"
)

# 自动处理：
# 1. 分析论文
# 2. 生成代码
# 3. QA审查
# 4. 如果不通过，重新生成(最多2次)
# 5. 返回最终结果
```

## 🎯 技术栈

```python
核心框架：
- LangGraph       # 工作流编排
- LangChain       # LLM应用基础
- asyncio         # 异步处理

LLM集成：
- OpenAI API      # GPT-4, GPT-3.5
- Anthropic API   # Claude 3

Web界面：
- Streamlit       # 可视化面板

开发工具：
- Python 3.11+    # 现代Python
- Type Hints      # 类型注解
- pytest          # 单元测试
- logging         # 日志系统
```

## 📈 性能优化

### 缓存策略

```python
# LLM调用缓存
- SHA256哈希键值
- 1小时TTL
- 自动过期清理
- 缓存命中率统计

# 示例统计
{
    "cache_hits": 45,
    "cache_misses": 15,
    "cache_hit_rate": "75.0%"
}
```

### 成本优化

```python
# 智能模型选择
- 简单任务: gpt-3.5-turbo
- 复杂任务: gpt-4

# Token管理
- 输入截断(8000字符)
- 上下文优化
- 批处理
```

## 🧪 测试

```bash
# 运行单元测试
pytest tests/ -v

# 测试覆盖率
pytest --cov=paper_reproduction tests/

# 测试特定模块
pytest tests/test_agents.py -v
```

## 📚 文档

- [深度架构文档](DEEP_MULTI_AGENT_ARCHITECTURE.md) - 完整技术架构
- [原始README](README.md) - 项目概述
- [实施计划](IMPLEMENTATION_PLAN.md) - 开发路线图

## 🎓 适合简历的技能展示

这个项目展示了以下技能：

### 核心技术能力

```
✅ Multi-Agent Systems (多智能体系统)
✅ LLM Engineering (大语言模型工程)
✅ Workflow Orchestration (工作流编排)
✅ Distributed Systems (分布式系统)
✅ Async Python (异步Python)
✅ Production-Ready Code (生产级代码)
```

### 工程实践

```
✅ 类型安全 (Type Safety)
✅ 错误处理 (Error Handling)
✅ 性能优化 (Performance Optimization)
✅ 缓存策略 (Caching Strategy)
✅ 监控统计 (Monitoring & Metrics)
✅ 单元测试 (Unit Testing)
```

### 架构设计

```
✅ 模块化设计 (Modular Design)
✅ 设计模式 (Design Patterns)
✅ 可扩展架构 (Scalable Architecture)
✅ 状态管理 (State Management)
✅ 依赖注入 (Dependency Injection)
```

## 🌟 项目亮点

1. **技术前瞻性** - 采用2025年最新技术栈
2. **工程完整性** - 从设计到实现到测试的完整流程
3. **实用价值** - 解决学术研究中的实际痛点
4. **代码质量** - 生产级代码标准
5. **可展示性** - 可视化界面 + 完整文档

## 📧 联系方式

- GitHub: [@GeoffreyWang1117](https://github.com/GeoffreyWang1117)
- Email: [your-email]

## 📄 许可证

MIT License - 详见 [LICENSE](LICENSE) 文件

---

⭐ **如果这个项目对你有帮助，请给个Star！**

🚀 **展示简历级的多智能体系统实现**
