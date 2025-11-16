"""
Complete End-to-End Demo
完整的端到端演示 - 展示多智能体系统和LangGraph工作流
"""

import asyncio
import logging
from pathlib import Path

from paper_reproduction.workflows.workflow_builder import create_default_workflow

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


# 示例论文内容（简化版）
SAMPLE_PAPER = """
Title: Attention Is All You Need

Abstract:
The dominant sequence transduction models are based on complex recurrent or
convolutional neural networks that include an encoder and a decoder. The best
performing models also connect the encoder and decoder through an attention
mechanism. We propose a new simple network architecture, the Transformer,
based solely on attention mechanisms, dispensing with recurrence and convolutions
entirely.

Introduction:
Recurrent neural networks, long short-term memory and gated recurrent neural
networks in particular, have been firmly established as state of the art approaches
in sequence modeling and transduction problems such as language modeling and
machine translation. Numerous efforts have since continued to push the boundaries
of recurrent language models and encoder-decoder architectures.

Model Architecture:
The Transformer follows the overall architecture of using stacked self-attention
and point-wise, fully connected layers for both the encoder and decoder.

Encoder:
The encoder is composed of a stack of N = 6 identical layers. Each layer has two
sub-layers. The first is a multi-head self-attention mechanism, and the second is
a simple, position-wise fully connected feed-forward network.

Decoder:
The decoder is also composed of a stack of N = 6 identical layers. In addition to
the two sub-layers in each encoder layer, the decoder inserts a third sub-layer,
which performs multi-head attention over the output of the encoder stack.

Attention:
An attention function can be described as mapping a query and a set of key-value
pairs to an output, where the query, keys, values, and output are all vectors.

Multi-Head Attention:
Instead of performing a single attention function with d_model-dimensional keys,
values and queries, we found it beneficial to linearly project the queries, keys
and values h times with different, learned linear projections.

Results:
On the WMT 2014 English-to-German translation task, the big transformer model
achieves a new state-of-the-art BLEU score of 28.4, improving over the existing
best results by over 2.0 BLEU.

Conclusion:
In this work, we presented the Transformer, the first sequence transduction model
based entirely on attention, replacing the recurrent layers most commonly used in
encoder-decoder architectures with multi-headed self-attention.
"""


async def run_complete_demo():
    """运行完整演示"""

    print("=" * 80)
    print("🚀 MCP-Agora Multi-Agent Paper Reproduction System")
    print("=" * 80)
    print()

    # 1. 创建工作流
    print("📋 Step 1: Building multi-agent workflow...")
    print("-" * 80)

    workflow = create_default_workflow(
        llm_provider="openai",
        model_name="gpt-4",  # 可以改成 "gpt-3.5-turbo" 节省成本
    )

    print("✅ Workflow created successfully!")
    print()

    # 2. 显示工作流结构
    print("📊 Step 2: Workflow Architecture")
    print("-" * 80)
    print("Agents:")
    print("  1. Paper Analyzer Agent - 深度分析论文")
    print("  2. Code Generator Agent - 生成现代化代码")
    print("  3. Quality Assurance Agent - 代码审查和测试")
    print("  4. Coordinator Agent - 协调整体流程")
    print()
    print("LangGraph Workflow:")
    print("  Start → Analyze Paper → Generate Code → QA Review")
    print("                              ↑              ↓")
    print("                              └── (if failed) ┘")
    print("                                     ↓")
    print("                                  Finalize → End")
    print()

    # 3. 运行工作流
    print("🎯 Step 3: Running workflow on sample paper...")
    print("-" * 80)
    print("Paper: 'Attention Is All You Need' (Transformer)")
    print()

    try:
        # 执行工作流
        result = await workflow.run(
            paper_content=SAMPLE_PAPER,
            target_framework="pytorch",
            requirements={
                "include_tests": True,
                "modernize": True,
                "add_documentation": True,
            }
        )

        # 4. 显示结果
        print()
        print("=" * 80)
        print("📊 WORKFLOW RESULTS")
        print("=" * 80)
        print()

        # 成功状态
        print(f"Status: {'✅ SUCCESS' if result['success'] else '❌ FAILED'}")
        print()

        # 阶段信息
        print("Phases Completed:")
        for msg in result.get('messages', []):
            print(f"  {msg}")
        print()

        # 错误信息
        if result.get('errors'):
            print("⚠️  Errors:")
            for error in result['errors']:
                print(f"  {error}")
            print()

        # Paper Analysis
        if result.get('paper_analysis'):
            analysis = result['paper_analysis']
            print("📄 Paper Analysis:")
            print(f"  Summary: {analysis.get('summary', 'N/A')[:200]}...")
            print(f"  Core Method: {analysis.get('core_method', 'N/A')[:200]}...")
            print()

        # Generated Code
        if result.get('generated_code'):
            code = result['generated_code']
            files = code.get('files', {})
            print("💻 Generated Code:")
            print(f"  Files Generated: {len(files)}")
            for filename in list(files.keys())[:5]:
                print(f"    - {filename}")
            if len(files) > 5:
                print(f"    ... and {len(files) - 5} more")
            print(f"  Framework: {code.get('framework', 'N/A')}")
            print(f"  Dependencies: {len(code.get('dependencies', []))}")
            print()

        # QA Report
        if result.get('qa_report'):
            qa = result['qa_report']
            print("✅ Quality Assurance Report:")
            print(f"  Overall Score: {qa.get('overall_score', 0):.1f}/10")
            print(f"  Status: {'PASSED ✅' if qa.get('passed') else 'NEEDS IMPROVEMENT ⚠️'}")

            scores = qa.get('scores_breakdown', {})
            print("  Breakdown:")
            for category, score in scores.items():
                print(f"    - {category}: {score:.1f}/10")

            if qa.get('recommendations'):
                print("  Recommendations:")
                for rec in qa['recommendations'][:3]:
                    print(f"    • {rec}")
            print()

        # Metadata
        metadata = result.get('metadata', {})
        print("📈 Metadata:")
        print(f"  Regeneration Count: {metadata.get('regenerate_count', 0)}")
        print(f"  Completed At: {metadata.get('completed_at', 'N/A')}")
        print()

        print("=" * 80)
        print("✨ Demo completed successfully!")
        print("=" * 80)

    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        print(f"\n❌ Demo failed: {e}")


async def run_simple_demo():
    """简单演示（不需要真实的LLM API）"""

    print("=" * 80)
    print("🚀 Simple Demo (Mocked)")
    print("=" * 80)
    print()

    print("This demo shows the system architecture without calling actual LLMs.")
    print()

    # 导入并创建系统组件
    from shared_infrastructure.memory.shared_memory import SharedMemory
    from shared_infrastructure.memory.experience_store import ExperienceStore

    memory = SharedMemory(max_size=100)
    experience = ExperienceStore(max_experiences=50)

    print("✅ Shared Memory initialized")
    print("✅ Experience Store initialized")
    print()

    # 模拟写入内存
    await memory.write(
        key="demo_data",
        value={"test": "data"},
        memory_type="WORKING",
        agent_id="demo_agent",
    )

    print("📝 Wrote data to shared memory")

    # 读取内存
    data = await memory.read("demo_data")
    print(f"📖 Read data from shared memory: {data}")
    print()

    # 显示统计
    print("📊 System Stats:")
    print(f"  Memory: {memory.get_stats()}")
    print(f"  Experience: {experience.get_stats()}")
    print()

    print("=" * 80)
    print("✨ Simple demo completed!")
    print("=" * 80)


def main():
    """主函数"""
    import sys

    print()
    print("MCP-Agora Complete Demo")
    print()
    print("Options:")
    print("  1. Complete Demo (requires OpenAI/Anthropic API key)")
    print("  2. Simple Demo (no API required)")
    print()

    choice = input("Select option (1 or 2): ").strip()

    if choice == "1":
        # 检查API密钥
        import os
        if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
            print()
            print("⚠️  Warning: No API key found in environment variables")
            print("Please set OPENAI_API_KEY or ANTHROPIC_API_KEY")
            print()
            response = input("Continue anyway? (y/n): ").strip().lower()
            if response != 'y':
                return

        asyncio.run(run_complete_demo())

    elif choice == "2":
        asyncio.run(run_simple_demo())

    else:
        print("Invalid option")


if __name__ == "__main__":
    main()
