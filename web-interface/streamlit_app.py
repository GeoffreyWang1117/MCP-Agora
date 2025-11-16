"""
Streamlit Web Interface for MCP-Agora
多智能体论文复现系统的Web界面
"""

import streamlit as st
import asyncio
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from paper_reproduction.workflows.workflow_builder import WorkflowBuilder
import logging

logging.basicConfig(level=logging.INFO)


# 页面配置
st.set_page_config(
    page_title="MCP-Agora: Multi-Agent Paper Reproduction",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# 样式
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    font-weight: bold;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 1rem;
}
.sub-header {
    font-size: 1.2rem;
    color: #666;
    text-align: center;
    margin-bottom: 2rem;
}
.agent-card {
    background-color: #f0f2f6;
    border-radius: 10px;
    padding: 1rem;
    margin: 0.5rem 0;
}
.status-success {
    color: #28a745;
    font-weight: bold;
}
.status-error {
    color: #dc3545;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


def main():
    # 标题
    st.markdown('<div class="main-header">🤖 MCP-Agora</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Multi-Agent Paper Reproduction System</div>',
        unsafe_allow_html=True
    )

    # 侧边栏配置
    with st.sidebar:
        st.header("⚙️ Configuration")

        # LLM配置
        st.subheader("LLM Settings")
        llm_provider = st.selectbox(
            "Provider",
            ["openai", "anthropic"],
            help="Select your LLM provider"
        )

        model_options = {
            "openai": ["gpt-4", "gpt-3.5-turbo"],
            "anthropic": ["claude-3-opus-20240229", "claude-3-sonnet-20240229"],
        }

        model_name = st.selectbox(
            "Model",
            model_options[llm_provider],
            help="Select the model to use"
        )

        api_key = st.text_input(
            "API Key",
            type="password",
            help="Enter your API key (or set in environment variables)"
        )

        st.divider()

        # 工作流配置
        st.subheader("Workflow Settings")

        target_framework = st.selectbox(
            "Target Framework",
            ["pytorch", "tensorflow", "jax", "numpy"],
            help="Framework for code generation"
        )

        include_tests = st.checkbox("Include Tests", value=True)
        modernize = st.checkbox("Modernize Code", value=True)
        strict_qa = st.checkbox("Strict QA", value=False)

        st.divider()

        # 系统信息
        st.subheader("📊 System Info")
        if 'workflow_builder' in st.session_state:
            builder = st.session_state['workflow_builder']
            memory_stats = builder.get_shared_memory_stats()
            exp_stats = builder.get_experience_stats()

            st.metric("Shared Memory Size", memory_stats.get('current_size', 0))
            st.metric("Total Experiences", exp_stats.get('total_experiences', 0))

    # 主内容区
    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 Paper Input",
        "🤖 Agents",
        "📊 Workflow",
        "📈 Results"
    ])

    # Tab 1: Paper Input
    with tab1:
        st.header("📝 Input Academic Paper")

        input_method = st.radio(
            "Input Method",
            ["Paste Text", "Upload PDF", "Use Example"],
            horizontal=True
        )

        paper_content = ""

        if input_method == "Paste Text":
            paper_content = st.text_area(
                "Paste paper content here",
                height=400,
                placeholder="Paste the academic paper content (abstract, introduction, methods, etc.)"
            )

        elif input_method == "Upload PDF":
            uploaded_file = st.file_uploader(
                "Upload PDF",
                type=["pdf"],
                help="Upload a PDF file of the academic paper"
            )

            if uploaded_file:
                st.info("📄 PDF upload feature coming soon! For now, please use 'Paste Text' option.")

        else:  # Use Example
            with st.expander("📄 Example: Attention Is All You Need (Transformer)", expanded=True):
                paper_content = """
Title: Attention Is All You Need

Abstract:
The dominant sequence transduction models are based on complex recurrent or
convolutional neural networks that include an encoder and a decoder. We propose
a new simple network architecture, the Transformer, based solely on attention
mechanisms, dispensing with recurrence and convolutions entirely.

Model Architecture:
The Transformer follows the overall architecture using stacked self-attention
and point-wise fully connected layers for both encoder and decoder.

Encoder: Composed of N=6 identical layers with multi-head self-attention and
feed-forward networks.

Decoder: Also N=6 identical layers with additional encoder-decoder attention.

Multi-Head Attention: Projects queries, keys, and values h times with different
learned linear projections to capture different representation subspaces.

Results:
Achieved state-of-the-art BLEU score of 28.4 on WMT 2014 English-to-German
translation task.
"""
                st.code(paper_content, language="text")

        st.divider()

        # 运行按钮
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            run_button = st.button(
                "🚀 Run Multi-Agent Workflow",
                type="primary",
                use_container_width=True,
                disabled=not paper_content
            )

        if run_button:
            run_workflow(
                paper_content,
                llm_provider,
                model_name,
                api_key,
                target_framework,
                include_tests,
                modernize,
                strict_qa
            )

    # Tab 2: Agents
    with tab2:
        st.header("🤖 Multi-Agent System")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            <div class="agent-card">
                <h3>📄 Paper Analyzer Agent</h3>
                <p><b>Role:</b> Deep paper analysis</p>
                <p><b>Capabilities:</b></p>
                <ul>
                    <li>Extract methodology and architecture</li>
                    <li>Identify technical dependencies</li>
                    <li>Provide modernization suggestions</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="agent-card">
                <h3>💻 Code Generator Agent</h3>
                <p><b>Role:</b> Generate production code</p>
                <p><b>Capabilities:</b></p>
                <ul>
                    <li>Modern framework implementation</li>
                    <li>Test case generation</li>
                    <li>Documentation and examples</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="agent-card">
                <h3>✅ Quality Assurance Agent</h3>
                <p><b>Role:</b> Code review and validation</p>
                <p><b>Capabilities:</b></p>
                <ul>
                    <li>Code quality analysis</li>
                    <li>Test coverage evaluation</li>
                    <li>Performance and security checks</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="agent-card">
                <h3>🎯 Coordinator Agent</h3>
                <p><b>Role:</b> Orchestrate workflow</p>
                <p><b>Capabilities:</b></p>
                <ul>
                    <li>Task decomposition and assignment</li>
                    <li>Progress monitoring</li>
                    <li>Result aggregation</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

    # Tab 3: Workflow
    with tab3:
        st.header("📊 LangGraph Workflow")

        st.markdown("""
        ### Workflow Architecture

        The system uses **LangGraph** for state machine-based workflow orchestration:
        """)

        # 工作流图
        st.graphviz_chart("""
        digraph {
            rankdir=LR;
            node [shape=box, style=rounded];

            Start [shape=circle, style=filled, fillcolor=green];
            Analyze [label="📄 Analyze Paper"];
            Generate [label="💻 Generate Code"];
            QA [label="✅ QA Review"];
            Finalize [label="🎯 Finalize"];
            End [shape=circle, style=filled, fillcolor=red];

            Start -> Analyze;
            Analyze -> Generate;
            Generate -> QA;
            QA -> Finalize [label="Passed"];
            QA -> Generate [label="Failed\n(retry)", style=dashed, color=red];
            Finalize -> End;
        }
        """)

        st.markdown("""
        ### Key Features

        - **State Management**: Persistent state across workflow steps
        - **Conditional Branching**: Dynamic routing based on QA results
        - **Error Handling**: Automatic retry with iterative improvement
        - **Progress Tracking**: Real-time monitoring of workflow execution
        """)

    # Tab 4: Results
    with tab4:
        st.header("📈 Workflow Results")

        if 'workflow_result' in st.session_state:
            result = st.session_state['workflow_result']

            # 状态
            if result.get('success'):
                st.success("✅ Workflow completed successfully!")
            else:
                st.error("❌ Workflow failed")

            # 阶段信息
            st.subheader("Execution Log")
            for msg in result.get('messages', []):
                st.info(msg)

            # 错误
            if result.get('errors'):
                st.subheader("⚠️ Errors")
                for error in result['errors']:
                    st.error(error)

            # Paper Analysis
            if result.get('paper_analysis'):
                with st.expander("📄 Paper Analysis Results", expanded=True):
                    analysis = result['paper_analysis']
                    st.write("**Summary:**", analysis.get('summary', 'N/A'))
                    st.write("**Core Method:**", analysis.get('core_method', 'N/A'))
                    st.write("**Architecture:**", analysis.get('architecture', 'N/A'))

            # Generated Code
            if result.get('generated_code'):
                with st.expander("💻 Generated Code", expanded=True):
                    code = result['generated_code']
                    files = code.get('files', {})

                    st.write(f"**Files Generated:** {len(files)}")
                    st.write(f"**Framework:** {code.get('framework', 'N/A')}")

                    # 显示文件
                    for filename, file_data in list(files.items())[:3]:
                        st.write(f"**{filename}**")
                        st.code(file_data.get('content', '')[:500] + "...", language="python")

            # QA Report
            if result.get('qa_report'):
                with st.expander("✅ Quality Assurance Report", expanded=True):
                    qa = result['qa_report']

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Overall Score", f"{qa.get('overall_score', 0):.1f}/10")
                    with col2:
                        st.metric("Status", "PASSED" if qa.get('passed') else "NEEDS WORK")
                    with col3:
                        issues_count = len(qa.get('issues', []))
                        st.metric("Issues Found", issues_count)

                    # 分数明细
                    st.write("**Score Breakdown:**")
                    scores = qa.get('scores_breakdown', {})
                    for category, score in scores.items():
                        st.write(f"- {category}: {score:.1f}/10")

        else:
            st.info("👈 Run the workflow from the 'Paper Input' tab to see results here")


def run_workflow(
    paper_content: str,
    llm_provider: str,
    model_name: str,
    api_key: str,
    target_framework: str,
    include_tests: bool,
    modernize: bool,
    strict_qa: bool,
):
    """运行工作流"""

    with st.spinner("🚀 Initializing multi-agent system..."):
        try:
            # 创建工作流构建器
            builder = WorkflowBuilder(
                llm_provider=llm_provider,
                model_name=model_name,
                api_key=api_key or None,
            )

            st.session_state['workflow_builder'] = builder

            # 构建工作流
            workflow = builder.build_langgraph_workflow()

            st.success("✅ Multi-agent system initialized!")

        except Exception as e:
            st.error(f"❌ Failed to initialize system: {e}")
            return

    with st.spinner("🔄 Running workflow... This may take a few minutes..."):
        try:
            # 运行工作流
            result = asyncio.run(workflow.run(
                paper_content=paper_content,
                target_framework=target_framework,
                requirements={
                    "include_tests": include_tests,
                    "modernize": modernize,
                    "strict_qa": strict_qa,
                }
            ))

            st.session_state['workflow_result'] = result

            if result.get('success'):
                st.success("✨ Workflow completed successfully!")
                st.balloons()
            else:
                st.warning("⚠️ Workflow completed with issues")

            # 切换到结果标签页
            st.rerun()

        except Exception as e:
            st.error(f"❌ Workflow execution failed: {e}")
            import traceback
            st.code(traceback.format_exc(), language="python")


if __name__ == "__main__":
    main()
