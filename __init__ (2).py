"""
Enterprise RAG Knowledge Base - Streamlit Web UI
==================================================
Run with: streamlit run app/streamlit_app.py
"""

import sys
import os
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import json

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Enterprise RAG Knowledge Base",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #0d6efd 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .metric-card {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
        margin: 0.25rem;
    }
    .source-card {
        background: #f0f7ff;
        border-left: 4px solid #0d6efd;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0 6px 6px 0;
    }
    .answer-box {
        background: #e8f5e9;
        border: 1px solid #4caf50;
        border-radius: 8px;
        padding: 1.25rem;
        margin: 1rem 0;
        font-size: 1.05rem;
        line-height: 1.6;
    }
    .confidence-high { color: #2e7d32; font-weight: bold; }
    .confidence-mid  { color: #f57c00; font-weight: bold; }
    .confidence-low  { color: #c62828; font-weight: bold; }
    .stButton>button {
        background-color: #0d6efd;
        color: white;
        border-radius: 6px;
        border: none;
        padding: 0.5rem 2rem;
        font-size: 1rem;
    }
    .stButton>button:hover { background-color: #0a58ca; }
</style>
""", unsafe_allow_html=True)


# ── Session State ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading RAG Pipeline...")
def load_pipeline():
    from src.pipeline.rag_pipeline import RAGPipeline
    return RAGPipeline(auto_load=True)


def init_session():
    defaults = {
        "query_history": [],
        "pipeline_ready": False,
        "last_result": None,
        "active_tab": "query",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session()

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1 style='margin:0; font-size:2rem;'>🧠 Enterprise RAG Knowledge Base</h1>
    <p style='margin:0.25rem 0 0 0; opacity:0.85; font-size:1rem;'>
        Retrieval-Augmented Generation • Data Science Final Project
    </p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    # Load pipeline
    pipeline = load_pipeline()
    st.success("✅ Pipeline Ready")

    # Stats
    stats = pipeline.get_stats()
    st.markdown("### 📊 Knowledge Base Stats")
    vs = stats.get("vector_store", {})
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Chunks", vs.get("total_chunks", 0))
        st.metric("Documents", vs.get("unique_documents", 0))
    with col2:
        st.metric("Sources", vs.get("unique_sources", 0))
        st.metric("Queries", stats.get("queries_served", 0))

    st.markdown("---")
    st.markdown("### 🔧 Settings")

    retrieval_mode = st.selectbox(
        "Retrieval Mode",
        ["hybrid", "dense", "sparse"],
        index=0,
        help="hybrid = BM25 + FAISS | dense = FAISS only | sparse = BM25 only"
    )

    top_k = st.slider(
        "Top-K Chunks",
        min_value=1, max_value=10, value=5,
        help="Number of document chunks to retrieve"
    )

    use_reranker = st.toggle("Use Reranker", value=True,
                             help="Cross-encoder reranker for higher precision")

    st.markdown("---")
    st.markdown("### 📁 Document Upload")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "md", "csv", "json"],
        accept_multiple_files=True,
        help="Supported: PDF, TXT, Markdown, CSV, JSON"
    )

    if uploaded_files and st.button("📥 Ingest Documents", use_container_width=True):
        with st.spinner("Processing documents..."):
            upload_dir = Path("data/uploads")
            upload_dir.mkdir(parents=True, exist_ok=True)

            results = []
            for f in uploaded_files:
                file_path = upload_dir / f.name
                with open(file_path, "wb") as out:
                    out.write(f.getbuffer())
                result = pipeline.ingest_file(str(file_path))
                results.append(result)

            total_chunks = sum(r.get("chunks_added", 0) for r in results)
            st.success(f"✅ Ingested {len(uploaded_files)} files → {total_chunks} chunks added!")
            st.rerun()

    st.markdown("---")
    with st.expander("🔑 API Configuration"):
        hf_token = st.text_input(
            "HuggingFace API Token",
            type="password",
            placeholder="hf_...",
            help="Get free token at huggingface.co"
        )
        if hf_token:
            pipeline.llm.hf_api_token = hf_token
            st.success("Token set!")


# ── Main Tabs ─────────────────────────────────────────────────────────────────
tab_query, tab_docs, tab_history, tab_eval = st.tabs([
    "🔍 Ask a Question",
    "📚 Knowledge Base",
    "📜 Query History",
    "📊 Evaluation"
])

# ── TAB 1: Query ──────────────────────────────────────────────────────────────
with tab_query:
    col_main, col_info = st.columns([2, 1])

    with col_main:
        st.markdown("### 💬 Ask Anything About Your Documents")

        query_input = st.text_area(
            "Your Question",
            placeholder="e.g., What are the main features described in the documents? What is the return policy?",
            height=100,
            key="query_input",
        )

        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
        with col_btn1:
            search_btn = st.button("🔍 Search", use_container_width=True, type="primary")
        with col_btn2:
            clear_btn = st.button("🗑️ Clear", use_container_width=True)

        if clear_btn:
            st.session_state.last_result = None
            st.rerun()

        # Example queries
        with st.expander("💡 Example Questions"):
            examples = [
                "What are the key topics covered in the documents?",
                "Summarize the main findings.",
                "What recommendations are made?",
                "What data or statistics are mentioned?",
            ]
            for ex in examples:
                if st.button(f"→ {ex}", key=f"ex_{ex[:20]}"):
                    st.session_state.query_input = ex
                    st.rerun()

        if search_btn and query_input.strip():
            with st.spinner("🔍 Searching knowledge base..."):
                pipeline.cfg.retrieval.retrieval_mode = retrieval_mode
                pipeline.cfg.retrieval.use_reranker = use_reranker

                result = pipeline.query(query_input.strip(), top_k=top_k)
                st.session_state.last_result = result
                st.session_state.query_history.insert(0, {
                    "question": query_input,
                    "answer": result.get("answer", ""),
                    "confidence": result.get("confidence", 0),
                    "time_ms": result.get("retrieval_time_ms", 0),
                })

        # Display result
        if st.session_state.last_result:
            result = st.session_state.last_result
            st.markdown("---")

            # Confidence indicator
            conf = result.get("confidence", 0)
            conf_cls = "high" if conf > 0.6 else ("mid" if conf > 0.3 else "low")
            conf_emoji = "🟢" if conf > 0.6 else ("🟡" if conf > 0.3 else "🔴")

            c1, c2, c3 = st.columns(3)
            c1.metric("Confidence", f"{conf_emoji} {conf:.0%}")
            c2.metric("Response Time", f"{result.get('retrieval_time_ms', 0)} ms")
            c3.metric("Model", result.get("model", "N/A").split("/")[-1])

            # Answer
            st.markdown("#### 💡 Answer")
            st.markdown(f"""
            <div class="answer-box">
                {result.get('answer', 'No answer generated.').replace(chr(10), '<br>')}
            </div>
            """, unsafe_allow_html=True)

            # Sources
            sources = result.get("sources", [])
            if sources:
                st.markdown(f"#### 📎 Sources ({len(sources)} chunks retrieved)")
                for i, src in enumerate(sources):
                    with st.expander(
                        f"📄 {src.get('filename', 'Unknown')} "
                        f"{'• Page ' + str(src['page']) if src.get('page') else ''} "
                        f"| Relevance: {src.get('relevance_score', 0):.3f}"
                    ):
                        st.markdown(f"""
                        <div class="source-card">
                            <b>File:</b> {src.get('source', 'N/A')}<br>
                            <b>Chunk ID:</b> {src.get('chunk_id', 'N/A')}<br>
                            <b>Relevance Score:</b> {src.get('relevance_score', 0):.4f}
                        </div>
                        """, unsafe_allow_html=True)
                        st.text(src.get("preview", ""))

    with col_info:
        st.markdown("### ℹ️ How It Works")
        steps = [
            ("1️⃣ Embed Query", "Your question → dense vector"),
            ("2️⃣ Retrieve", "FAISS + BM25 hybrid search"),
            ("3️⃣ Rerank", "Cross-encoder precision boost"),
            ("4️⃣ Generate", "LLM creates grounded answer"),
        ]
        for title, desc in steps:
            st.markdown(f"""
            <div style="background:#f8f9fa; border-radius:6px; padding:0.6rem 1rem; margin:0.4rem 0;">
                <b>{title}</b><br><small>{desc}</small>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 🚀 Quick Load Demo Data")
        if st.button("📥 Load Sample Documents", use_container_width=True):
            from scripts.ingest_documents import create_sample_documents
            with st.spinner("Creating and ingesting sample docs..."):
                create_sample_documents()
                result = pipeline.ingest_directory("data/sample_documents")
                st.success(f"✅ {result['chunks_added']} chunks loaded!")
                st.rerun()

# ── TAB 2: Knowledge Base ─────────────────────────────────────────────────────
with tab_docs:
    st.markdown("### 📚 Ingested Documents")

    docs = pipeline.list_documents()
    if docs:
        df = pd.DataFrame(docs)
        st.dataframe(
            df,
            use_container_width=True,
            column_config={
                "source": st.column_config.TextColumn("Source Path", width="large"),
                "filename": st.column_config.TextColumn("Filename"),
                "file_type": st.column_config.TextColumn("Type", width="small"),
                "chunk_count": st.column_config.NumberColumn("Chunks", width="small"),
            }
        )

        # Chart: chunks per document
        if len(docs) > 1:
            st.markdown("#### Chunks Distribution")
            chart_data = pd.DataFrame({
                "Document": [d["filename"] or d["source"].split("/")[-1] for d in docs],
                "Chunks": [d["chunk_count"] for d in docs]
            }).set_index("Document")
            st.bar_chart(chart_data)
    else:
        st.info("📭 No documents ingested yet. Upload files in the sidebar or load sample data.")

    # Vector Store Details
    with st.expander("🗃️ Vector Store Details"):
        vs_stats = pipeline.get_stats()
        st.json(vs_stats)

# ── TAB 3: Query History ──────────────────────────────────────────────────────
with tab_history:
    st.markdown("### 📜 Query History")

    history = st.session_state.query_history
    if history:
        # Summary metrics
        avg_conf = sum(h["confidence"] for h in history) / len(history)
        avg_time = sum(h.get("time_ms", 0) for h in history) / len(history)

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Queries", len(history))
        c2.metric("Avg Confidence", f"{avg_conf:.0%}")
        c3.metric("Avg Response Time", f"{avg_time:.0f} ms")

        st.markdown("---")
        for i, h in enumerate(history):
            with st.expander(
                f"Q{len(history)-i}: {h['question'][:70]}... | Conf: {h['confidence']:.0%}"
            ):
                st.markdown(f"**Question:** {h['question']}")
                st.markdown(f"**Answer:** {h['answer']}")
                st.markdown(f"**Confidence:** {h['confidence']:.4f}")

        if st.button("🗑️ Clear History"):
            st.session_state.query_history = []
            st.rerun()
    else:
        st.info("No queries yet. Ask a question in the '🔍 Ask a Question' tab.")

# ── TAB 4: Evaluation ─────────────────────────────────────────────────────────
with tab_eval:
    st.markdown("### 📊 RAG Pipeline Evaluation")

    st.markdown("""
    Evaluate your RAG pipeline using these metrics:
    - **Context Precision**: Are retrieved chunks relevant?
    - **Context Recall**: Is the ground truth covered by retrieved context?
    - **Answer Faithfulness**: Is the answer grounded in the context?
    - **Answer Relevancy**: Does the answer address the question?
    """)

    # Manual evaluation
    st.markdown("#### 🧪 Manual Evaluation")
    eval_question = st.text_input("Test Question", placeholder="Enter a question...")
    eval_gt = st.text_area("Ground Truth Answer", placeholder="Enter the expected answer...", height=80)

    if st.button("🧮 Evaluate This Sample") and eval_question and eval_gt:
        with st.spinner("Evaluating..."):
            from src.evaluation.evaluator import RAGEvaluator, EvalSample

            result = pipeline.query(eval_question)
            contexts = [s["preview"] for s in result.get("sources", [])]

            evaluator = RAGEvaluator(use_semantic_similarity=False)
            sample = EvalSample(
                question=eval_question,
                ground_truth_answer=eval_gt,
                generated_answer=result.get("answer", ""),
                retrieved_contexts=contexts,
            )
            eval_result = evaluator.evaluate_sample(sample)

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Context Precision", f"{eval_result.context_precision:.2f}")
            c2.metric("Context Recall", f"{eval_result.context_recall:.2f}")
            c3.metric("Faithfulness", f"{eval_result.answer_faithfulness:.2f}")
            c4.metric("Relevancy", f"{eval_result.answer_relevancy:.2f}")
            c5.metric("Overall", f"{eval_result.overall_score:.2f}")

    # Batch evaluation from file
    st.markdown("---")
    st.markdown("#### 📁 Batch Evaluation")
    eval_file = st.file_uploader("Upload evaluation dataset (JSON)", type=["json"])

    if eval_file and st.button("▶️ Run Batch Evaluation"):
        with st.spinner("Running evaluation..."):
            import tempfile
            from src.evaluation.evaluator import RAGEvaluator

            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
                tmp.write(eval_file.getbuffer())
                tmp_path = tmp.name

            evaluator = RAGEvaluator(use_semantic_similarity=False)
            samples = evaluator.load_eval_dataset(tmp_path)

            for sample in samples:
                result = pipeline.query(sample.question)
                sample.generated_answer = result.get("answer", "")
                sample.retrieved_contexts = [s["preview"] for s in result.get("sources", [])]

            eval_results = evaluator.evaluate_dataset(samples)

            st.success(f"Evaluated {eval_results['num_samples']} samples")
            metrics_df = pd.DataFrame([{
                "Metric": k,
                "Score": f"{v:.4f}",
                "Grade": "A" if v > 0.8 else ("B" if v > 0.6 else ("C" if v > 0.4 else "D"))
            } for k, v in eval_results.items() if isinstance(v, float)])
            st.dataframe(metrics_df, use_container_width=True)
