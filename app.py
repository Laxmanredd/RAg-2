"""
Streamlit demo app.
Run:  streamlit run app.py
"""
import streamlit as st

from config import CHROMA_DIR, CHROMA_COLLECTION, GROQ_API_KEY, CHUNKS_PATH, CITATIONS_PATH, METADATA_PATH

st.set_page_config(page_title="arXiv RAG", page_icon="📄", layout="wide")
st.title("📄 arXiv RAG — AI Research Assistant")
st.caption("Ask questions about AI/ML research papers.")


@st.cache_resource(show_spinner="Loading models...")
def load_pipeline(phase: int):
    from embedding.minilm_embedder import MiniLMEmbedder
    from vectorstore.chroma_store import ChromaStore
    from retrieval.dense_retriever import DenseRetriever
    from generation.groq_client import GroqClient
    from pipeline.rag_pipeline import RAGPipeline

    embedder = MiniLMEmbedder()
    store = ChromaStore(persist_dir=CHROMA_DIR, collection_name=CHROMA_COLLECTION)
    retriever = DenseRetriever(embedder=embedder, store=store)
    generator = GroqClient(api_key=GROQ_API_KEY)
    reranker = None
    confidence_scorer = None

    if phase >= 2:
        from retrieval.hybrid_retriever import HybridRetriever
        from retrieval.reranker import CrossEncoderReranker
        from confidence.scoring import ConfidenceScorer
        retriever = HybridRetriever(dense=DenseRetriever(embedder, store), chunks_path=CHUNKS_PATH)
        reranker = CrossEncoderReranker()
        confidence_scorer = ConfidenceScorer(embedder=embedder)

    if phase >= 3:
        import json
        from ingestion.arxiv_loader import load_metadata
        from graph.builder import build_graph
        from retrieval.graph_retriever import GraphRetriever
        metadata = load_metadata(METADATA_PATH)
        citations = json.loads(CITATIONS_PATH.read_text()) if CITATIONS_PATH.exists() else {}
        graph = build_graph(metadata, citations)
        retriever = GraphRetriever(base_retriever=retriever, graph=graph, store=store)

    return RAGPipeline(
        retriever=retriever,
        generator=generator,
        reranker=reranker,
        confidence_scorer=confidence_scorer,
    )


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    phase = st.selectbox("RAG Phase", [1, 2, 3], index=0,
                         help="1=Dense, 2=Hybrid+Rerank, 3=Graph")
    top_k = st.slider("Top-K chunks", 1, 10, 5)
    st.divider()
    st.markdown("**Phase legend**\n- Phase 1: Dense retrieval\n- Phase 2: BM25 + dense + reranker + confidence\n- Phase 3: Graph-augmented")

pipeline = load_pipeline(phase)

# ── Main input ────────────────────────────────────────────────────────────────
question = st.text_input("Ask a question about AI research:",
                         placeholder="e.g. What is the key idea behind RAG?")

if question:
    with st.spinner("Retrieving and generating..."):
        response = pipeline.query(question, top_k=top_k)

    st.markdown("### Answer")
    st.markdown(response.answer)

    # ── Confidence (Phase 2+) ─────────────────────────────────────────────
    if response.confidence:
        st.markdown("### Confidence")
        col1, col2, col3 = st.columns(3)
        col1.metric("Retrieval", f"{response.confidence.retrieval:.2f}")
        col2.metric("Answer", f"{response.confidence.answer:.2f}")
        col3.metric("Agreement", f"{response.confidence.agreement:.2f}")
        st.caption("⚠️ Scores are signals, not calibrated probabilities.")

    # ── Citations ─────────────────────────────────────────────────────────
    if response.citations:
        st.markdown("### Sources")
        for c in response.citations:
            with st.expander(f"[{c.paper_id}] {c.paper_title}"):
                st.markdown(f"**Excerpt:** {c.chunk_text}...")
                st.markdown(f"[📄 View PDF]({c.pdf_url})")

    # ── Retrieved chunks (debug) ──────────────────────────────────────────
    with st.expander(f"Retrieved chunks ({len(response.retrieved_chunks)})", expanded=False):
        for i, chunk in enumerate(response.retrieved_chunks):
            st.markdown(f"**Chunk {i+1}** — `{chunk.chunk_id}` | score: `{chunk.score:.4f}` | source: `{chunk.source}`")
            st.text(chunk.text[:400])
            st.divider()

    # ── Graph viz (Phase 3) ───────────────────────────────────────────────
    if phase == 3 and response.retrieved_chunks:
        try:
            from graph.visualizer import render_subgraph
            import json
            from ingestion.arxiv_loader import load_metadata
            from graph.builder import build_graph

            metadata = load_metadata(METADATA_PATH)
            citations = json.loads(CITATIONS_PATH.read_text()) if CITATIONS_PATH.exists() else {}
            graph = build_graph(metadata, citations)

            st.markdown("### Citation Graph")
            html = render_subgraph(graph, response.retrieved_chunks)
            st.components.v1.html(html, height=500, scrolling=True)
        except Exception as e:
            st.info(f"Graph visualization unavailable: {e}")

    st.caption(f"⏱ Latency: {response.latency_ms:.0f} ms")
