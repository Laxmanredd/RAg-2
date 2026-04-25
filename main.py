"""
CLI entry point.
Usage:  python main.py "What is retrieval augmented generation?"
        python main.py "What is LoRA?" --top-k 3 --phase 1
"""
import argparse
import sys

from config import CHROMA_DIR, CHROMA_COLLECTION, GROQ_API_KEY
from embedding.minilm_embedder import MiniLMEmbedder
from vectorstore.chroma_store import ChromaStore
from retrieval.dense_retriever import DenseRetriever
from generation.groq_client import GroqClient
from pipeline.rag_pipeline import RAGPipeline


def build_pipeline(phase: int = 1) -> RAGPipeline:
    embedder = MiniLMEmbedder()
    store = ChromaStore(persist_dir=CHROMA_DIR, collection_name=CHROMA_COLLECTION)
    retriever = DenseRetriever(embedder=embedder, store=store)
    generator = GroqClient(api_key=GROQ_API_KEY)
    reranker = None

    if phase >= 2:
        from config import CHUNKS_PATH
        from retrieval.hybrid_retriever import HybridRetriever
        from retrieval.reranker import CrossEncoderReranker
        retriever = HybridRetriever(dense=DenseRetriever(embedder, store), chunks_path=CHUNKS_PATH)
        reranker = CrossEncoderReranker()

    if phase >= 3:
        from config import CITATIONS_PATH, METADATA_PATH
        from ingestion.arxiv_loader import load_metadata
        from graph.builder import build_graph
        from retrieval.graph_retriever import GraphRetriever
        import json
        metadata = load_metadata(METADATA_PATH)
        citations = json.loads(CITATIONS_PATH.read_text()) if CITATIONS_PATH.exists() else {}
        graph = build_graph(metadata, citations)
        retriever = GraphRetriever(base_retriever=retriever, graph=graph, store=store)

    confidence_scorer = None
    if phase >= 2:
        from confidence.scoring import ConfidenceScorer
        confidence_scorer = ConfidenceScorer(embedder=embedder)

    return RAGPipeline(
        retriever=retriever,
        generator=generator,
        reranker=reranker,
        confidence_scorer=confidence_scorer,
    )


def main():
    parser = argparse.ArgumentParser(description="arXiv RAG CLI")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--phase", type=int, default=1, choices=[1, 2, 3])
    args = parser.parse_args()

    pipeline = build_pipeline(phase=args.phase)
    response = pipeline.query(args.question, top_k=args.top_k)

    print(f"\n{'='*60}")
    print(f"Q: {response.query}")
    print(f"{'='*60}")
    print(f"\n{response.answer}\n")

    if response.citations:
        print("--- Sources ---")
        for c in response.citations:
            print(f"  [{c.paper_id}] {c.paper_title}")
            print(f"           {c.pdf_url}")

    if response.confidence:
        conf = response.confidence
        print(f"\n--- Confidence ---")
        print(f"  Retrieval: {conf.retrieval:.2f}  Answer: {conf.answer:.2f}  Agreement: {conf.agreement:.2f}")

    print(f"\nLatency: {response.latency_ms:.0f} ms")


if __name__ == "__main__":
    main()
