import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# === Paths ===
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
METADATA_PATH = DATA_DIR / "metadata.json"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
CITATIONS_PATH = DATA_DIR / "citations.json"
CHROMA_DIR = DATA_DIR / "chroma_db"
CHROMA_COLLECTION = "arxiv_papers"

# === arXiv ingestion ===
ARXIV_QUERY = "cat:cs.CL AND (large language models OR retrieval augmented generation OR RAG)"
MAX_PAPERS = 500
ARXIV_DOWNLOAD_DELAY = 3.0

# === Chunking ===
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

# === Embeddings ===
# Use local model path if available (corporate networks may block HuggingFace Hub)
_local_model = DATA_DIR / "models" / "all-MiniLM-L6-v2"
EMBEDDING_MODEL = str(_local_model) if _local_model.exists() else "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
EMBEDDING_BATCH_SIZE = 64
EMBEDDING_DEVICE = "cpu"

# === Retrieval ===
DEFAULT_TOP_K = 5
HYBRID_RETRIEVE_K = 20
RRF_K = 60
DENSE_WEIGHT = 0.5

# === Reranker (Phase 2) ===
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# === Generation ===
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL_DEV = "llama-3.1-8b-instant"
GROQ_MODEL_PROD = "llama-3.3-70b-versatile"
GROQ_MODEL = GROQ_MODEL_DEV
GROQ_TEMPERATURE = 0.1
GROQ_MAX_TOKENS = 1024

# === Eval ===
EVAL_TEST_SET_PATH = ROOT_DIR / "eval" / "test_set.json"
EVAL_K_VALUES = [1, 3, 5, 10]

# === Logging ===
LOG_DIR = ROOT_DIR / "logs"
QUERY_LOG = LOG_DIR / "queries.jsonl"
