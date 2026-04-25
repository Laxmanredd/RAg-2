"""
First-time setup script. Run once after cloning:
    python setup.py

What it does:
  1. Creates all required data/ subdirectories
  2. Downloads the embedding model — tries HuggingFace Hub first,
     falls back to ModelScope if HF is blocked (e.g. corporate networks)
  3. Verifies the model loads and produces correct output
"""
import sys
import math
import struct
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).parent


# ── Step 1: Create directory structure ───────────────────────────────────────

DIRS = [
    "data/pdfs",
    "data/models",
    "data/chroma_db",
    "logs",
]

def create_dirs():
    log.info("Creating data directories...")
    for d in DIRS:
        Path(ROOT / d).mkdir(parents=True, exist_ok=True)
    log.info("  Done.")


# ── Step 2: Download embedding model ─────────────────────────────────────────

MODEL_NAME  = "all-MiniLM-L6-v2"
MODEL_DIR   = ROOT / "data" / "models" / MODEL_NAME
MODEL_BIN   = MODEL_DIR / "pytorch_model.bin"
EXPECTED_MB = 86.0   # approximate

HUBS = [
    # (label, base_url)
    ("HuggingFace",  "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main"),
    ("HF Mirror",    "https://hf-mirror.com/sentence-transformers/all-MiniLM-L6-v2/resolve/main"),
    ("ModelScope",   "https://modelscope.cn/models/sentence-transformers/all-MiniLM-L6-v2/resolve/master"),
]

MODEL_FILES = [
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.txt",
    "special_tokens_map.json",
    "sentence_bert_config.json",
    "modules.json",
    "pytorch_model.bin",
    "1_Pooling/config.json",
]


def _probe(base_url: str, timeout: int = 8) -> bool:
    """Check if we can reach a hub by fetching config.json HEAD."""
    import urllib.request, urllib.error
    try:
        req = urllib.request.Request(
            f"{base_url}/config.json", method="HEAD",
            headers={"User-Agent": "python-urllib/setup.py"},
        )
        urllib.request.urlopen(req, timeout=timeout)
        return True
    except Exception:
        return False


def _download_file(url: str, dest: Path, label: str) -> bool:
    import urllib.request, urllib.error
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        log.info(f"    already exists: {dest.name}")
        return True
    log.info(f"    {dest.name} ...", )
    try:
        def reporthook(count, block, total):
            if total > 0:
                pct = min(100, count * block * 100 // total)
                print(f"\r      {pct}%", end="", flush=True)
        urllib.request.urlretrieve(url, dest, reporthook)
        print()
        return True
    except Exception as e:
        log.warning(f"    FAILED ({e})")
        if dest.exists():
            dest.unlink()
        return False


def download_model() -> bool:
    if MODEL_BIN.exists() and MODEL_BIN.stat().st_size > EXPECTED_MB * 0.9 * 1024 * 1024:
        log.info(f"Embedding model already present ({MODEL_BIN.stat().st_size // 1024 // 1024} MB).")
        return True

    log.info(f"Downloading embedding model: {MODEL_NAME}")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "1_Pooling").mkdir(exist_ok=True)

    # Pick the first reachable hub
    chosen_base = None
    for label, base in HUBS:
        log.info(f"  Probing {label} ({base[:40]}...)...")
        if _probe(base):
            log.info(f"  → Using {label}")
            chosen_base = base
            break
        else:
            log.info(f"  → Unreachable, trying next...")

    if not chosen_base:
        log.error("No model hub reachable. Check your internet connection.")
        return False

    # Download each file
    ok = True
    for fname in MODEL_FILES:
        url  = f"{chosen_base}/{fname}"
        dest = MODEL_DIR / fname
        if not _download_file(url, dest, chosen_base):
            # Single-file failure: try next hub
            for label2, base2 in HUBS:
                if base2 == chosen_base:
                    continue
                log.info(f"  Retrying {fname} from {label2}...")
                if _download_file(f"{base2}/{fname}", dest, label2):
                    break
            else:
                log.error(f"  Could not download {fname} from any hub.")
                ok = False

    return ok


# ── Step 3: Verify model loads ────────────────────────────────────────────────

def verify_model() -> bool:
    log.info("Verifying model loads correctly...")
    try:
        # Tell config to use local path
        import config  # noqa — sets EMBEDDING_MODEL
        from embedding.minilm_embedder import MiniLMEmbedder
        embedder = MiniLMEmbedder()
        emb = embedder.embed_query("setup verification test")
        assert len(emb) == 384, f"Expected 384 dims, got {len(emb)}"
        norm = math.sqrt(sum(x**2 for x in emb))
        assert abs(norm - 1.0) < 1e-3, f"Embedding not normalized (norm={norm:.4f})"
        log.info(f"  Model OK — dim=384, L2 norm={norm:.6f}")
        return True
    except Exception as e:
        log.error(f"  Model verification failed: {e}")
        return False


# ── Step 4: Check .env ────────────────────────────────────────────────────────

def check_env() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        log.warning(".env not found — creating template")
        env_path.write_text("GROQ_API_KEY=your_key_here\n")
    else:
        content = env_path.read_text()
        if "your_key_here" in content:
            log.warning(".env exists but GROQ_API_KEY is still a placeholder.")
            log.warning("  → Get a free key at https://console.groq.com and set it in .env")
        else:
            log.info(".env OK — GROQ_API_KEY is set.")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  arXiv RAG — First-time Setup")
    print("=" * 55)

    create_dirs()
    ok = download_model()
    if not ok:
        log.error("Model download failed. Fix the error above and re-run.")
        sys.exit(1)

    ok = verify_model()
    if not ok:
        log.error("Model verification failed. Re-run setup.py after fixing the error.")
        sys.exit(1)

    check_env()

    print()
    print("=" * 55)
    print("  Setup complete!")
    print()
    print("  Next steps:")
    print("  1. Set your GROQ_API_KEY in .env")
    print("  2. python -m ingestion.ingest --max-papers 50")
    print("  3. python main.py 'What is RAG?'")
    print("  4. streamlit run app.py")
    print("=" * 55)
