import os
import logging
from pathlib import Path

# --- Paths ---
# Base directory is the directory containing this config file (project root)
BASE_DIR = Path(__file__).parent.absolute()

# ... (rest of the path logic stays the same)
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_CHUNKS_PATH = RAW_DATA_DIR / "processed_chunks.json"

# Vector Store Paths
VECTOR_DB_DIR = PROCESSED_DATA_DIR / "seamanuals"
BM25_INDEX_PATH = VECTOR_DB_DIR / "bm25_retriever.pkl"
CHROMA_DB_PATH = VECTOR_DB_DIR
COLLECTION_NAME = "Sea-Database"

# --- Logging ---
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

def setup_logging():
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format=LOG_FORMAT,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(BASE_DIR / "logs/app.log")
        ]
    )

# --- Model Configuration ---
# ...

# Model Configuration
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
CROSS_ENCODER_MODEL_NAME = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

LLM_MODEL_NAME = os.getenv("LLM_MODEL", "qwen-3-32b")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", None)
LLM_API_KEY = os.getenv("LLM_API_KEY", None)
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.1))

# Retrieval Parameters
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", 50))
TOP_K_RERANK_CANDIDATES = int(os.getenv("TOP_K_RERANK_CANDIDATES", 25))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", 3))
RRF_K = int(os.getenv("RRF_K", 20))
EXPAND_CONTEXT_CHUNKS = int(os.getenv("EXPAND_CONTEXT_CHUNKS", 2))

# Ingestion Parameters
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

# App Configuration
PAGE_TITLE = "Maritime RAG Assistant"
PAGE_ICON = "⚓"