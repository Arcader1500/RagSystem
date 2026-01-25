import os
from pathlib import Path

# Base directory is the directory containing this config file (project root)
BASE_DIR = Path(__file__).parent.absolute()

# Data Directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_CHUNKS_PATH = RAW_DATA_DIR / "processed_chunks.json"

# Vector Store Paths
VECTOR_DB_DIR = PROCESSED_DATA_DIR / "seamanuals"
BM25_INDEX_PATH = VECTOR_DB_DIR / "bm25_retriever.pkl"
CHROMA_DB_PATH = VECTOR_DB_DIR
COLLECTION_NAME = "Sea-Database"

# Model Configuration
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
CROSS_ENCODER_MODEL_NAME = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

LLM_MODEL_NAME = os.getenv("LLM_MODEL", "qwen-3-32b")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", None)
LLM_API_KEY = os.getenv("LLM_API_KEY", None)
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.1))

# Retrieval Parameters
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", 20))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", 10))
RRF_K = int(os.getenv("RRF_K", 60))

# Ingestion Parameters
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 850))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 120))

# App Configuration
PAGE_TITLE = "Maritime RAG Assistant"
PAGE_ICON = "⚓"