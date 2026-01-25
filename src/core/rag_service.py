import os
import pickle
import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict, Any, Tuple

import config
from src.core.llm import LLM
from src.core.search import HybridSearch

class RAGService:
    def __init__(self):
        self.search_engine = None
        self.llm = None
        self._initialize_resources()

    def _initialize_resources(self):
        """
        Load ChromaDB, BM25, and LLM.
        """
        # Paths from config
        db_path = str(config.CHROMA_DB_PATH)
        bm25_path = str(config.BM25_INDEX_PATH)

        if not os.path.exists(db_path):
            raise FileNotFoundError(f"Vector DB not found at {db_path}. Run embed_chunks.py first.")
        
        if not os.path.exists(bm25_path):
             raise FileNotFoundError(f"BM25 index not found at {bm25_path}. Run embed_chunks.py first.")

        # Initialize ChromaDB
        client = chromadb.PersistentClient(path=db_path)
        embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config.EMBEDDING_MODEL_NAME
        )
        collection = client.get_or_create_collection(
            name=config.COLLECTION_NAME, 
            embedding_function=embedding_func
        )

        # Load BM25
        with open(bm25_path, "rb") as f:
            bm25_retriever = pickle.load(f)

        # Initialize Engines
        self.search_engine = HybridSearch.get(collection, bm25_retriever)
        self.llm = LLM(model_name=config.LLM_MODEL_NAME)

    def process_query(self, query: str) -> Dict[str, Any]:
        """
        Full RAG pipeline: Search -> Generate -> Return structured result.
        """
        if not self.search_engine or not self.llm:
            raise RuntimeError("RAG Service not initialized.")

        # 1. Retrieve
        docs = self.search_engine(query)
        
        # Prepare context for LLM
        context_list = [
            f"Source: {doc.get('source', 'Unknown')}\nContent: {doc.get('content', '')}" 
            for doc in docs
        ]

        # 2. Generate
        raw_answer = self.llm.generate_answer(query, context_list)

        # 3. Return structured response
        return {
            "query": query,
            "raw_answer": raw_answer,
            "source_documents": docs
        }
