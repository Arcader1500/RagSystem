import os
import pickle
import logging
import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict, Any, Tuple

import config
from src.core.llm import LLM
from src.core.search import HybridSearch

logger = logging.getLogger(__name__)

class RAGService:
    def __init__(self):
        self.search_engine = None
        self.llm = None
        try:
            self._initialize_resources()
        except Exception as e:
            logger.error(f"Failed to initialize RAG components: {e}", exc_info=True)
            raise

    def _initialize_resources(self):
        """
        Load ChromaDB, BM25, and LLM.
        """
        logger.info("Initializing RAG resources...")
        
        db_path = str(config.CHROMA_DB_PATH)
        bm25_path = str(config.BM25_INDEX_PATH)

        # 1. Validation
        if not os.path.exists(db_path):
            msg = f"Vector DB directory missing: {db_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)
        
        if not os.path.exists(bm25_path):
            msg = f"BM25 index file missing: {bm25_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        # 2. Initialize ChromaDB
        try:
            logger.debug(f"Connecting to ChromaDB at {db_path}")
            client = chromadb.PersistentClient(path=db_path)
            embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=config.EMBEDDING_MODEL_NAME
            )
            collection = client.get_or_create_collection(
                name=config.COLLECTION_NAME, 
                embedding_function=embedding_func
            )
            logger.info(f"ChromaDB connection established. Collection size: {collection.count()}")
        except Exception as e:
            logger.error(f"Error connecting to ChromaDB: {e}")
            raise

        # 3. Load BM25
        try:
            logger.debug(f"Loading BM25 index from {bm25_path}")
            with open(bm25_path, "rb") as f:
                bm25_retriever = pickle.load(f)
            logger.info("BM25 index loaded successfully.")
        except Exception as e:
            logger.error(f"Error loading BM25 index: {e}")
            raise

        # 4. Initialize Engines
        self.search_engine = HybridSearch.get(collection, bm25_retriever)
        self.llm = LLM(model_name=config.LLM_MODEL_NAME)
        logger.info("RAGService fully initialized.")

    def process_query(self, query: str) -> Dict[str, Any]:
        """
        Full RAG pipeline: Search -> Generate -> Return structured result.
        """
        if not self.search_engine or not self.llm:
            raise RuntimeError("RAG Service not initialized properly.")

        logger.info(f"Processing query: {query[:50]}...")
        
        try:
            # 1. Retrieve
            logger.debug("Retrieving context chunks...")
            docs = self.search_engine(query)
            logger.debug(f"Retrieved {len(docs)} documents.")
            
            # Prepare context for LLM
            context_list = [
                f"Source: {doc.get('source', 'Unknown')}\nContent: {doc.get('content', '')}" 
                for doc in docs
            ]

            # 2. Generate
            logger.debug("Generating answer from LLM...")
            raw_answer = self.llm.generate_answer(query, context_list)
            
            if "Error during inference" in raw_answer:
                logger.error(f"LLM Inference Error: {raw_answer}")
            else:
                logger.info("Answer generated successfully.")

            return {
                "query": query,
                "raw_answer": raw_answer,
                "source_documents": docs
            }
        except Exception as e:
            logger.error(f"Error during RAG processing: {e}", exc_info=True)
            raise
