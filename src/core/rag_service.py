import os
import pickle
import json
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
        self.all_chunks = []
        self.chunk_id_map = {}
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
        chunks_path = str(config.PROCESSED_CHUNKS_PATH)

        # 1. Validation
        if not os.path.exists(db_path):
            msg = f"Vector DB directory missing: {db_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)
        
        if not os.path.exists(bm25_path):
            msg = f"BM25 index file missing: {bm25_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        if not os.path.exists(chunks_path):
            logger.warning(f"Processed chunks file missing: {chunks_path}. Context expansion will be disabled.")
        else:
            try:
                with open(chunks_path, 'r', encoding='utf-8') as f:
                    self.all_chunks = json.load(f)
                # Build map for O(1) access
                self.chunk_id_map = {chunk['id']: i for i, chunk in enumerate(self.all_chunks)}
                logger.info(f"Loaded {len(self.all_chunks)} chunks for context expansion.")
            except Exception as e:
                logger.error(f"Failed to load processed chunks: {e}")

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

    def _expand_context(self, docs: List[Dict]) -> List[Dict]:
        """
        Expands the retrieved context by adding succeeding chunks from the same document.
        """
        if config.EXPAND_CONTEXT_CHUNKS <= 0 or not self.all_chunks:
            return docs

        expanded_docs = []
        
        for doc in docs:
            # We work on a copy to avoid mutating the original reference if it matters, 
            # though here we are just constructing a list for the LLM.
            # Using the original dict is fine but let's be safe with content modification.
            
            current_id = doc.get('id')
            
            # If we can't find the chunk in our master list, we can't expand it.
            if current_id not in self.chunk_id_map:
                expanded_docs.append(doc)
                continue
            
            current_idx = self.chunk_id_map[current_id]
            current_source = doc.get('metadata', {}).get('source')
            if not current_source:
                 # Fallback to top-level source key if metadata one is missing
                 current_source = doc.get('source')

            # Start with original content
            expanded_content = doc.get('content', '')
            
            # Append next N chunks
            for i in range(1, config.EXPAND_CONTEXT_CHUNKS + 1):
                next_idx = current_idx + i
                if next_idx < len(self.all_chunks):
                    next_chunk = self.all_chunks[next_idx]
                    
                    # Verify it's from the same file
                    next_source = next_chunk.get('metadata', {}).get('source')
                    
                    if next_source == current_source:
                        # Append content
                        expanded_content += f"\n\n--- Continued (Part {i}) ---\n" + next_chunk.get('content', '')
                    else:
                        break # Different file, stop expansion
            
            # Update the doc's content
            doc['content'] = expanded_content
            expanded_docs.append(doc)
        
        return expanded_docs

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
            
            # 1.5 Expand Context
            docs = self._expand_context(docs)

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

    def process_query_stream(self, query: str):
        """
        Generator that yields:
        1. Context chunks (first)
        2. Streamed LLM tokens (subsequent)
        """
        if not self.search_engine or not self.llm:
            raise RuntimeError("RAG Service not initialized properly.")

        logger.info(f"Processing query (stream): {query[:50]}...")
        
        try:
            # 1. Retrieve
            docs = self.search_engine(query)
            docs = self._expand_context(docs)
            
            # Yield context first so the UI can display it immediately
            yield {"type": "context", "data": docs}
            
            # Prepare context for LLM
            context_list = [
                f"Source: {doc.get('source', 'Unknown')} (Page {doc.get('page', '?')})\nContent: {doc.get('content', '')}" 
                for doc in docs
            ]

            # 2. Generate Stream
            for token in self.llm.generate_answer_stream(query, context_list):
                yield {"type": "token", "data": token}
                
        except Exception as e:
            logger.error(f"Error during RAG streaming: {e}", exc_info=True)
            yield {"type": "error", "data": str(e)}
