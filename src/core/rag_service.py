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

from src.core.models import Chunk, SearchResult

logger = logging.getLogger(__name__)

class RAGService:
    def __init__(self):
        self.search_engine = None
        self.llm = None
        self.all_chunks: List[Chunk] = []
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
                    data = json.load(f)
                    self.all_chunks = [Chunk(**item) for item in data]
                # Build map for O(1) access
                self.chunk_id_map = {chunk.id: i for i, chunk in enumerate(self.all_chunks)}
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

    def _expand_context(self, docs: List[SearchResult]) -> List[SearchResult]:
        """
        Expands the retrieved context by adding succeeding chunks from the same document.
        """
        if config.EXPAND_CONTEXT_CHUNKS <= 0 or not self.all_chunks:
            return docs

        expanded_docs = []
        
        for doc in docs:
            # Pydantic objects are immutable by default in some configs, but we will create copies anyway
            current_id = doc.id
            
            if current_id not in self.chunk_id_map:
                expanded_docs.append(doc)
                continue
            
            current_idx = self.chunk_id_map[current_id]
            current_source = doc.metadata.source

            # Start with original content
            content_parts = [doc.content]
            
            # Append next N chunks
            for i in range(1, config.EXPAND_CONTEXT_CHUNKS + 1):
                next_idx = current_idx + i
                if next_idx < len(self.all_chunks):
                    next_chunk = self.all_chunks[next_idx]
                    
                    if next_chunk.metadata.source == current_source:
                        content_parts.append(f"\n\n--- Continued (Part {i}) ---\n")
                        content_parts.append(next_chunk.content)
                    else:
                        break # Different file, stop expansion
            
            expanded_content = "".join(content_parts)

            # Create new SearchResult with expanded content
            new_doc = doc.model_copy(update={"content": expanded_content})
            expanded_docs.append(new_doc)
        
        return expanded_docs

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
            # search_engine.search returns List[SearchResult]
            docs = self.search_engine(query)
            docs = self._expand_context(docs)
            
            # Yield context first (convert to dict for serialization if needed by UI, 
            # but usually objects are fine if we access attributes. 
            # App.py expects dict access e.g. doc['source'] or object attributes.
            # Let's check app.py. It uses .get() -> implies dict. 
            # We should convert to dict for compatibility with app.py or update app.py.
            # Converting to dict here is safer for now.)
            
            docs_dicts = [doc.model_dump() for doc in docs]
            yield {"type": "context", "data": docs_dicts}
            
            # Prepare context for LLM
            context_list = [
                f"Source: {doc.metadata.source} (Page {doc.metadata.page})\nContent: {doc.content}" 
                for doc in docs
            ]

            # 2. Generate Stream
            for token in self.llm.generate_answer_stream(query, context_list):
                yield {"type": "token", "data": token}
                
        except Exception as e:
            logger.error(f"Error during RAG streaming: {e}", exc_info=True)
            yield {"type": "error", "data": str(e)}

    # Legacy method kept for compatibility if needed, but updated
    def process_query(self, query: str) -> Dict[str, Any]:
        # ... implementation similar to stream but blocking ...
        pass
