import os
import json
import hashlib
import re
import pickle
import logging
import pdfplumber
import pytesseract
from pdf2image import convert_from_path
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
import chromadb
from chromadb.utils import embedding_functions

import config
from src.core.models import Chunk, ChunkMetadata

logger = logging.getLogger(__name__)

class IngestService:
    def __init__(self):
        self.chunk_size = config.CHUNK_SIZE
        self.chunk_overlap = config.CHUNK_OVERLAP
        self.raw_data_dir = config.RAW_DATA_DIR
        self.processed_chunks_path = config.PROCESSED_CHUNKS_PATH
        self.db_path = config.CHROMA_DB_PATH
        self.collection_name = config.COLLECTION_NAME
        self.embedding_model = config.EMBEDDING_MODEL_NAME

        # Initialize Text Splitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )

    def _table_to_markdown(self, table: List[List[str]]) -> str:
        """Converts a parsed table into a Markdown table string."""
        if not table or len(table) < 2: return ""
        clean_table = [[str(cell).replace('\n', ' ').strip() if cell is not None else "" for cell in row] for row in table]
        header = "| " + " | ".join(clean_table[0]) + " |"
        separator = "| " + " | ".join(["---"] * len(clean_table[0])) + " |"
        body_rows = ["| " + " | ".join(row) + " |" for row in clean_table[1:]]
        return f"\n{header}\n{separator}\n" + "\n".join(body_rows) + "\n"

    def _extract_pdf_content_to_documents(self, pdf_path: str) -> List[Document]:
        """Extracts text and tables from PDF using pdfplumber, returning LangChain Documents."""
        extracted_docs = []
        logger.info(f"Extracting content from: {os.path.basename(pdf_path)}")
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    page_content = []
                    tables = page.extract_tables()
                    text = page.extract_text() or ""
                    clean_text = text.strip()
                    
                    # OCR fallback
                    if len(clean_text) < 100:
                        try:
                            images = convert_from_path(pdf_path, first_page=i + 1, last_page=i + 1, dpi=200)
                            if images:
                                clean_text = pytesseract.image_to_string(images[0]).strip()
                        except Exception as ocr_e:
                            logger.warning(f"OCR warning for page {i+1} of {os.path.basename(pdf_path)}: {ocr_e}")

                    if clean_text: 
                        page_content.append(clean_text)
                    
                    if tables:
                        page_content.append("\n\n### Data Tables:\n")
                        for table in tables: 
                            page_content.append(self._table_to_markdown(table))
                    
                    final_content = "\n".join(page_content)
                    final_content = re.sub(r'\n{3,}', '\n\n', final_content)

                    if len(final_content.strip()) > 0:
                        extracted_docs.append(Document(
                            page_content=final_content,
                            metadata={"source": os.path.basename(pdf_path), "page": i + 1}
                        ))
        except Exception as e:
            logger.error(f"Error reading {pdf_path}: {e}")
        return extracted_docs

    def extract_chunks_from_file(self, file_path: str) -> List[Chunk]:
        """
        Extracts chunks from a single PDF file.
        """
        docs = self._extract_pdf_content_to_documents(file_path)
        raw_chunks = self.splitter.split_documents(docs)
        
        processed_chunks = []
        for chunk in raw_chunks:
            hash_id = hashlib.md5(chunk.page_content.encode('utf-8')).hexdigest()
            
            metadata = ChunkMetadata(
                source=chunk.metadata.get("source", "unknown"),
                page=chunk.metadata.get("page", 0)
            )
            
            processed_chunks.append(Chunk(
                id=hash_id,
                content=chunk.page_content,
                metadata=metadata
            ))
        
        return processed_chunks

    def load_existing_chunks(self) -> List[Chunk]:
        if os.path.exists(self.processed_chunks_path):
            try:
                with open(self.processed_chunks_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return [Chunk(**item) for item in data]
            except Exception as e:
                logger.error(f"Error loading existing chunks: {e}")
        return []

    def save_chunks(self, chunks: List[Chunk]):
        data = [chunk.model_dump() for chunk in chunks]
        with open(self.processed_chunks_path, "w", encoding='utf-8') as f:
            json.dump(data, f, indent=2)

    def embed_and_upsert(self, new_chunks: List[Chunk]):
        """
        Embeds chunks and upserts them to ChromaDB.
        """
        if not new_chunks:
            logger.info("No new chunks to embed.")
            return

        client = chromadb.PersistentClient(path=str(self.db_path))
        embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=self.embedding_model
        )
        
        collection = client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=embedding_func
        )
        
        ids = [c.id for c in new_chunks]
        documents = [c.content for c in new_chunks]
        metadatas = [c.metadata.model_dump() for c in new_chunks]
        
        # Batch upsert
        batch_size = 100
        total = len(ids)
        for i in range(0, total, batch_size):
            end = min(i + batch_size, total)
            collection.upsert(
                ids=ids[i:end],
                documents=documents[i:end],
                metadatas=metadatas[i:end]
            )
        logger.info(f"Upserted {total} chunks to ChromaDB.")

    def rebuild_bm25(self, all_chunks: List[Chunk]):
        """
        Rebuilds the BM25 index from all chunks.
        """
        if not all_chunks:
            return

        documents = [
            Document(page_content=c.content, metadata={**c.metadata.model_dump(), "id": c.id})
            for c in all_chunks
        ]
        
        bm25_retriever = BM25Retriever.from_documents(documents)
        bm25_path = os.path.join(self.db_path, "bm25_retriever.pkl")
        
        with open(bm25_path, "wb") as f:
            pickle.dump(bm25_retriever, f)
        logger.info("BM25 index rebuilt.")

    async def process_new_file(self, file_path: str):
        """
        End-to-end processing for a single new file.
        """
        # 1. Extract new chunks
        new_chunks = self.extract_chunks_from_file(file_path)
        if not new_chunks:
            logger.warning("No chunks extracted.")
            return

        # 2. Load existing to check for duplicates and for BM25
        all_chunks = self.load_existing_chunks()
        existing_ids = {c.id for c in all_chunks}
        
        # Filter duplicates
        unique_new_chunks = [c for c in new_chunks if c.id not in existing_ids]
        
        if not unique_new_chunks:
            logger.info("All chunks from this file already exist.")
            return

        # 3. Save updated list
        all_chunks.extend(unique_new_chunks)
        self.save_chunks(all_chunks)

        # 4. Embed and Upsert (only new)
        self.embed_and_upsert(unique_new_chunks)

        # 5. Rebuild BM25 (needs all)
        self.rebuild_bm25(all_chunks)
        
        return len(unique_new_chunks)
