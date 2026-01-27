import os
import sys

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if project_root not in sys.path:
    sys.path.append(project_root)

import config
from src.core.ingest_service import IngestService

def main():
    service = IngestService()
    
    print("--- Embed Chunks to ChromaDB ---")
    
    # 1. Load Processed Chunks
    print(f"Loading chunks from {service.processed_chunks_path}...")
    processed_chunks_data = service.load_existing_chunks()
    
    if not processed_chunks_data:
        print("No chunks found to embed.")
        return

    print(f"Loaded {len(processed_chunks_data)} chunks.")

    # 2. Embed and Upsert
    print("Upserting chunks...")
    service.embed_and_upsert(processed_chunks_data)
    
    # 3. Build BM25
    print("Building BM25 index...")
    service.rebuild_bm25(processed_chunks_data)

    print("\nProcess complete.")

if __name__ == "__main__":
    main()

