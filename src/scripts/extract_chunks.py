import os
import sys
import glob

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if project_root not in sys.path:
    sys.path.append(project_root)

import config
from src.core.ingest_service import IngestService

def main():
    service = IngestService()
    
    # Load existing
    processed_chunks_list = service.load_existing_chunks()
    existing_ids = {c["id"] for c in processed_chunks_list}
    print(f"Loaded {len(processed_chunks_list)} existing chunks.")

    # Get PDFs
    pdf_files = glob.glob(os.path.join(config.RAW_DATA_DIR, '*.pdf'))
    print(f"Found {len(pdf_files)} PDF files.")

    total_new = 0

    for pdf_path in pdf_files:
        try:
            file_chunks = service.extract_chunks_from_file(pdf_path)
            
            new_chunks_count = 0
            for chunk in file_chunks:
                if chunk["id"] not in existing_ids:
                    processed_chunks_list.append(chunk)
                    existing_ids.add(chunk["id"])
                    new_chunks_count += 1
            
            print(f"Added {new_chunks_count} new chunks from {os.path.basename(pdf_path)}")
            total_new += new_chunks_count
            
        except Exception as e:
            print(f"Error processing {pdf_path}: {e}")

    # Save
    service.save_chunks(processed_chunks_list)
    print(f"Total processed chunks: {len(processed_chunks_list)} saved.")

if __name__ == "__main__":
    main()