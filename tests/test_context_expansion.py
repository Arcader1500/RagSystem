import sys
import os
import logging

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

import config
# Mock config for testing if needed, but we can use real one since we updated it.

from src.core.rag_service import RAGService

# Setup logging
logging.basicConfig(level=logging.INFO)

def test_expansion():
    print("Initializing RAG Service...")
    try:
        service = RAGService()
    except Exception as e:
        print(f"Failed to init: {e}")
        return

    print("Service Initialized.")
    print(f"Total chunks loaded: {len(service.all_chunks)}")
    
    if not service.all_chunks:
        print("No chunks loaded. Skipping expansion test.")
        return

    # Mock a search result using the first chunk in the list
    first_chunk = service.all_chunks[0]
    first_id = first_chunk['id']
    first_source = first_chunk['metadata']['source']
    
    print(f"\nTesting expansion on chunk ID: {first_id} (Source: {first_source})")
    
    # Create a mock doc object like Search would return
    mock_docs = [{
        'id': first_id,
        'content': first_chunk['content'],
        'metadata': first_chunk['metadata'],
        'source': first_source
    }]

    print(f"Original Content Length: {len(mock_docs[0]['content'])}")
    
    # Run expansion
    expanded_docs = service._expand_context(mock_docs)
    
    print(f"Expanded Content Length: {len(expanded_docs[0]['content'])}")
    
    if len(expanded_docs[0]['content']) > len(first_chunk['content']):
        print("SUCCESS: Content was expanded.")
        print("--- Expanded Content Preview ---")
        print(expanded_docs[0]['content'][:500] + "...")
        print("... (end of preview)")
    else:
        print("FAILURE: Content was NOT expanded (maybe it was the last chunk of the file?)")

if __name__ == "__main__":
    test_expansion()
