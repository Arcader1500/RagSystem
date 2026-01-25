import time
import os
import sys
import pickle
import chromadb
from chromadb.utils import embedding_functions

# Add parent directory to path
sys.path.append(os.getcwd())

from utils.search import HybridSearch

def benchmark():
    print("Loading resources...")
    db_path = os.path.join("../seamanuals")
    bm25_path = os.path.join(db_path, "bm25_retriever.pkl")
    
    client = chromadb.PersistentClient(path=db_path)
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-base-en-v1.5")
    collection = client.get_or_create_collection(name="Sea-Database", embedding_function=embedding_func)
    
    with open(bm25_path, "rb") as f:
        bm25_retriever = pickle.load(f)
        
    search_engine = HybridSearch.get(collection, bm25_retriever)
    
    query = "How do I extinguish a fire in the engine room?"
    
    print("Warming up...")
    search_engine(query)
    
    print("Benchmarking...")
    start_time = time.time()
    iterations = 5
    for _ in range(iterations):
        search_engine(query)
    end_time = time.time()
    
    avg_time = (end_time - start_time) / iterations
    print(f"Average Search Time: {avg_time:.4f} seconds")

if __name__ == "__main__":
    benchmark()
