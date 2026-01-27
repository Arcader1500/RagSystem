from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class ChunkMetadata(BaseModel):
    source: str
    page: int
    # Allow extra fields for flexibility
    model_config = {"extra": "allow"}

class Chunk(BaseModel):
    id: str
    content: str
    metadata: ChunkMetadata
    embedding: Optional[List[float]] = None

class SearchResult(Chunk):
    score: float = 0.0
    rank: int = 0
