from sentence_transformers import CrossEncoder
from typing import List, Dict, Any, Union
import hashlib
import logging

# Type Aliases for clarity
Metadata = Dict[str, Any]
SearchResultItem = List[Union[str, Metadata]]


import config

logger = logging.getLogger(__name__)

class HybridSearch:
    def __init__(self, vector_collection, bm25_retriever,
                 cross_encoder_model: str = config.CROSS_ENCODER_MODEL_NAME):
        self.collection = vector_collection
        self.bm25 = bm25_retriever
        self.bm25.k = config.TOP_K_RETRIEVAL
        self.cross_encoder_model_name = cross_encoder_model
        self._encoder = None

    @property
    def encoder(self):
        if self._encoder is None:
            logger.info(f"Lazy loading CrossEncoder model: {self.cross_encoder_model_name}...")
            self._encoder = CrossEncoder(self.cross_encoder_model_name)
            logger.info("CrossEncoder loaded.")
        return self._encoder

    def _reciprocal_rank_fusion(self, vector_hits: List[SearchResultItem], bm25_hits: List[SearchResultItem],
                                k: int = config.RRF_K) -> List[Dict]:
        """
        Since IDs are now hashes of the content, identical content from
        different search methods will naturally have the same key here.
        """
        fused_scores = {}
        doc_info_map = {}

        for results_list in [vector_hits, bm25_hits]:
            for rank, item in enumerate(results_list):
                doc_id, content, metadata = item[0], item[1], item[2]

                # If the same hash appears in both searches, the RRF scores sum up
                if doc_id not in fused_scores:
                    fused_scores[doc_id] = 0.0
                    doc_info_map[doc_id] = {"content": content, "metadata": metadata}

                fused_scores[doc_id] += 1 / (k + (rank + 1))

        # Sort by fused score
        reranked_ids = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        return [{"id": d_id, "score": sc, **doc_info_map[d_id]} for d_id, sc in reranked_ids]

    def search(self, query: str, top_k: int = config.TOP_K_RERANK) -> List[Dict]:
        # 1. Vector Search (Dense) - Returns top_k_retrieval
        vec_res = self.collection.query(query_texts=[query], n_results=config.TOP_K_RETRIEVAL)
        vector_hits = [
            [i, d, m] for i, d, m in zip(vec_res['ids'][0], vec_res['documents'][0], vec_res['metadatas'][0])
        ]

        # 2. BM25 Search (Sparse) - Returns top 20
        # LangChain's BM25Retriever.invoke returns Document objects
        bm25_docs = self.bm25.invoke(query)
        bm25_hits = [
            [doc.metadata.get('id'), doc.page_content, doc.metadata] for doc in bm25_docs
        ]

        # 3. Reciprocal Rank Fusion
        # This merges the two lists. If a hash exists in both, it climbs to the top.
        fused_results = self._reciprocal_rank_fusion(vector_hits, bm25_hits)

        if not fused_results:
            return []

        # Optimization: Limit the number of candidates sent to the expensive Cross-Encoder
        # We take the top N from the RRF step, which is a good approximation.
        fused_results = fused_results[:config.TOP_K_RERANK_CANDIDATES]

        # 4. Cross-Encoding (Re-ranking)
        # We only re-rank the fused candidates (usually ~20-30 unique chunks)
        pairs = [[query, res['content']] for res in fused_results]
        ce_scores = self.encoder.predict(pairs)

        for i, res in enumerate(fused_results):
            res['ce_score'] = float(ce_scores[i])

        # Final sort based on the Cross-Encoder's "deep" understanding
        final_ranked = sorted(fused_results, key=lambda x: x['ce_score'], reverse=True)

        # 5. Final Formatting
        retrieved = []
        for rank, item in enumerate(final_ranked[:top_k]):
            retrieved.append({
                "rank": rank + 1,
                "id": item['id'],
                "relevance_score": item['ce_score'],
                "source": item['metadata'].get('source'),
                "page": item['metadata'].get('page'),
                "content": item['content']
            })

        return retrieved

    @classmethod
    def get(cls, collection, retriever):
        """Helper to create instance and return the search method directly."""
        instance = cls(collection, retriever)
        return instance.search