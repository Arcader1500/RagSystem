## 2024-05-22 - [Optimizing RAG Re-ranking Pipeline]
**Learning:** The Cross-Encoder re-ranking step in RAG pipelines is computationally expensive (O(N) BERT inference).
**Action:** Limiting the number of candidates passed from the retrieval stage (RRF) to the re-ranking stage significantly reduces latency without severely impacting quality, as the RRF step already provides a good initial ranking.
