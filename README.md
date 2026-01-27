# ⚓ Maritime Regulations RAG Pipeline

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Chainlit](https://img.shields.io/badge/Chainlit-App-FCA5A5.svg)](https://chainlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-important.svg)](https://www.trychroma.com/)
[![LangChain](https://img.shields.io/badge/LangChain-Framework-orange.svg)](https://www.langchain.com/)

> **A specialized Retrieval-Augmented Generation (RAG) system designed to navigate complex maritime documentation, ensuring accurate answers from STCW guides, training manuals, and boat operation handbooks.**

---

## 📖 Overview

This project implements a robust **Hybrid RAG** pipeline capable of digesting technical PDF manuals—handling text, complex tables, and even scanned pages via OCR. It uses a sophisticated retrieval strategy combining dense vector search with sparse keyword search (BM25), followed by Reciprocal Rank Fusion (RRF) and Cross-Encoder re-ranking to deliver high-precision context to the LLM.

### 🚀 Key Features

*   **📄 Advanced Ingestion Pipeline:**
    *   **Drag-and-Drop Upload:** Upload new PDFs directly via the UI (Settings menu).
    *   **Hybrid Extraction:** Utilizes `pdfplumber` for text/tables and `pytesseract`/`pdf2image` for OCR fallback on scanned pages.
    *   **Table parsing:** Converts extracted tables into Markdown format for optimal LLM interpretation.
    *   **Smart Chunking:** Uses `RecursiveCharacterTextSplitter` to maintain semantic context.
*   **🔍 State-of-the-Art Retrieval:**
    *   **Hybrid Search:** Combines **Semantic Search** (ChromaDB with `BAAI/bge-base-en-v1.5`) and **Keyword Search** (BM25).
    *   **Context Expansion:** Automatically retrieves succeeding chunks to capture full procedures.
    *   **Reciprocal Rank Fusion (RRF):** Merges results from both search streams fairly.
    *   **Lazy Loading:** Optimizes startup time by loading heavy re-rankers only on first use.
    *   **Cross-Encoder Re-ranking:** Uses `ms-marco-MiniLM-L-6-v2` to score the top candidates, ensuring the most relevant chunks are presented to the LLM.
*   **🧠 Intelligent Interface:**
    *   **Streaming UI:** Real-time token generation for instant feedback.
    *   **Reasoning Steps:** Visualizes the model's internal "thinking" process (if supported) separately from the final answer.
    *   **Transparent Context:** View exactly which document chunks were used to generate the answer.

---

## 🛠️ Architecture

```mermaid
graph TD
    subgraph "Ingestion Pipeline"
        PDF[PDF Documents] --> |UI Upload/Script| IngestService
        IngestService --> |pdfplumber/OCR| Extractor[Text & Table Extraction]
        Extractor --> Chunks[Text Chunks]
        Chunks --> Embed[Embedding Model<br/>BAAI/bge-base]
        Chunks --> BM25_Idx[BM25 Index]
        Embed --> VectorDB[(ChromaDB)]
    end

    subgraph "Query Pipeline"
        User(User Question) --> Hybrid[Hybrid Search]
        Hybrid --> |Query| VectorDB
        Hybrid --> |Query| BM25_Idx
        VectorDB --> |Results| RRF[Reciprocal Rank Fusion]
        BM25_Idx --> |Results| RRF
        RRF --> Candidates[Top Candidates]
        Candidates --> Rerank[Cross-Encoder<br/>ms-marco-MiniLM]
        Rerank --> Expand[Context Expansion]
        Expand --> TopK[Top-K Context]
        TopK --> LLM[LLM Generation]
        LLM --> |Stream| Reasoning[Reasoning Step]
        LLM --> |Stream| Answer(Final Answer)
    end
```

---

## 🛠️ Project Structure

```text
D:\Code\RAG\
├── config.py                   # ⚙️ Centralized configuration and constants
├── data/                       # 📁 Data storage
│   ├── raw/                    #    - Input PDF manuals
│   └── processed/              #    - Persisted ChromaDB and BM25 index
├── src/                        # 🚀 Source code
│   ├── app.py                  #    - Chainlit application entry point
│   ├── core/                   #    - RAG logic (Search, LLM, Service, Ingest)
│   └── scripts/                #    - Data processing & Evaluation scripts
├── requirements/               # 📦 Dependency management
│   ├── base.txt                #    - Core app requirements
│   └── ingest.txt              #    - Data processing requirements
└── chainlit_launcher.py        # 🏃 Launcher for the Chainlit app
```

---

## 🏃 Usage

### 1. Installation

Ensure you have Python 3.10+ installed.

```bash
# Install dependencies
pip install -r requirements/ingest.txt
```

### 2. Configuration

Create a `.env` file or set environment variables for your LLM provider (defaults to OpenAI-compatible API):

```env
LLM_MODEL=qwen-3-32b
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=dummy
```

Adjust retrieval settings in `config.py` or via env vars:
*   `TOP_K_RETRIEVAL`: Number of initial candidates (Default: 50)
*   `TOP_K_RERANK`: Final number of chunks passed to LLM (Default: 5)
*   `EXPAND_CONTEXT_CHUNKS`: Number of succeeding chunks to append (Default: 1)

### 3. Running the App

Start the Chainlit server:

```bash
chainlit run src/app.py -w
```
*The `-w` flag enables auto-reload during development.*

The application will open in your browser at `http://localhost:8000`.

### 4. Adding Documents

**Option A: Via UI (Recommended)**
1.  Open the app.
2.  Click the **"Upload PDF"** button (Action) in the chat welcome message.
3.  Drag and drop your PDF file. The system will automatically process and index it.

**Option B: Batch Ingestion (CLI)**
1.  Place PDFs in `data/raw/`.
2.  Run extraction: `python src/scripts/extract_chunks.py`
3.  Run embedding: `python src/scripts/embed_chunks.py`

### 🧪 Evaluation (Optional)

This project includes tools to evaluate the RAG pipeline using synthetic data.

1.  **Generate Test Data:** Create a set of "Gold Standard" questions and answers based on your documents.
    ```bash
    python src/scripts/generate_qa_dataset.py
    ```
2.  **Run Evaluation:** (Requires configuring Ragas)
    ```bash
    python src/scripts/generate_ragas_answers.py
    ```

## 🧩 Tech Stack

*   **Orchestration:** [Chainlit](https://chainlit.io/) (UI & Streaming)
*   **Vector Database:** [ChromaDB](https://www.trychroma.com/)
*   **Embeddings:** `BAAI/bge-base-en-v1.5`
*   **Re-ranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
*   **PDF Processing:** `pdfplumber`, `pdf2image`, `pytesseract`
*   **LLM Integration:** OpenAI Client (Compatible with vLLM, Ollama, etc.)

---

## 🤝 Contributing

Contributions are welcome! Please ensure you update the test notebooks (`Pipeline.ipynb`) when modifying the core search logic.

1.  Fork the Project
2.  Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3.  Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4.  Push to the Branch (`git push origin feature/AmazingFeature`)
5.  Open a Pull Request