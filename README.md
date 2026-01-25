# ⚓ Maritime Regulations RAG Pipeline

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-important.svg)](https://www.trychroma.com/)
[![LangChain](https://img.shields.io/badge/LangChain-Framework-orange.svg)](https://www.langchain.com/)

> **A specialized Retrieval-Augmented Generation (RAG) system designed to navigate complex maritime documentation, ensuring accurate answers from STCW guides, training manuals, and boat operation handbooks.**

---

## 📖 Overview

This project implements a robust **Hybrid RAG** pipeline capable of digesting technical PDF manuals—handling text, complex tables, and even scanned pages via OCR. It uses a sophisticated retrieval strategy combining dense vector search with sparse keyword search (BM25), followed by Reciprocal Rank Fusion (RRF) and Cross-Encoder re-ranking to deliver high-precision context to the LLM.

### 🚀 Key Features

*   **📄 Advanced Ingestion Pipeline:**
    *   **Hybrid Extraction:** Utilizes `pdfplumber` for text/tables and `pytesseract`/`pdf2image` for OCR fallback on scanned pages.
    *   **Table parsing:** Converts extracted tables into Markdown format for optimal LLM interpretation.
    *   **Smart Chunking:** Uses `RecursiveCharacterTextSplitter` to maintain semantic context.
*   **🔍 State-of-the-Art Retrieval:**
    *   **Hybrid Search:** Combines **Semantic Search** (ChromaDB with `BAAI/bge-base-en-v1.5`) and **Keyword Search** (BM25).
    *   **Reciprocal Rank Fusion (RRF):** Merges results from both search streams fairly.
    *   **Cross-Encoder Re-ranking:** Uses `ms-marco-MiniLM-L-6-v2` to score the top candidates, ensuring the most relevant chunks are presented to the LLM.
*   **🧠 Intelligent Interface:**
    *   **Streamlit Chat UI:** Clean, interactive interface with history.
    *   **Reasoning Display:** Visualizes the LLM's "thought process" (if supported by the model).
    *   **Source Citations:** Transparently shows which document and page the answer was derived from.

---

## 🛠️ Architecture

```mermaid
graph TD
    subgraph "Ingestion Pipeline"
        PDF[PDF Documents] --> |pdfplumber/OCR| Extractor[Text & Table Extraction]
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
        Rerank --> TopK[Top-K Context]
        TopK --> LLM[LLM Generation]
        LLM --> Answer(Final Answer)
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
│   ├── core/                   #    - RAG logic (Search, LLM, Service)
│   └── scripts/                #    - Data processing & Evaluation scripts
├── requirements/               # 📦 Dependency management
│   ├── base.txt                #    - Core app requirements
│   └── ingest.txt              #    - Data processing requirements
└── streamlit_launcher.py       # 🏃 Launcher for the Chainlit app
```

### 3. Docker Deployment

If you prefer using Docker to isolate dependencies:

1.  **Build the Image:**
    ```bash
    docker build -t maritime-rag .
    ```
2.  **Run the Container:**
    ```bash
    docker run -p 8000:8000 -v "%cd%/data:/app/data" maritime-rag
    ```
    *   `-p 8000:8000`: Maps port 8000 inside the container to port 8000 on your machine.
    *   `-v ...`: Mounts your local `data` directory so the database persists.

3.  **Access the App:**
    Open your browser to `http://localhost:8000` (not 0.0.0.0).

---

## 🏃 Usage

### 1. Installation

```bash
pip install -r requirements/ingest.txt
```

### 2. Usage

#### Phase 1: Data Ingestion
1. Place PDFs in `data/raw/`.
2. Run extraction: `python src/scripts/extract_chunks.py`
3. Run embedding: `python src/scripts/embed_chunks.py`

#### Phase 2: Launch Assistant
```bash
python streamlit_launcher.py
```
*(Note: Despite the filename, this now launches the Chainlit UI on http://localhost:8000)*

The application will open in your browser at `http://localhost:8501`. You can now ask questions like:
*   *"What are the immediate actions for a man overboard?"*
*   *"Explain the STCW requirements for watchkeeping."*

### 🧪 Evaluation (Optional)

This project includes tools to evaluate the RAG pipeline using synthetic data.

1.  **Generate Test Data:** Create a set of \"Gold Standard\" questions and answers based on your documents.
    ```bash
    python src/scripts/generate_qa_dataset.py
    ```
2.  **Run Evaluation:** (Requires configuring Ragas)
    ```bash
    python src/scripts/generate_ragas_answers.py
    ```

## 🧩 Tech Stack

*   **Orchestration:** [LangChain](https://www.langchain.com/)
*   **Interface:** [Streamlit](https://streamlit.io/)
*   **Vector Database:** [ChromaDB](https://www.trychroma.com/)
*   **Embeddings:** `BAAI/bge-base-en-v1.5`
*   **Re-ranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
*   **PDF Processing:** `pdfplumber`, `pdf2image`, `pytesseract`
*   **LLM Integration:** OpenAI Client (Compatible with GPT-4, Claude, Ollama, etc.)

---

## 🤝 Contributing

Contributions are welcome! Please ensure you update the test notebooks (`Pipeline.ipynb`) when modifying the core search logic.

1.  Fork the Project
2.  Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3.  Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4.  Push to the Branch (`git push origin feature/AmazingFeature`)
5.  Open a Pull Request
