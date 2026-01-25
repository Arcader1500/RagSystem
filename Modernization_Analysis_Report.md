# Project Modernization Analysis Report

## 1. Project Structure & Organization

### Current State
The project follows a flat structure with a mix of source code (`app.py`), scripts (`scripts/`), data (`rag_data/`), and persisted databases (`seamanuals/`) in the root or immediate subdirectories.
- `app.py` serves as both the entry point and the main logic container for the UI.
- `utils/` contains core logic but `app.py` modifies `sys.path` to import from it.

### Issues
- **Polluted Root:** The root directory is cluttered with application code, data folders, and configuration files.
- **Import Hacks:** `app.py` uses `sys.path.append(...)` to resolve imports, which is fragile and indicates improper package structure.
- **Data Mixing:** Code and large binary data (vector stores, PDFs) are intermingled at the top level.

### Recommendations
1.  **Adopt `src` Layout:** Move all application source code into a `src/` directory.
2.  **Standardize Data Paths:** Create a `data/` directory with subdirectories `raw/` (for PDFs) and `processed/` (for vector DBs).
3.  **Make `utils` a Package:** Ensure `utils` is properly treated as a package to avoid `sys.path` hacks.

**Proposed Structure:**
```text
project_root/
├── data/
│   ├── raw/ (was rag_data)
│   └── processed/ (was seamanuals)
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── core/
│   │   ├── search.py
│   │   └── llm.py (was llmclass.py)
│   └── scripts/ (moved from root scripts/)
├── tests/
├── config.py
└── pyproject.toml
```

**Priority:** Medium

---

## 2. Code Quality & Maintainability

### Current State
- **`app.py`**: Handles UI, business logic, regex parsing, and resource loading.
- **`utils/llmclass.py`**: Hardcoded prompts inside the class.
- **`utils/search.py`**: Contains a potentially legacy `Search` class alongside the used `HybridSearch` class.

### Issues
- **God Class/File:** `app.py` does too much. UI rendering should be separated from "backend" logic (loading resources, processing queries).
- **Hardcoded Prompts:** Prompts are buried in Python code, making them hard to iterate on without code changes.
- **Dead Code:** The `Search` class in `utils/search.py` appears unused by the main application (which uses `HybridSearch`).

### Recommendations
1.  **Extract Prompts:** Move prompt templates to a dedicated `prompts.yaml` or a `prompts.py` module.
2.  **Clean Up `utils/search.py`:** Remove the unused `Search` class or mark it deprecated.
3.  **Separate Logic:** Create a `Service` layer in `src/core/rag_service.py` that handles the coordination between Search and LLM, keeping `app.py` strictly for UI rendering.

**Priority:** High

---

## 3. Configuration & Constants

### Current State
Configuration is scattered across multiple files:
- **`app.py`**: Hardcoded paths (`seamanuals`, `rag_data`).
- **`utils/llmclass.py`**: Hardcoded model defaults (`gpt-5-nano:free`, `temperature=0.1`).
- **`utils/search.py`**: Hardcoded model names (`cross-encoder/ms-marco-MiniLM-L-6-v2`).

### Issues
- **Fragility:** Changing a model name or data path requires editing multiple source files.
- **Environment Handling:** `.env` is loaded but often ignored in favor of hardcoded defaults in function signatures.

### Recommendations
1.  **Centralized Config:** Create `config.py` using `pydantic-settings` or simple constants to manage all paths and model names.
2.  **Externalize Parameters:** Move model names, temperatures, and chunking parameters to environment variables or a `config.yaml`.

**Example (`config.py`):**
```python
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
VECTOR_DB_PATH = DATA_DIR / "processed" / "seamanuals"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-3-32b")
```

**Priority:** High

---

## 4. Dependencies & Imports

### Current State
- **`requirements.txt`**: Contains a mix of heavy ML libraries (`torch`, `transformers`) and utility libs (`pdfplumber`).
- **OCR Dependencies**: Requires system-level installs (Poppler, Tesseract) which are only documented in README.

### Issues
- **Bloated Environment:** Installing `requirements.txt` installs a massive amount of dependencies, potentially unnecessary for just running the Streamlit app (if the ingestion is done separately).
- **Hidden System Deps:** Users might fail to run the app if they miss the system-level OCR tools.

### Recommendations
1.  **Split Requirements:** Create `requirements/base.txt` (app runtime) and `requirements/ingest.txt` (heavy data processing/OCR).
2.  **Dependency Manager:** Consider using `poetry` or `uv` to lock dependencies and separate dev/prod groups.
3.  **Containerization:** Add a `Dockerfile` to encapsulate the system dependencies (Poppler, Tesseract).

**Priority:** Medium

---

## 5. Error Handling & Logging

### Current State
- **`print` Debugging:** Scripts rely on `print()` for status updates.
- **Basic Exception Handling:** `app.py` has a broad `try-except` block that stops execution on resource load failure.

### Issues
- **Observability:** In production (or even local debugging), `print` statements are hard to filter and format.
- **Silent Failures:** Some OCR failures in `scripts/extract_chunks.py` print a warning but might leave data in an inconsistent state.

### Recommendations
1.  **Structured Logging:** Replace `print` with Python's `logging` module. Configure a logger in `config.py`.
2.  **Graceful Degradation:** In `app.py`, if the vector DB is missing, guide the user to run the ingestion script instead of just showing a generic error.

**Example:**
```python
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Usage
logger.info("Loading vector database...")
```

**Priority:** Medium

---

## 6. Testing & Quality Assurance

### Current State
- **No Tests:** There are no visible unit or integration tests.
- **Manual Verification:** The project relies on `scripts/benchmark_search.py` for manual performance validation.

### Issues
- **Regressions:** Refactoring core logic (`utils/search.py`) is risky without tests ensuring retrieval quality remains high.
- **Logic Validation:** Complex logic like `Reciprocal Rank Fusion` in `utils/search.py` is unchecked.

### Recommendations
1.  **Add `pytest`:** Create a `tests/` directory.
2.  **Unit Tests:** Write tests for `HybridSearch._reciprocal_rank_fusion` with dummy data to verify ranking logic.
3.  **Integration Tests:** Create a small "smoke test" subset of data to ensure the full pipeline (Ingest -> Search) works in CI.

**Priority:** Critical (for long-term maintenance)

---

## 7. Modern Practices

### Current State
- **Sync Code:** The codebase is synchronous.
- **Type Hinting:** Used in some places (`List`, `Dict`) but not strictly enforced.

### Issues
- **Performance:** While Streamlit is sync, the underlying LLM calls block the main thread.
- **Type Safety:** Inconsistent typing makes refactoring harder.

### Recommendations
1.  **Async Support:** If moving away from Streamlit or adding a FastAPI backend, switch LLM/Search methods to `async def`.
2.  **Pydantic Models:** Replace raw dictionaries (for chunks/documents) with `Pydantic` models for better data validation and schema definition.

**Example:**
```python
from pydantic import BaseModel

class Chunk(BaseModel):
    id: str
    content: str
    metadata: dict
    rank: int | None = None
```

**Priority:** Low (unless scaling)

---

## 8. Documentation

### Current State
- **README:** Excellent high-level overview and architecture diagram.
- **Code Comments:** Present but variable in quality.

### Issues
- **API Docs:** No docstrings for public methods in `HybridSearch` or `LLM` describing inputs/outputs clearly.

### Recommendations
1.  **Docstrings:** Add Google-style docstrings to all public classes and methods.
2.  **Type Hints:** Ensure 100% type hint coverage for exported functions.

**Priority:** Low
