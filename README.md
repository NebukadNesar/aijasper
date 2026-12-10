# AIJasper — Local Java RAG Assistant

Local, privacy-first Retrieval-Augmented Generation (RAG) service built with **Java 25**, **Spring Boot 4.2**, **ONNX Runtime** (`sentence-transformers/all-MiniLM-L6-v2`), **Qdrant** vector database, and **Ollama** (`qwen3:8b`).

---

## Features

- **Document Ingestion & Chunking:** Extracts text from PDF and DOCX files with configurable chunking and overlap, skipping redundant re-indexing unless `reindex=true`.
- **Local ONNX Embeddings:** Generates 384-dimensional normalized vectors locally using `all-MiniLM-L6-v2` and WordPiece tokenization (`vocab.txt`).
- **Qdrant Vector Storage:** Stores and queries document chunk vectors and metadata (`aijasper` collection, `Dot` distance) via Qdrant's HTTP API (`6333`).
- **Smart Intent Routing & General AI Fallback:** Bypasses vector search for casual greetings/chat and falls back to general Qwen3 knowledge when no relevant document chunks pass the similarity threshold.
- **Two-Layer Bounded Caching:** Caches normalized query embeddings (LRU) and short-TTL answers (automatically cleared on document re-indexing).
- **Web UI & Local Network Access:** Includes a mobile-friendly single-page web interface (`index.html`) with category selection, prompt history, and local Wi-Fi access across devices (`0.0.0.0:8080`).

---

## Architecture

```text
Web UI (index.html) / REST Clients (LAN & Localhost)
        │
        ▼
   RagController (/api/rag/ask, /api/rag/ask/query, /api/rag/check)
        │
        ├──► QueryIntentClassifier (Direct Casual Chat) ──► RagAnswerService ──► Ollama (qwen3:8b)
        │
        ▼
BoundedTtlCache (Query Embeddings & Short-TTL Answers)
        │
        ▼
MiniLmEmbeddingService (ONNX 384-d) ──► DocumentRetrieverService
                                                │
                                                ▼
                                        Qdrant Vector Store (aijasper)
                                                │
                                                ▼
                                        RagAnswerService ──► Ollama (qwen3:8b) ──► Answer + Sources