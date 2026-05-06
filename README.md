# MedPaper RAG — Medical Research Q&A System

A production-grade RAG system for querying medical research papers with source attribution.

## Architecture

- **Ingestion**: PyMuPDFLoader → RecursiveCharacterTextSplitter → BGE-small-en-v1.5 embeddings → Qdrant
- **Retrieval**: Hybrid search (dense + BM25) with Reciprocal Rank Fusion → BGE reranker cross-encoder
- **Generation**: ChatGroq (Llama 3.3 70B) with anti-hallucination prompt
- **Evaluation**: RAGAs (faithfulness, answer_relevancy, context_precision, context_recall)
- **Observability**: LangSmith tracing + structured Python logging

## Stack

| Component | Tool |
|-----------|------|
| Embeddings | BAAI/bge-small-en-v1.5 (free, local) |
| Vector DB | Qdrant (Docker) |
| Reranker | BAAI/bge-reranker-base (cross-encoder) |
| LLM | Groq Llama 3.3 70B (free tier) |
| Framework | LangChain 1.2.x |
| UI | Streamlit |
| Evaluation | RAGAs 0.3.5 |

## RAGAs Evaluation (20 Q&A pairs, medical domain)

| Metric | Score |
|--------|-------|
| Faithfulness | TBD |
| Answer Relevancy | TBD |
| Context Precision | TBD |
| Context Recall | TBD |

## Setup

```bash
# Start Qdrant
docker compose up -d

# Install dependencies
uv sync

# Run ingestion (place PDFs in data/)
uv run python main.py

# Start UI
streamlit run streamlit_app.py
```

## Key Design Decisions

- **Hybrid search over pure vector**: BM25 catches exact medical terms (drug names, abbreviations) that vector search misses
- **Reranking**: BGE cross-encoder improves precision from top-10 to top-3 — biggest quality win in the pipeline
- **Free & open source**: Zero API cost for embeddings and reranking — only LLM calls cost money
- **Source attribution**: Every answer cites paper filename and page number — required for medical AI auditability
