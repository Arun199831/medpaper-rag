from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str
    langchain_api_key: str
    langchain_tracing_v2: str = "true"
    langchain_project: str = "medpaper-rag"
    qdrant_url: str = "http://localhost:6333"
    collection_name: str = "medpapers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    chunk_size: int = 500
    chunk_overlap: int = 50
    retriever_k: int = 10
    reranker_top_n: int = 3

settings = Settings()