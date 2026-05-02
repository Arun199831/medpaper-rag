import logging
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from config import settings

logger = logging.getLogger(__name__)


def get_embeddings() -> HuggingFaceEmbeddings:
    """Return HuggingFace embeddings."""
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    logger.info(f"Embeddings ready: {settings.embedding_model}")
    return embeddings


def get_qdrant_client() -> QdrantClient:
    """Return Qdrant client."""
    return QdrantClient(url=settings.qdrant_url)


def create_collection(client: QdrantClient) -> None:
    """Create Qdrant collection if it doesnt exist."""
    try:
        client.create_collection(
            collection_name=settings.collection_name,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )
        logger.info(f"Created collection: {settings.collection_name}")
    except Exception:
        logger.info(f"Collection already exists: {settings.collection_name}")


def store_chunks(chunks: list) -> QdrantVectorStore:
    """Embed chunks and store in Qdrant."""
    embeddings = get_embeddings()
    client = get_qdrant_client()
    create_collection(client)

    vectorstore = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=settings.qdrant_url,
        collection_name=settings.collection_name,
    )
    logger.info(f"Stored {len(chunks)} chunks in Qdrant database")
    return vectorstore
