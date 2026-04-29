import logging
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from qdrant_client import QdrantClient
from config import settings

logger = logging.getLogger(__name__)


def get_ensemble_retriever(chunks):
    # Step 1 - dense retriever from Qdrant
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    client = QdrantClient(url=settings.qdrant_url)
    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=settings.collection_name,
        embedding=embeddings,
    )
    dense = vectorstore.as_retriever(search_kwargs={"k": settings.retriever_k})

    # Step 2 - BM25 keyword retriever
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = settings.retriever_k

    # Step 3 - combine both with RRF
    ensemble = EnsembleRetriever(
        retrievers=[dense, bm25],
        weights=[0.5, 0.5],
    )
    logger.info("Ensemble retriever ready")
    return ensemble
