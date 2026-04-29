import logging
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from config import settings

logger = logging.getLogger(__name__)

reranker = None

def rerank(query, docs):
    global reranker

    # Load model only once
    if reranker is None:
        reranker = CrossEncoder(settings.reranker_model)
        logger.info(f"Reranker loaded: {settings.reranker_model}")

    # Score each query-document pair
    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker.predict(pairs)

    # Sort by score highest to lowest
    scored_docs = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)

    # Return only top n
    top_docs = [doc for _, doc in scored_docs[:settings.reranker_top_n]]
    logger.info(f"Reranked {len(docs)} -> {len(top_docs)} docs")
    return top_docs
