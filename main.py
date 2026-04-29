import logging
logging.basicConfig(level=logging.INFO)

from ingestion.loader import load_and_split
from retrieval.retriever import get_ensemble_retriever
from retrieval.reranker import rerank

query = "What are the effects of metformin on cognitive performance?"

print("\n--- Loading chunks for BM25 ---")
chunks = load_and_split()

print("\n--- Building ensemble retriever ---")
retriever = get_ensemble_retriever(chunks)

print("\n--- Retrieving docs ---")
docs = retriever.invoke(query)
print(f"Retrieved {len(docs)} docs from ensemble")

for i, doc in enumerate(docs):
    print(f"\n[Doc {i+1}] Source: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')}")
    print(f"Content: {doc.page_content[:150]}")

print("\n--- Reranking ---")
top_docs = rerank(query, docs)
print(f"Top {len(top_docs)} after reranking:")

for i, doc in enumerate(top_docs):
    print(f"\n[Reranked {i+1}] Source: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')}")
    print(f"Content: {doc.page_content[:150]}")
