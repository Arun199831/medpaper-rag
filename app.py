import logging
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from ingestion.loader import load_and_split
from retrieval.retriever import get_ensemble_retriever
from retrieval.reranker import rerank
from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

os.environ["LANGCHAIN_TRACING_V2"] = settings.langchain_tracing_v2
os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project

PROMPT = ChatPromptTemplate.from_template("""
You are a medical research assistant helping doctors understand research papers.
Use ONLY the context below to answer the question.
If the answer is not in the context, say "I could not find this in the loaded papers."
Always mention which paper and page your answer comes from.

Context:
{context}

Question: {question}

Answer:
""")

def format_context(docs):
    parts = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[{source} | page {page}]\n{doc.page_content}")
    return "\n\n".join(parts)

def ask(question: str) -> dict:
    # load chunks for BM25
    chunks = load_and_split()

    # retrieve
    retriever = get_ensemble_retriever(chunks)
    docs = retriever.invoke(question)

    # rerank
    top_docs = rerank(question, docs)

    # build context
    context = format_context(top_docs)

    # call LLM
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=settings.groq_api_key,
    )
    chain = PROMPT | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    return {
        "answer": answer,
        "sources": [
            {
                "source": d.metadata.get("source"),
                "page": d.metadata.get("page"),
                "content": d.page_content[:200],
            }
            for d in top_docs
        ],
    }

if __name__ == "__main__":
    question = "What are the effects of metformin on cognitive performance in diabetic patients?"
    print(f"\nQuestion: {question}\n")
    result = ask(question)
    print(f"Answer:\n{result['answer']}")
    print(f"\nSources:")
    for s in result["sources"]:
        print(f"  - {s['source']} | page {s['page']}")
