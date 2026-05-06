import json
import logging
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from app import ask
from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_evaluation():
    # Load test set
    with open("evaluation/testset.json", "r") as f:
        testset = json.load(f)

    logger.info(f"Running evaluation on {len(testset)} questions...")

    questions = []
    ground_truths = []
    answers = []
    contexts = []

    for item in testset:
        question = item["question"]
        ground_truth = item["ground_truth"]

        logger.info(f"Processing: {question[:50]}...")

        result = ask(question)

        questions.append(question)
        ground_truths.append(ground_truth)
        answers.append(result["answer"])
        contexts.append([s["content"] for s in result["sources"]])

    # Build RAGAs dataset
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }
    dataset = Dataset.from_dict(data)

    # LLM and embeddings for RAGAs scoring
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=settings.groq_api_key,
    )
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    # Run RAGAs
    results = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    llm=llm,
    embeddings=embeddings,
)

# Print all available scores
print("\n" + "="*50)
print("RAGAs Evaluation Results")
print("="*50)
print(results)
print("\nFull scores dict:")
print(results.scores)

# Save whatever is available
scores_to_save = {}
for key in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']:
    try:
        scores_to_save[key] = float(results[key])
        print(f"{key}: {results[key]:.3f}")
    except Exception as e:
        scores_to_save[key] = None
        print(f"{key}: not available ({e})")

with open("evaluation/results.json", "w", encoding="utf-8") as f:
    json.dump(scores_to_save, f, indent=2)

logger.info("Results saved to evaluation/results.json")
