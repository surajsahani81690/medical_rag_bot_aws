"""
End-to-end RAG evaluation: query -> retriever -> generator -> 5 DeepEval metrics.

Run from the project root:
    python -m eval.eval_pipeline

Golden file fields used: "query" and "expected_output"
(plus "ideal_context" only for the optional retrieval hit-rate check).
"""
import json
import os

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase

from src.generator import generate
from src.retriever import build_retriever

load_dotenv()

GOLDEN_PATH = "C:/Users/SURAJ SAHANI/Desktop/production_code_rag/golden_datasets/genrator_evaluator_dataset.json"
JUDGE_MODEL = "gemini-3.1-flash-lite"
THRESHOLD = 0.7
TOP_K = 5                 # keep in sync with build_retriever()

judge = GeminiModel(model=JUDGE_MODEL, api_key=os.getenv("GOOGLE_API_KEY"))

with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    goldens = json.load(f)


retriever = build_retriever()


test_cases = []
for g in goldens:
    retrieved = retriever.invoke(g["query"])
    retrieved_context = [doc.page_content for doc in retrieved]

    answer = generate(g["query"], retrieved_context)   
    test_cases.append(
        LLMTestCase(
            input=g["query"],
            actual_output=answer,
            retrieval_context=retrieved_context,
            expected_output=g["expected_output"],      # needed for precision + recall
        )
    )


metrics = [
    # generator
    FaithfulnessMetric(threshold=THRESHOLD, model=judge, include_reason=False),
    AnswerRelevancyMetric(threshold=THRESHOLD, model=judge, include_reason=False),
    # retriever
    ContextualRelevancyMetric(threshold=THRESHOLD, model=judge, include_reason=False),
    ContextualPrecisionMetric(threshold=THRESHOLD, model=judge, include_reason=False),
    ContextualRecallMetric(threshold=THRESHOLD, model=judge, include_reason=False),
]

evaluate(
    test_cases=test_cases,
    metrics=metrics,   
    hyperparameters={
        "retriever": f"base_k{TOP_K}",
        "embedding_model": "sentence-transformers/all-mpnet-base-v2",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "top_k": TOP_K,
        "judge_model": JUDGE_MODEL,
        "golden_set": GOLDEN_PATH,
    },
)