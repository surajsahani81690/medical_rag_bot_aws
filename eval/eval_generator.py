
import json 
from dotenv import load_dotenv
from deepeval import evaluate 
from deepeval.test_case import LLMTestCase 
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric, ContextualRelevancyMetric
from src.generator import generate 
from deepeval.models import GeminiModel
import os 

load_dotenv() 

GOLDEN_PATH = "C:/Users/SURAJ SAHANI/Desktop/production_code_rag/golden_datasets/genrator_evaluator_dataset.json"
JUDGE_MODEL = "gemini-3.1-flash-lite"
THRESHOLD = 0.7 
judge = GeminiModel(
    model="gemini-3.1-flash-lite",
    api_key=os.getenv("GOOGLE_API_KEY"),
)

with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    goldens = json.load(f)

test_cases = [] 
for g in goldens[4:6]: 
    context = g['ideal_context']
    answer = generate(g['query'], context)

    test_cases.append(
        LLMTestCase(
            input= g['query'], 
            actual_output=answer, 
            retrieval_context=context, 

        )
    )

metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=False,   #include_reason = True if you want to know the reason for fail case
        ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=False,
        ),
        ContextualRelevancyMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=False,
        )
    ]

evaluate(
    test_cases=test_cases,
    metrics=metrics,
    hyperparameters={
        "retriever": "base_k5",          # vs "reranked" when you swap it in
        "embedding_model": "sentence-transformers/all-mpnet-base-v2",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "top_k": 5,
        "judge_model": JUDGE_MODEL,
        "golden_set": GOLDEN_PATH,
    }
)
