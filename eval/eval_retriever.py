import json 
from dotenv import load_dotenv
from deepeval import evaluate 
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from src.retriever import build_retriever
from deepeval.models import GeminiModel

import os 
load_dotenv() 

GOLDEN_PATH = "C:/Users/SURAJ SAHANI/Desktop/production_code_rag/golden_datasets/eval_retriever_dataset.json"

judge = GeminiModel(
    model="gemini-3.1-flash-lite",
    api_key=os.getenv("GOOGLE_API_KEY"),
)

with open(GOLDEN_PATH) as f: 
    goldens = json.load(f) 

retriever = build_retriever()

test_cases = [] 

for g in goldens: 
    retrieved = retriever.invoke(g['question'])
    retrieved_context = [doc.page_content for doc in retrieved]

    test_cases.append(
        LLMTestCase(
            input=g['question'],
            expected_output=g['ideal_answer'],
            retrieval_context=retrieved_context,
            actual_output="(generator not evaluated in this run)"
        )
    )

metrics = [
    ContextualRecallMetric(threshold=0.7, model=judge, include_reason=False),
    ContextualPrecisionMetric(threshold=0.7, model=judge, include_reason=False)
]

evaluate(
    test_cases=test_cases,
    metrics=metrics,
    hyperparameters={
        "retriever": "base_k5",          # vs "reranked" when you swap it in
        "embedding_model": "sentence-transformers/all-mpnet-base-v2",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "top_k": 3,
        "judge_model": "gemini-3.1-flash-lite",
        "golden_set": GOLDEN_PATH,
    }
)