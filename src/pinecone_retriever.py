import logging
import os
from functools import lru_cache
from typing import List, Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore
from langsmith import traceable
from src.embeddings import embedding_model

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_vector_store() -> PineconeVectorStore:
    try:
        index_name = os.getenv("PINECONE_INDEX_NAME")
        api_key = os.getenv("PINECONE")
        if not index_name or not api_key:
            raise ValueError("Missing Pinecone configuration")

        return PineconeVectorStore(
            index_name=index_name,
            embedding=embedding_model,
            namespace="gale",
            pinecone_api_key=api_key,
        )
    except Exception:
        logger.exception("Vector store load error")
        raise


@traceable(name="Pinecone Retrieval", run_type="retriever")
def pinecone_retrieved_docs(
    query: str,
    k: int = 5,
    query_embedding: Optional[List[float]] = None,
) -> List[Document]:
    vectorstore = load_vector_store()
    try:
        if query_embedding is None:
            query_embedding = embedding_model.embed_query(query)

        docs = vectorstore.similarity_search_by_vector(
            query_embedding,
            k=k,
        )
        return docs
    except Exception:
        logger.exception("Pinecone retrieval failed")
        raise


if __name__ == "__main__":
    for i in range(3):
        result = pinecone_retrieved_docs("What is cancer")
        print(result)
