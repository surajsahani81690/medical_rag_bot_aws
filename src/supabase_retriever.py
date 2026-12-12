import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.documents import Document
from langsmith import traceable
from supabase import Client, create_client

from src.embeddings import get_embeddings

load_dotenv()


@lru_cache(maxsize=1)
def load_supabase() -> Client:
    return create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])


@traceable(name="Supabase Retrieval", run_type="retriever")
def supa_retrieve_docs(query: str, k: int = 5) -> list[Document]:
    query_embedding = get_embeddings().embed_query(query)

    result = load_supabase().rpc(
        "match_documents",
        {"query_embedding": query_embedding, "match_count": k},
    ).execute()

    return [
        Document(
            page_content=row["content"],
            metadata={**(row.get("metadata") or {}), "similarity": row.get("similarity")},
        )
        for row in result.data
    ]


if __name__ == "__main__":
    for i, d in enumerate(supa_retrieve_docs("what is caffeine", k=5), 1):
        print(f"\nDocument {i}")
        print("Content:", d.page_content[:300])
        print("Metadata:", d.metadata)