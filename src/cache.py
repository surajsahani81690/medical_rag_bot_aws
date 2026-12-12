from dotenv import load_dotenv
load_dotenv()
import hashlib
import os
import re
import uuid
from src.embeddings import embedding_model
import numpy as np
import redis
from redis.commands.search.field import TagField, TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

r = redis.from_url(
    os.environ["REDIS_URL"],
    decode_responses=False,
    health_check_interval=30,
    socket_timeout=5,
    socket_connect_timeout=5,
)
DIMENSION = 768

# Bump CACHE_VERSION in .env whenever you change the model, prompt or book data
MODEL_NAME = "openai/gpt-oss-20b"
CACHE_VERSION = os.getenv("CACHE_VERSION", "v1")
scope = hashlib.sha256(f"{MODEL_NAME}:{CACHE_VERSION}".encode()).hexdigest()[:16]

EXACT_PREFIX = "llmcache:exact:"
SEMANTIC_PREFIX = "llmcache:semantic:"
INDEX_NAME = "llm_semantic_index"
CACHE_TTL = 3600
SIMILARITY_THRESHOLD = 0.08


def _s(x):
    return x.decode("utf-8") if isinstance(x, bytes) else x


def normalize(text: str) -> str:
    text = re.sub(r"[^\w\s]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def create_index():
    schema = [
        TagField("scope"),
        TextField("question"),
        TextField("answer"),
        VectorField("embedding", "HNSW", {
            "TYPE": "FLOAT32", "DIM": DIMENSION, "DISTANCE_METRIC": "COSINE",
        }),
    ]
    definition = IndexDefinition(prefix=[SEMANTIC_PREFIX], index_type=IndexType.HASH)
    try:
        r.ft(INDEX_NAME).create_index(schema, definition=definition)
    except redis.exceptions.ResponseError as e:
        if "already exists" not in str(e).lower():
            raise


def _embed(text: str) -> np.ndarray:
    return np.asarray(embedding_model.embed_query(text), dtype=np.float32)


def _exact_key(question: str) -> str:
    h = hashlib.sha256(f"{scope}:{normalize(question)}".encode()).hexdigest()
    return EXACT_PREFIX + h


def cache_get_exact(question: str) -> str | None:
    try:
        hit = r.get(_exact_key(question))
        if hit:
            print("EXACT CACHE HIT")
            return _s(hit)
    except Exception as e:
        print("cache_get_exact failed:", e)
    return None


def cache_get(
    question: str,
    *,
    check_exact: bool = True,
) -> tuple[str | None, list[float] | None]:
    """Return a cached answer and the embedding used for semantic lookup, if any."""
    query_embedding = None
    try:
        if check_exact:
            hit = cache_get_exact(question)
            if hit is not None:
                return hit, None

        embedding = _embed(question)
        query_embedding = embedding.tolist()
        query = (
            Query(f"@scope:{{{scope}}}=>[KNN 1 @embedding $vec AS distance]")
            .return_fields("question", "answer", "distance")
            .sort_by("distance")
            .dialect(2)
        )
        res = r.ft(INDEX_NAME).search(query, query_params={"vec": embedding.tobytes()})
        if res.docs and float(res.docs[0].distance) <= SIMILARITY_THRESHOLD:
            print("SEMANTIC CACHE HIT", res.docs[0].distance)
            answer = _s(res.docs[0].answer)
            r.set(_exact_key(question), answer, ex=CACHE_TTL)  # remember this wording
            return answer, query_embedding
    except Exception as e:
        print("cache_get failed:", e)
    return None, query_embedding


def cache_set(
    question: str,
    answer: str,
    query_embedding: list[float] | None = None,
) -> None:
    try:
        key = SEMANTIC_PREFIX + str(uuid.uuid4())
        vector = np.asarray(
            query_embedding if query_embedding is not None else _embed(question),
            dtype=np.float32,
        ).tobytes()
        with r.pipeline() as pipe:
            pipe.set(_exact_key(question), answer, ex=CACHE_TTL)
            pipe.hset(key, mapping={
                "scope": scope,
                "question": question,
                "answer": answer,
                "embedding": vector,
            })
            pipe.expire(key, CACHE_TTL)
            pipe.execute()
    except Exception as e:
        print("cache_set failed:", e)


try:
    r.ping()
    create_index()
except Exception as e:
    print("Redis unavailable, caching disabled:", e)

if __name__ == "__main__":
    q = "What is caffeine?"
    print("before:", cache_get(q)[0])       # None on first run
    cache_set(q, "Test answer about caffeine.")
    print("exact:", cache_get(q)[0])        # EXACT CACHE HIT
    print("semantic:", cache_get("what is caffeine")[0])  # same after normalize, exact hit
    print("similar:", cache_get("what is caffeine exactly")[0])  # semantic hit or miss
    print("different:", cache_get("What is anemia?")[0])  # should be None