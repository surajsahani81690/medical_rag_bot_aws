from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from psycopg.rows import dict_row
from langchain_groq import ChatGroq
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()
from src.cache import normalize, cache_set, cache_get, cache_get_exact
from src.generator import generate
from langsmith import traceable 
from src.pinecone_retriever import pinecone_retrieved_docs
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0, reasoning_effort="low")


class Analysis(BaseModel):
    standalone_question: str = Field(
        description="The user's message rewritten as a standalone question, "
                    "keeping only the medical part. Unchanged if already standalone."
    )
    needs_retrieval: bool = Field(
        description="True if the message contains a medical question that needs the "
                    "encyclopedia. False for greetings, thanks, names, or questions "
                    "about the conversation itself."
    )


parser = PydanticOutputParser(pydantic_object=Analysis)
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """Analyze the latest user message using the chat history.

        1. Rewrite it as a standalone question. Replace pronouns and vague references
        (it, its, that, side effects) with the specific topic from the history.
        If the message mixes small talk and a medical question, keep only the
        medical question.
        2. Decide needs_retrieval:
        - False: greetings, thanks, sharing a name, "what is my name?",
            "what did I ask before?", or anything not needing medical facts.
        - True: any question about a disease, drug, symptom, treatment, etc.

        Chat history:
        {history}
        format_instruction:\n{format_instructions}
        """
    ),
    ("human", "{question}")
]).partial(format_instructions = parser.get_format_instructions())

analyzer = prompt | llm | parser


class State(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    standalone_question: str
    needs_retrieval: bool
    cache_hit : bool
    context: list[str]
    answer: str
    query_embedding: list[float] | None

@traceable(name="Analyze Question", run_type="chain")
def analyze_node(state: State) -> dict:
    cached = cache_get_exact(state["question"])
    if cached is not None:
        return {
            "cache_hit": True,
            "answer": cached,
            "messages": [("user", state["question"]), ("assistant", cached)],
            "query_embedding": None,
        }

    messages = state.get("messages", [])
    history = "\n".join(f"{m.type}: {m.content}" for m in messages[-3:]) or "None"
    try:
        result = analyzer.invoke({"history": history, "question": state["question"]})
        return {
            "standalone_question": result.standalone_question,
            "needs_retrieval": result.needs_retrieval,
            "cache_hit": False,
            "query_embedding": None,
        }
    except Exception:
        # if analysis fails, retrieve using the raw question
        return {
            "standalone_question": state["question"],
            "needs_retrieval": True,
            "cache_hit": False,
            "query_embedding": None,
        }

def retriever_node(state: State) -> dict:
    docs = pinecone_retrieved_docs(
        query=state["standalone_question"],
        k=5,
        query_embedding=state.get("query_embedding"),
    ) or []
    return {"context": [d.page_content for d in docs]}


FALLBACK = "I don't have enough information in the encyclopedia"
@traceable(name="Answer Generation", run_type="chain")
def generator_node(state: State) -> dict:
    history = "\n".join(f"{m.type}: {m.content}" for m in state.get("messages", [])[-3:])
    answer = generate(state["question"], state["context"], history)

    # cache only impersonal medical answers
    if (
        state["needs_retrieval"]
        and normalize(state["question"]) == normalize(state["standalone_question"])
        and FALLBACK not in answer
    ):
        cache_set(
            state["standalone_question"],
            answer,
            query_embedding=state.get("query_embedding"),
        )

    return {
        "answer": answer,
        "messages": [("user", state["question"]), ("assistant", answer)],
        "query_embedding": None,
    }


def skip_retrieval_node(state: State) -> dict:
    return {"context": []} 


@traceable(name="Cache Lookup", run_type="chain")
def cache_lookup_node(state: State) -> dict:
    cached, query_embedding = cache_get(
        state["standalone_question"],
        check_exact=False,
    )
    if cached:
        return {
            "cache_hit": True,
            "answer": cached,
            "messages": [("user", state["question"]), ("assistant", cached)],
            "query_embedding": None,
        }
    return {"cache_hit": False, "query_embedding": query_embedding}

def route(state: State) -> str:
    if state["cache_hit"]:
        return "hit"
    return "cache_lookup_node" if state["needs_retrieval"] else "skip_retrieval_node"


def route_cache(state: State) -> str:
    return "hit" if state["cache_hit"] else "miss"

graph = StateGraph(State)
graph.add_node("analyze_node", analyze_node)
graph.add_node("retriever_node", retriever_node)
graph.add_node("skip_retrieval_node", skip_retrieval_node)
graph.add_node("generator_node", generator_node)
graph.add_node("cache_lookup_node",cache_lookup_node)

graph.add_edge(START, "analyze_node")
graph.add_conditional_edges(
    "analyze_node",
    route,
    {
        "hit": END,
        "cache_lookup_node": "cache_lookup_node",
        "skip_retrieval_node": "skip_retrieval_node",
    },
)
graph.add_conditional_edges(
    "cache_lookup_node",
    route_cache,
    {"hit": END, "miss": "retriever_node"},
)
graph.add_edge("retriever_node", "generator_node")
graph.add_edge("skip_retrieval_node", "generator_node")
graph.add_edge("generator_node", END)


def build_graph(checkpointer):

    return graph.compile(
        checkpointer=checkpointer
    )






# if __name__ == "__main__":
#     config = {"configurable": {"thread_id": "user-1"}}
#     try:
#         result = app.invoke(
#             {"question": "what is caffeine"},
#             config=config,
#         )
#         print(result["answer"])
#     finally:
#         pool.close()