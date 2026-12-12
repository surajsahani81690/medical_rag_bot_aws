from fastapi import APIRouter, HTTPException, Request
from backend.schemas.chat import TitleRequest 
from backend.database import save_title, load_titles
import logging

from fastapi import Request, HTTPException


router = APIRouter(prefix="/threads", tags=["Threads"]) 

@router.get("/")
def get_threads(request: Request):

    checkpointer = request.app.state.checkpointer
    pool = request.app.state.pool

    titles = load_titles(pool)

    seen = set()
    threads = []

    for checkpoint in checkpointer.list(None):

        thread_id = checkpoint.config["configurable"]["thread_id"]

        if thread_id not in seen:
            seen.add(thread_id)

            threads.append({
                "thread_id": thread_id,
                "title": titles.get(thread_id, "New Chat")
            })

    return threads




@router.get("/{thread_id}")
def get_conversations(
    thread_id: str,
    request: Request
):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:

        # Retrieve conversation state from LangGraph
        rag_graph = request.app.state.graph

        state = rag_graph.get_state(config)

        if not state.values:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found"
            )

        messages = state.values.get("messages", [])

        return {
            "thread_id": thread_id,
            "messages": [
                {
                    "role": (
                        "user"
                        if message.type == "human"
                        else "assistant"
                    ),
                    "content": message.content
                }
                for message in messages
                if message.type in ("human", "ai")
            ]
        }

    except HTTPException:
        raise

    except Exception:

        logging.exception(
            "Could not retrieve conversation: %s",
            thread_id
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve conversation"
        )


@router.get("/titles/all")
def get_titles(request: Request):

    pool = request.app.state.pool

    return load_titles(pool)


# Save a conversation title
@router.post("/{thread_id}/title")
def create_title(
    thread_id: str,
    body: TitleRequest,
    request: Request
):

    pool = request.app.state.pool

    save_title(
        pool,
        thread_id,
        body.title
    )

    return {"message": "Title saved"}

