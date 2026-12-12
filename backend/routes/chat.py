from fastapi import APIRouter, HTTPException 
from fastapi.responses import StreamingResponse 
from langchain_core.messages import AIMessageChunk 
from backend.schemas.chat import ChatRequest 
from backend.guards import sanitizer, pii_detector 
from fastapi import Request
router = APIRouter(prefix="/chat", tags = ["Chat"])

@router.post("/stream")
def chat_stream(request: ChatRequest, http_request: Request):

    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )
    if not sanitizer.check(question):
        raise HTTPException(
            status_code=400,
            detail="Suspicious input detected"
        )
    pii_detected = pii_detector.detect(question)

    if pii_detected:
        question = pii_detector.mask(question)
    
    app = http_request.app.state.graph

    config = {
        "configurable": {
            "thread_id" : request.thread_id
        }
    }
    def generate_response(): 
        yielded = False 

        try: 
            for chunk, metadata in app.stream(
                {"question":question},
                config=config,
                stream_mode="messages"
            ):
                if (
                    metadata.get("langgraph_node") == "generator_node"
                    and isinstance(chunk, AIMessageChunk)
                    and chunk.content
                ):
                    if isinstance(chunk.content, str):
                        yielded = True
                        yield chunk.content 

            if not yielded: 
                state = app.get_state(config)
                answer = state.values.get("answer", "")

                if answer:
                    yield answer 
        except Exception:
            import logging
            logging.exception("RAG streaming failed")
            yield "\n\n[An error occurred while generating the response.]"
    return StreamingResponse(
        generate_response(),
        media_type="text/plain"
    )