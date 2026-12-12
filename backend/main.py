from contextlib import asynccontextmanager
from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI

from backend.database import create_database_resources
from src.rag_graph import build_graph

from backend.routes import chat, threads


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Startup: create database resources
    pool, checkpointer = create_database_resources()

    # Compile LangGraph using the checkpointer
    graph = build_graph(checkpointer)

    # Share resources with routes
    app.state.pool = pool
    app.state.checkpointer = checkpointer
    app.state.graph = graph

    yield

    # Shutdown: close database pool
    pool.close()


app = FastAPI(lifespan=lifespan)


app.include_router(chat.router)
app.include_router(threads.router)


@app.get("/")
def home():
    return {"message": "Medibot API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}