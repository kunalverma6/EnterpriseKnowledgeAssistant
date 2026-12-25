
"""
Enterprise Knowledge Assistant
FastAPI application

Responsibilities:
1. Initialize the RAG workflow once at startup.
2. Expose REST endpoints.
3. Validate incoming questions.
4. Return answers and source documents.
5. Close database resources during shutdown.
"""

import asyncio
import logging

from contextlib import asynccontextmanager
from threading import Lock
from typing import List

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.langgraph_rag import (
    initialize_components,
    create_rag_workflow
)

from app.vector_store import close_vector_store


# ==================================================
# STEP 1: LOGGING
# ==================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ==================================================
# STEP 2: REQUEST AND RESPONSE MODELS
# ==================================================

class ChatRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question to ask the Enterprise Knowledge Assistant"
    )


class SourceDocument(BaseModel):

    filename: str

    content: str


class ChatResponse(BaseModel):

    question: str

    answer: str

    sources: List[SourceDocument]


# ==================================================
# STEP 3: APPLICATION LIFECYCLE
# ==================================================

@asynccontextmanager
async def lifespan(api: FastAPI):

    logger.info("Starting Enterprise Knowledge Assistant...")

    try:

        # Initialize blocking AI and database components
        # in a worker thread.

        retriever, generation_chain = await asyncio.to_thread(
            initialize_components
        )

        # Compile the existing LangGraph workflow.

        api.state.rag_graph = create_rag_workflow(
            retriever,
            generation_chain
        )

        # Protect the local model from simultaneous requests.
        # Our laptop has limited RAM and CPU resources.

        api.state.inference_lock = Lock()

        logger.info("RAG workflow initialized successfully.")

        yield

    finally:

        logger.info("Shutting down application...")

        # close_vector_store uses asyncio.run internally.
        # Run it in a worker thread, not inside the active
        # FastAPI event loop.

        await asyncio.to_thread(close_vector_store)

        logger.info("Application shutdown completed.")


# ==================================================
# STEP 4: CREATE FASTAPI APPLICATION
# ==================================================

api = FastAPI(
    title="Enterprise Knowledge Assistant API",
    description="An enterprise RAG application powered by LangGraph.",
    version="1.0.0",
    lifespan=lifespan,
    
)


# ==================================================
# STEP 5: HEALTH CHECK ENDPOINT
# ==================================================

@api.get("/health")
def health_check(request: Request):

    graph_ready = hasattr(request.app.state, "rag_graph")

    return {
        "status": "healthy" if graph_ready else "initializing",
        "application": "Enterprise Knowledge Assistant",
        "rag_ready": graph_ready
    }


# ==================================================
# STEP 6: CHAT ENDPOINT
# ==================================================

@api.post(
    "/api/v1/chat",
    response_model=ChatResponse
)
def chat(
    request: ChatRequest,
    http_request: Request
):

    # Check whether the RAG workflow is initialized.

    if not hasattr(http_request.app.state, "rag_graph"):

        raise HTTPException(
            status_code=503,
            detail="RAG application is not ready."
        )

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty."
        )

    logger.info("Received question: %s", question)

    try:

        # Execute the existing LangGraph workflow.
        # The lock serializes local LLM inference requests.

        with http_request.app.state.inference_lock:

            result = http_request.app.state.rag_graph.invoke({
                "question": question
            })

        # Extract retrieved documents as API response sources.

        sources = []

        for document in result.get("retrieved_documents", []):

            sources.append(
                SourceDocument(
                    filename=document.metadata.get(
                        "source",
                        "Unknown"
                    ),
                    content=document.page_content[:500]
                )
            )

        response = ChatResponse(
            question=question,
            answer=result["answer"],
            sources=sources
        )

        logger.info("Question processed successfully.")

        return response

    except Exception:

        logger.exception("Failed to process chat request.")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing your question."
        )
