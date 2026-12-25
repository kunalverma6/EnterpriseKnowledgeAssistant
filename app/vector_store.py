
import asyncio
import selectors

from threading import Thread

from dotenv import load_dotenv
import os

from sqlalchemy import create_engine, inspect
from sqlalchemy.ext.asyncio import create_async_engine

from langchain_postgres import PGEngine, PGVectorStore


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

TABLE_NAME = "enterprise_knowledge_chunks"


# Keep references to the event loop and thread.
# They must remain alive while the vector store is used.

_PG_LOOP = None
_PG_THREAD = None
_PG_ENGINE = None


# --------------------------------------------------
# STEP 1: CREATE A WINDOWS-COMPATIBLE EVENT LOOP
# --------------------------------------------------

def create_selector_event_loop():

    # Explicitly create a SelectorEventLoop.
    # This avoids the default Windows ProactorEventLoop.

    loop = asyncio.SelectorEventLoop(
        selectors.SelectSelector()
    )

    # Run the event loop in a background thread.

    thread = Thread(
        target=loop.run_forever,
        daemon=True,
        name="PostgreSQL-Selector-Loop"
    )

    thread.start()

    return loop, thread


# --------------------------------------------------
# STEP 2: INITIALIZE VECTOR STORE
# --------------------------------------------------

def create_vector_store(embeddings, vector_size):

    global _PG_LOOP
    global _PG_THREAD
    global _PG_ENGINE

    if not DATABASE_URL:
        raise ValueError(
            "DATABASE_URL is missing from .env"
        )

    # Check whether the vector table already exists.
    # This uses a normal synchronous SQLAlchemy engine.

    sql_engine = create_engine(DATABASE_URL)

    try:

        table_exists = inspect(
            sql_engine
        ).has_table(TABLE_NAME)

    finally:

        sql_engine.dispose()

    # Create our custom selector loop.

    _PG_LOOP, _PG_THREAD = create_selector_event_loop()

    # Create an asynchronous SQLAlchemy engine.

    async_engine = create_async_engine(
        DATABASE_URL
    )

    # IMPORTANT:
    # Instead of PGEngine.from_connection_string(),
    # supply our own compatible event loop.

    _PG_ENGINE = PGEngine.from_engine(
        engine=async_engine,
        loop=_PG_LOOP
    )

    # Create the table only if it doesn't exist.

    if not table_exists:

        print("Creating vector store table...")

        _PG_ENGINE.init_vectorstore_table(
            table_name=TABLE_NAME,
            vector_size=vector_size
        )

    # Connect LangChain to the existing vector table.

    vector_store = PGVectorStore.create_sync(
        engine=_PG_ENGINE,
        table_name=TABLE_NAME,
        embedding_service=embeddings
    )

    print("Vector store initialized successfully.")

    return vector_store


# --------------------------------------------------
# STEP 3: SAVE DOCUMENTS
# --------------------------------------------------

def save_documents(vector_store, documents):

    vector_store.add_documents(documents)

    print(
        f"Stored {len(documents)} chunks successfully."
    )


# --------------------------------------------------
# STEP 4: SEARCH DOCUMENTS
# --------------------------------------------------

def search_similar_documents(
    vector_store,
    query,
    k=3
):

    return vector_store.similarity_search(
        query=query,
        k=k
    )


def search_similar_documents_with_scores(
    vector_store,
    query,
    k=3
):
    """
    Returns documents along with their vector distance scores.

    Important:
    Lower distance = more similar.
    This is NOT a percentage or confidence score.
    """

    results = vector_store.similarity_search_with_score(
        query=query,
        k=k
    )

    return results



# --------------------------------------------------
# STEP 4: MAXIMUM MARGINAL RELEVANCE SEARCH
# --------------------------------------------------

def search_mmr_documents(
    vector_store,
    query,
    k=3,
    fetch_k=8,
    lambda_mult=0.5
):
    """
    Retrieves relevant and diverse document chunks.

    k:
        Number of final documents.

    fetch_k:
        Number of initial candidates considered.

    lambda_mult:
        0.0 = maximum diversity
        1.0 = maximum relevance
        0.5 = balanced retrieval
    """

    return vector_store.max_marginal_relevance_search(
        query=query,
        k=k,
        fetch_k=fetch_k,
        lambda_mult=lambda_mult
    )

# --------------------------------------------------
# STEP 5: CLEANUP
# --------------------------------------------------

def close_vector_store():

    global _PG_LOOP
    global _PG_THREAD
    global _PG_ENGINE

    if _PG_ENGINE is not None:

        # Dispose the async database connection pool.

        asyncio.run(_PG_ENGINE.close())

        _PG_ENGINE = None

    if _PG_LOOP is not None:

        _PG_LOOP.call_soon_threadsafe(
            _PG_LOOP.stop
        )

        if _PG_THREAD is not None:
            _PG_THREAD.join(timeout=5)

        _PG_LOOP.close()

        _PG_LOOP = None
        _PG_THREAD = None

    print("PostgreSQL resources closed.")
