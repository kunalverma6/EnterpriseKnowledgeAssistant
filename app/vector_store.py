"""
Vector Store Service

Responsible for:
1. Connecting to PostgreSQL.
2. Initializing the vector table.
3. Storing document chunks and embeddings.
4. Performing semantic similarity searches.
"""

import os

from dotenv import load_dotenv

from sqlalchemy import create_engine, inspect

from langchain_postgres import (
    PGEngine,
    PGVectorStore
)


load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

TABLE_NAME = "enterprise_knowledge_chunks"


def create_vector_store(embeddings, vector_size):

    """
    Initialize PostgreSQL and create a LangChain vector store.
    """

    if not DATABASE_URL:
        raise ValueError(
            "DATABASE_URL is missing from the .env file."
        )

    # Initialize LangChain PostgreSQL engine
    pg_engine = PGEngine.from_connection_string(
        url=DATABASE_URL
    )

    # Check whether our dedicated table already exists.
    sql_engine = create_engine(DATABASE_URL)

    try:
        table_exists = inspect(sql_engine).has_table(
            TABLE_NAME
        )
    finally:
        sql_engine.dispose()

    # Create the table only when it does not exist.
    if not table_exists:

        print("Creating vector store table...")

        pg_engine.init_vectorstore_table(
            table_name=TABLE_NAME,
            vector_size=vector_size
        )

    # Connect LangChain to the vector table.
    vector_store = PGVectorStore.create_sync(
        engine=pg_engine,
        table_name=TABLE_NAME,
        embedding_service=embeddings
    )

    return vector_store


def save_documents(vector_store, documents):

    """
    Store documents and their embeddings.

    LangChain automatically generates embeddings
    when documents are added to the vector store.
    """

    vector_store.add_documents(documents)

    print(f"Stored {len(documents)} chunks successfully.")


def search_similar_documents(vector_store, query, k=3):

    """
    Retrieve the most relevant document chunks.
    """

    results = vector_store.similarity_search(
        query=query,
        k=k
    )

    return results