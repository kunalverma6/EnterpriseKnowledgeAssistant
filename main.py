
"""
Enterprise Knowledge Assistant

Lesson 7:
Complete LangChain RAG Pipeline
"""

import asyncio
import statistics
import sys

# Temporary Windows compatibility for the existing
# Psycopg asynchronous database integration.
# if sys.platform == "win32":
#     asyncio.set_event_loop_policy(
#         asyncio.WindowsSelectorEventLoopPolicy()
#     )

from langchain_ollama import ChatOllama

from app.document_loader import (
    load_documents_from_directory
)

# from app.text_splitter import split_documents

from app.embedding_service import (
    initialize_embeddings,
    generate_query_embedding
)

# from app.vector_store import (
#     create_vector_store,
#     save_documents
# )
from app.vector_store import (
    create_vector_store,
    close_vector_store
)

from app.ingestion_service import ingest_documents
from app.rag_chain import create_rag_chain


MODEL_NAME = "qwen3.5:0.8b"

DATA_DIRECTORY = "data/raw"


def initialize_model():

    return ChatOllama(
        model=MODEL_NAME,
        base_url="http://localhost:11434",
        temperature=0.2,
        num_predict=400,
        num_ctx=2048,
        reasoning=False
    )


def initialize_rag():

    # 1. Load documents
    documents = load_documents_from_directory(
        DATA_DIRECTORY
    )

    if not documents:
        raise ValueError("No documents found.")

    print("Documents loaded:", len(documents))

    # 2. Split documents
    # chunks = split_documents(documents)

    # print("Document chunks:", len(chunks))

    # 3. Initialize embeddings
    embeddings = initialize_embeddings()

    vector_size = len(
        generate_query_embedding(
            embeddings,
            "Test embedding"
        )
    )

    print("Embedding dimensions:", vector_size)

    # 4. Initialize vector store
    vector_store = create_vector_store(
        embeddings,
        vector_size
    )

    # 5. Store document chunks
    # save_documents(
    #     vector_store,
    #     chunks
    # )
    # 5. Perform idempotent document ingestion

#     statistics = ingest_documents(
#         vector_store,
#         documents
#     )

# print("\nINGESTION SUMMARY")
# print("------------------------------")

# for key, value in statistics.items():
#     print(f"{key}: {value}")
# 5. Perform idempotent document ingestion

    statistics = ingest_documents(
        vector_store,
        documents
    )

    print("\nINGESTION SUMMARY")
    print("------------------------------")

    for key, value in statistics.items():
        print(f"{key}: {value}")

    # 6. Initialize LLM
    model = initialize_model()

    # 7. Create RAG chain
    rag_chain, retriever = create_rag_chain(
        model,
        vector_store
    )

    return rag_chain, retriever


def main():

    print("\n======================================")
    print(" ENTERPRISE KNOWLEDGE ASSISTANT")
    print(" Complete RAG Application")
    print("======================================")

    try:

        rag_chain, retriever = initialize_rag()

        print("\nRAG pipeline initialized successfully.")

        while True:

            question = input(
                "\nAsk a question (type 'exit' to quit): "
            )

            if question.strip().lower() == "exit":
                break

            if not question.strip():
                print("Please enter a valid question.")
                continue

            # Retrieve documents for source display
            retrieved_documents = retriever.invoke(
                question
            )

            # Generate grounded answer
            answer = rag_chain.invoke({
                "question": question
            })

            print("\nAI ANSWER")
            print("--------------------------------------")
            print(answer)

            print("\nRETRIEVED SOURCES")
            print("--------------------------------------")

            for index, document in enumerate(
                retrieved_documents,
                start=1
            ):

                print(f"\nSource {index}")

                print(
                    "Filename:",
                    document.metadata.get("source")
                )

                print("Content:", document.page_content)

    except Exception as error:

        print("\nAn error occurred:")
        print(error)
        
    finally:

        close_vector_store()

if __name__ == "__main__":
    main()
