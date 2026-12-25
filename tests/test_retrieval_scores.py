
from app.embedding_service import initialize_embeddings

from app.vector_store import (
    create_vector_store,
    search_similar_documents_with_scores,
    close_vector_store
)


def main():

    print("Initializing embeddings...")

    embeddings = initialize_embeddings()

    print("Connecting to vector database...")

    vector_store = create_vector_store(
        embeddings,
        vector_size=768
    )

    test_queries = [
        "How many annual paid leaves do employees receive?",
        "Which technology handles background processing?",
        "What is the employee bonus policy?"
    ]

    try:

        for query in test_queries:

            print("\n" + "=" * 65)
            print("QUERY:", query)
            print("=" * 65)

            results = search_similar_documents_with_scores(
                vector_store,
                query,
                k=3
            )

            for index, (document, distance) in enumerate(
                results,
                start=1
            ):

                print(f"\nResult {index}")

                print(
                    "Distance:",
                    round(float(distance), 4)
                )

                print(
                    "Source:",
                    document.metadata.get("source")
                )

                print(
                    "Content:",
                    document.page_content[:250]
                )

    finally:

        close_vector_store()


if __name__ == "__main__":
    main()
