
from app.embedding_service import initialize_embeddings

from app.vector_store import (
    create_vector_store,
    search_similar_documents,
    search_mmr_documents,
    close_vector_store
)


def display_results(title, documents):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    for index, document in enumerate(documents, start=1):

        print(f"\nResult {index}")

        print(
            "Source:",
            document.metadata.get("source")
        )

        print(
            "Content:",
            document.page_content[:250]
        )


def main():

    print("Initializing embeddings...")

    embeddings = initialize_embeddings()

    print("Connecting to PostgreSQL...")

    vector_store = create_vector_store(
        embeddings,
        vector_size=768
    )

    query = "Explain the technologies used in our backend application."

    try:

        # ------------------------------------------
        # 1. NORMAL SIMILARITY SEARCH
        # ------------------------------------------

        similarity_results = search_similar_documents(
            vector_store,
            query,
            k=3
        )

        display_results(
            "NORMAL SIMILARITY SEARCH",
            similarity_results
        )

        # ------------------------------------------
        # 2. MMR SEARCH
        # ------------------------------------------

        mmr_results = search_mmr_documents(
            vector_store,
            query,
            k=3,
            fetch_k=8,
            lambda_mult=0.5
        )

        display_results(
            "MAXIMUM MARGINAL RELEVANCE SEARCH",
            mmr_results
        )

    finally:

        close_vector_store()


if __name__ == "__main__":
    main()
