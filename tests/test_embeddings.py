from app.embedding_service import (
    initialize_embeddings,
    generate_document_embeddings,
    generate_query_embedding
)


def main():

    embeddings = initialize_embeddings()

    sample_documents = [
        "Employees receive 20 annual paid leaves.",
        "The company uses .NET Web API for backend development.",
        "PostgreSQL is used as the primary relational database."
    ]

    # Generate document vectors
    document_vectors = generate_document_embeddings(
        embeddings,
        sample_documents
    )

    print("\nDOCUMENT EMBEDDINGS")
    print("--------------------------------")

    print("Documents:", len(document_vectors))

    print("Vector dimensions:", len(document_vectors[0]))

    print("First vector preview:", document_vectors[0][:5])

    # Generate a query vector
    query = "How many annual leaves are available?"

    query_vector = generate_query_embedding(
        embeddings,
        query
    )

    print("\nQUERY EMBEDDING")
    print("--------------------------------")

    print("Query:", query)

    print("Vector dimensions:", len(query_vector))

    print("First vector preview:", query_vector[:5])


if __name__ == "__main__":
    main()