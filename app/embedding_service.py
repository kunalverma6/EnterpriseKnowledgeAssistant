
"""
Embedding Service

Responsible for converting text into numerical vectors
using a local Ollama embedding model.

Supports:
1. Raw Python strings
2. LangChain Document objects
"""

from langchain_ollama import OllamaEmbeddings


EMBEDDING_MODEL = "nomic-embed-text"

OLLAMA_BASE_URL = "http://localhost:11434"


def initialize_embeddings():

    """
    Initialize the local embedding model.
    """

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL
    )

    return embeddings


def generate_document_embeddings(embeddings, documents):

    """
    Convert multiple strings or Document objects into vectors.
    """

    texts = []

    for document in documents:

        # If it is a LangChain Document object,
        # extract its page_content.
        if hasattr(document, "page_content"):

            texts.append(document.page_content)

        # If it is already a string, use it directly.
        elif isinstance(document, str):

            texts.append(document)

        else:

            raise TypeError(
                f"Unsupported document type: {type(document)}"
            )

    if not texts:
        return []

    vectors = embeddings.embed_documents(texts)

    return vectors


def generate_query_embedding(embeddings, query):

    """
    Convert a user's question into a vector.
    """

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    vector = embeddings.embed_query(query)

    return vector
