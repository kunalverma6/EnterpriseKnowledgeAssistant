
"""
RAG Chain

Combines:
1. Retriever
2. Prompt template
3. LLM
4. Output parser
"""

from operator import itemgetter

from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough
)

from langchain_core.output_parsers import StrOutputParser

from app.rag_prompt import create_rag_prompt


def format_documents(documents):

    """
    Convert retrieved Document objects into context text.
    """

    formatted_documents = []

    for document in documents:

        source = document.metadata.get(
            "source",
            "Unknown source"
        )

        content = document.page_content

        formatted_documents.append(
            f"Source: {source}\nContent: {content}"
        )

    return "\n\n".join(formatted_documents)


def create_rag_chain(model, vector_store):

    # Step 1: Create retriever
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    # Step 2: Create prompt
    prompt = create_rag_prompt()

    # Step 3: Create output parser
    parser = StrOutputParser()

    # Step 4: Retrieve documents and add context
    retrieval_pipeline = RunnablePassthrough.assign(

        context=(
            RunnableLambda(itemgetter("question"))
            | retriever
            | RunnableLambda(format_documents)
        )

    )

    # Step 5: Build complete RAG chain
    rag_chain = (
        retrieval_pipeline
        | prompt
        | model
        | parser
    )

    return rag_chain, retriever
