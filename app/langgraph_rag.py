
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from langgraph.graph import StateGraph, START, END

from app.embedding_service import initialize_embeddings
# from app.vector_store import create_vector_store
from app.rag_prompt import create_rag_prompt
from app.rag_chain import format_documents
from app.vector_store import (
    create_vector_store,
    close_vector_store
)

# ==================================================
# STEP 1: CONFIGURATION
# ==================================================

MODEL_NAME = "qwen3.5:0.8b"
VECTOR_SIZE = 768
RETRIEVAL_COUNT = 3


# ==================================================
# STEP 2: DEFINE GRAPH STATE
# ==================================================

class RAGState(TypedDict):

    question: str

    retrieved_documents: list[Document]

    context: str

    answer: str


# ==================================================
# STEP 3: INITIALIZE COMPONENTS
# ==================================================

def initialize_components():

    print("Initializing embedding model...")

    embeddings = initialize_embeddings()

    print("Connecting to PostgreSQL vector store...")

    # Reuse the existing vector table.
    # This function does not ingest documents.

    vector_store = create_vector_store(
        embeddings=embeddings,
        vector_size=VECTOR_SIZE
    )

    print("Initializing Ollama LLM...")

    model = ChatOllama(
        model=MODEL_NAME,
        base_url="http://localhost:11434",
        temperature=0.2,
        num_predict=400,
        num_ctx=2048,
        reasoning=False
    )

    # Create a retriever from our vector store.

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": RETRIEVAL_COUNT
        }
    )

    # Reuse the RAG prompt we created earlier.

    prompt = create_rag_prompt()

    # Compose a LangChain generation chain.

    generation_chain = (
        prompt
        | model
        | StrOutputParser()
    )

    return retriever, generation_chain


# ==================================================
# STEP 4: NODE 1 - RETRIEVE DOCUMENTS
# ==================================================

def retrieve_documents(state: RAGState):

    question = state["question"]

    print("\n[Node 1] Retrieving relevant documents...")

    documents = retriever.invoke(question)

    print(f"Retrieved {len(documents)} documents.")

    # Format the retrieved documents into context.

    context = format_documents(documents)

    # Return only the state fields we want to update.

    return {
        "retrieved_documents": documents,
        "context": context
    }


# ==================================================
# STEP 5: NODE 2 - GENERATE ANSWER
# ==================================================

def generate_answer(state: RAGState):

    print("\n[Node 2] Generating answer...")

    documents = state["retrieved_documents"]

    # Do not ask the LLM to answer without context.

    if not documents:

        return {
            "answer": (
                "I could not find relevant information "
                "in the provided documents."
            )
        }

    result = generation_chain.invoke({
        "question": state["question"],
        "context": state["context"]
    })

    return {
        "answer": result
    }


# ==================================================
# STEP 6: BUILD LANGGRAPH WORKFLOW
# ==================================================

def create_rag_workflow_old():

    workflow = StateGraph(RAGState)

    # Register nodes.

    workflow.add_node(
        "retrieve_documents",
        retrieve_documents
    )

    workflow.add_node(
        "generate_answer",
        generate_answer
    )

    # Define execution sequence.

    workflow.add_edge(
        START,
        "retrieve_documents"
    )

    workflow.add_edge(
        "retrieve_documents",
        "generate_answer"
    )

    workflow.add_edge(
        "generate_answer",
        END
    )

    # Compile graph.

    return workflow.compile()


def create_rag_workflow(retriever, generation_chain):

    # Node 1: Retrieval
    def retrieve_documents(state: RAGState):

        question = state["question"]

        print("\n[Node 1] Retrieving relevant documents...")

        documents = retriever.invoke(question)

        print(f"Retrieved {len(documents)} documents.")

        context = format_documents(documents)

        return {
            "retrieved_documents": documents,
            "context": context
        }

    # Node 2: Answer generation
    def generate_answer(state: RAGState):

        print("\n[Node 2] Generating answer...")

        documents = state["retrieved_documents"]

        if not documents:
            return {
                "answer": (
                    "I could not find relevant information "
                    "in the provided documents."
                )
            }

        answer = generation_chain.invoke({
            "question": state["question"],
            "context": state["context"]
        })

        return {
            "answer": answer
        }

    # Construct graph
    workflow = StateGraph(RAGState)

    workflow.add_node("retrieve_documents", retrieve_documents)
    workflow.add_node("generate_answer", generate_answer)

    workflow.add_edge(START, "retrieve_documents")
    workflow.add_edge("retrieve_documents", "generate_answer")
    workflow.add_edge("generate_answer", END)

    return workflow.compile()

# ==================================================
# STEP 7: APPLICATION ENTRY POINT
# ==================================================

# if __name__ == "__main__":

#     retriever, generation_chain = initialize_components()

#     # Make components available to the graph nodes.

#     # app = create_rag_workflow()
#     app = create_rag_workflow(
#         retriever,
#         generation_chain
#     )

#     print("\n====================================")
#     print(" ENTERPRISE KNOWLEDGE ASSISTANT")
#     print(" LANGGRAPH RAG")
#     print("====================================")

#     while True:

#         question = input("\nAsk a question (or exit): ")

#         if question.strip().lower() == "exit":
#             break

#         if not question.strip():
#             continue

#         # Execute the complete graph.

#         result = app.invoke({
#             "question": question
#         })

#         print("\n========== AI ANSWER ==========")

#         print(result["answer"])

#         print("\n========== RETRIEVED SOURCES ==========")

#         for index, document in enumerate(
#             result.get("retrieved_documents", []),
#             start=1
#         ):

#             print(f"\nSource {index}")

#             print(
#                 "Filename:",
#                 document.metadata.get("source", "Unknown")
#             )

#             print(
#                 "Content:",
#                 document.page_content[:300]
#             )

if __name__ == "__main__":

    try:

        retriever, generation_chain = initialize_components()

        app = create_rag_workflow(
            retriever,
            generation_chain
        )

        print("\nENTERPRISE KNOWLEDGE ASSISTANT")
        print("LANGGRAPH RAG")

        while True:

            question = input(
                "\nAsk a question (or exit): "
            )

            if question.strip().lower() == "exit":
                break

            if not question.strip():
                continue

            result = app.invoke({
                "question": question
            })

            print("\nAI ANSWER")
            print(result["answer"])

            print("\nRETRIEVED SOURCES")

            for index, document in enumerate(
                result.get("retrieved_documents", []),
                start=1
            ):

                print(f"\nSource {index}")

                print(
                    "Filename:",
                    document.metadata.get("source", "Unknown")
                )

                print(document.page_content[:300])

    finally:

        close_vector_store()