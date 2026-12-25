
from app.llm_router import (
    initialize_router,
    classify_with_llm
)


def main():

    router = initialize_router()

    questions = [
        "How does Python work?",
        "Explain RAG architecture.",
        "How can I deploy a .NET API on Azure?",
        "What are the benefits of teamwork?",
        "How should I plan my weekend?"
    ]

    for question in questions:

        result = classify_with_llm(
            router,
            question
        )

        print("\nQuestion:", question)
        print("Category:", result.category)
        print("Reasoning:", result.reasoning)


if __name__ == "__main__":
    main()
