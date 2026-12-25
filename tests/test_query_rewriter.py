
from langchain_ollama import ChatOllama

from app.query_rewriter import (
    create_query_rewriting_chain,
    rewrite_query
)


MODEL_NAME = "qwen3.5:0.8b"


def main():

    print("Initializing Ollama model...")

    model = ChatOllama(
        model=MODEL_NAME,
        base_url="http://localhost:11434",
        temperature=0.1,
        num_predict=150,
        num_ctx=2048,
        reasoning=False
    )

    print("Creating query rewriting chain...")

    rewriting_chain = create_query_rewriting_chain(
        model
    )

    questions = [

        "What technology does our backend use for storing data?",

        "How does our system handle background work?",

        "What does our company provide to employees when they are sick?"

    ]

    for question in questions:

        rewritten_question = rewrite_query(
            rewriting_chain,
            question
        )

        print("\nOriginal Question:")
        print(question)

        print("\nRewritten Search Query:")
        print(rewritten_question)

        print("-" * 60)


if __name__ == "__main__":
    main()
