
from typing import Literal

from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama


# --------------------------------------------------
# STEP 1: Define the expected LLM output
# --------------------------------------------------

class QuestionRoute(BaseModel):

    category: Literal["technical", "general"] = Field(
        description=(
            "Choose technical for programming, software, "
            "cloud, databases, AI, RAG and engineering questions. "
            "Choose general for other questions."
        )
    )

    reasoning: str = Field(
        description="Briefly explain why this category was selected."
    )


# --------------------------------------------------
# STEP 2: Initialize the Ollama model
# --------------------------------------------------

def initialize_router():

    model = ChatOllama(
        model="qwen3.5:0.8b",
        base_url="http://localhost:11434",
        temperature=0,
        num_predict=128,
        num_ctx=2048,
        reasoning=False
    )

    # Ask the model to produce structured output.
    structured_model = model.with_structured_output(
        QuestionRoute,
        method="json_schema"
    )

    return structured_model


# --------------------------------------------------
# STEP 3: Classify a question
# --------------------------------------------------

def classify_with_llm(router, question: str):

    result = router.invoke(
        f"""
        Classify the following user question.

        Question:
        {question}

        Select exactly one category:
        - technical
        - general
        """
    )

    return result
