
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from app.llm_router import (
    initialize_router,
    classify_with_llm
)


# --------------------------------------------------
# STEP 1: Shared graph state
# --------------------------------------------------

class QuestionState(TypedDict):
    question: str
    category: str
    reasoning: str
    response: str


# --------------------------------------------------
# STEP 2: Initialize router
# --------------------------------------------------

router = initialize_router()


# --------------------------------------------------
# STEP 3: LLM classification node
# --------------------------------------------------

def classify_question(state: QuestionState):

    print("\n[LLM Router] Classifying question...")

    result = classify_with_llm(
        router,
        state["question"]
    )

    print("Selected category:", result.category)

    return {
        "category": result.category,
        "reasoning": result.reasoning
    }


# --------------------------------------------------
# STEP 4: Conditional routing function
# --------------------------------------------------

def route_question(state: QuestionState):

    return state["category"]


# --------------------------------------------------
# STEP 5: Technical node
# --------------------------------------------------

def technical_response(state: QuestionState):

    return {
        "response": (
            "This question will be handled "
            "by the technical knowledge workflow."
        )
    }


# --------------------------------------------------
# STEP 6: General node
# --------------------------------------------------

def general_response(state: QuestionState):

    return {
        "response": (
            "This question will be handled "
            "by the general assistant workflow."
        )
    }


# --------------------------------------------------
# STEP 7: Construct graph
# --------------------------------------------------

workflow = StateGraph(QuestionState)

workflow.add_node("classify", classify_question)

workflow.add_node(
    "technical_response",
    technical_response
)

workflow.add_node(
    "general_response",
    general_response
)


workflow.add_edge(START, "classify")

workflow.add_conditional_edges(
    "classify",
    route_question,
    {
        "technical": "technical_response",
        "general": "general_response"
    }
)

workflow.add_edge("technical_response", END)
workflow.add_edge("general_response", END)


# --------------------------------------------------
# STEP 8: Compile
# --------------------------------------------------

app = workflow.compile()


# --------------------------------------------------
# STEP 9: Run
# --------------------------------------------------

if __name__ == "__main__":

    while True:

        question = input("\nAsk something (or exit): ")

        if question.strip().lower() == "exit":
            break

        if not question.strip():
            continue

        result = app.invoke({
            "question": question
        })

        print("\n========== FINAL RESULT ==========")
        print("Question:", result["question"])
        print("Category:", result["category"])
        print("Reasoning:", result["reasoning"])
        print("Response:", result["response"])
