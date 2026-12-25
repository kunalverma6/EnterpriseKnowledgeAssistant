
from typing import TypedDict

from langgraph.graph import StateGraph, START, END


# --------------------------------------------------
# STEP 1: Define shared workflow state
# --------------------------------------------------

class QuestionState(TypedDict):
    question: str
    category: str
    response: str


# --------------------------------------------------
# STEP 2: Question classification node
# --------------------------------------------------

def classify_question(state: QuestionState):

    question = state["question"].lower()

    print("\n[Node] Classifying question...")

    technical_keywords = [
        "python",
        "programming",
        "api",
        "database",
        "cloud",
        "machine learning",
        "rag",
        "langchain",
        "langgraph",
        "code"
    ]

    is_technical = any(
        keyword in question
        for keyword in technical_keywords
    )

    category = "technical" if is_technical else "general"

    print(f"Category identified: {category}")

    return {
        "category": category
    }


# --------------------------------------------------
# STEP 3: Define routing function
# --------------------------------------------------

def route_question(state: QuestionState):

    if state["category"] == "technical":
        return "technical"

    return "general"


# --------------------------------------------------
# STEP 4: Technical response node
# --------------------------------------------------

def technical_response(state: QuestionState):

    print("[Node] Executing technical response...")

    return {
        "response": (
            "This is a technical question. "
            "It should be handled by a technical knowledge workflow."
        )
    }


# --------------------------------------------------
# STEP 5: General response node
# --------------------------------------------------

def general_response(state: QuestionState):

    print("[Node] Executing general response...")

    return {
        "response": (
            "This is a general question. "
            "It should be handled by a general assistant workflow."
        )
    }


# --------------------------------------------------
# STEP 6: Build graph
# --------------------------------------------------

workflow = StateGraph(QuestionState)

workflow.add_node("classify", classify_question)
workflow.add_node("technical_response", technical_response)
workflow.add_node("general_response", general_response)


# Start -> Classification
workflow.add_edge(START, "classify")


# Classification -> Conditional routing
workflow.add_conditional_edges(
    "classify",
    route_question,
    {
        "technical": "technical_response",
        "general": "general_response"
    }
)


# Both branches -> END
workflow.add_edge("technical_response", END)
workflow.add_edge("general_response", END)


# --------------------------------------------------
# STEP 7: Compile graph
# --------------------------------------------------

app = workflow.compile()


# --------------------------------------------------
# STEP 8: Execute
# --------------------------------------------------

if __name__ == "__main__":

    while True:

        question = input(
            "\nEnter question (or 'exit'): "
        )

        if question.strip().lower() == "exit":
            break

        if not question.strip():
            continue

        result = app.invoke({
            "question": question
        })

        print("\n========== RESULT ==========")
        print("Category:", result["category"])
        print("Response:", result["response"])
