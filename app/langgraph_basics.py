
from typing import TypedDict

from langgraph.graph import StateGraph, START, END


# --------------------------------------------------
# STEP 1: Define the shared workflow state
# --------------------------------------------------

class WorkflowState(TypedDict):
    question: str
    normalized_question: str
    response: str


# --------------------------------------------------
# STEP 2: Define Node 1
# Normalize the user's question
# --------------------------------------------------

def normalize_question(state: WorkflowState):
    question = state["question"]

    normalized = question.strip().lower()

    print("\n[Node 1] Normalizing question...")

    return {
        "normalized_question": normalized
    }


# --------------------------------------------------
# STEP 3: Define Node 2
# Generate a simple response
# --------------------------------------------------

def generate_response(state: WorkflowState):

    question = state["normalized_question"]

    print("[Node 2] Generating response...")

    response = (
        f"You asked: {question}. "
        "Your LangGraph workflow is working!"
    )

    return {
        "response": response
    }


# --------------------------------------------------
# STEP 4: Create the graph
# --------------------------------------------------

workflow = StateGraph(WorkflowState)


# Register nodes
workflow.add_node("normalize", normalize_question)
workflow.add_node("generate", generate_response)


# Define execution flow
workflow.add_edge(START, "normalize")
workflow.add_edge("normalize", "generate")
workflow.add_edge("generate", END)


# --------------------------------------------------
# STEP 5: Compile the graph
# --------------------------------------------------

app = workflow.compile()


# --------------------------------------------------
# STEP 6: Execute the graph
# --------------------------------------------------

if __name__ == "__main__":

    initial_state = {
        "question": "   WHAT IS LANGGRAPH?   "
    }

    result = app.invoke(initial_state)

    print("\n========== FINAL RESULT ==========")
    print(result)
