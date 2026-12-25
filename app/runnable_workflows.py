"""
Runnable Workflows

Lesson 4:
RunnablePassthrough
RunnableLambda
RunnableParallel
"""

from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough
)

from langchain_core.output_parsers import StrOutputParser

from app.prompt_templates import create_learning_prompt


def create_learning_workflow(model):

    # 1. Create our reusable prompt
    prompt = create_learning_prompt()

    # 2. Convert model output into a normal Python string
    parser = StrOutputParser()

    # 3. Create the basic LLM chain
    learning_chain = prompt | model | parser

    # 4. Create parallel processing branches
    parallel_workflow = RunnableParallel({

        # Preserve the original input
        "original_input": RunnablePassthrough(),

        # Extract and clean the topic
        "cleaned_topic": RunnableLambda(
            lambda data: data["topic"].strip()
        ),

        # Generate the AI explanation
        "explanation": learning_chain

    })

    # 5. Format the combined result
    def format_result(result):

        topic = result["cleaned_topic"]
        explanation = result["explanation"]

        return f"""
======================================
         LEARNING REPORT
======================================

TOPIC:
{topic}

AI EXPLANATION:
--------------------------------------
{explanation}

======================================
"""

    formatter = RunnableLambda(format_result)

    # 6. Combine everything into one workflow
    workflow = parallel_workflow | formatter

    return workflow