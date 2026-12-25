
"""
Enterprise Knowledge Assistant

Lesson 9:
Query Rewriting
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# --------------------------------------------------
# STEP 1: CREATE QUERY REWRITING PROMPT
# --------------------------------------------------

def create_query_rewriting_prompt():

    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are a search query optimization assistant.

            Your job is to rewrite user questions into
            clear and effective search queries for a
            vector database.

            Rules:

            1. Preserve the original meaning.
            2. Do not answer the question.
            3. Do not invent facts.
            4. Expand ambiguous technical terminology
               only when the context makes it clear.
            5. Return only the rewritten search query.
            6. Keep the query concise.
            """
        ),

        (
            "human",
            """
            Original question:

            {question}

            Rewritten search query:
            """
        )

    ])

    return prompt


# --------------------------------------------------
# STEP 2: CREATE QUERY REWRITING CHAIN
# --------------------------------------------------

def create_query_rewriting_chain(model):

    prompt = create_query_rewriting_prompt()

    parser = StrOutputParser()

    rewriting_chain = prompt | model | parser

    return rewriting_chain


# --------------------------------------------------
# STEP 3: REWRITE A QUESTION
# --------------------------------------------------

def rewrite_query(rewriting_chain, question):

    if not question or not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    rewritten_question = rewriting_chain.invoke({
        "question": question
    })

    rewritten_question = rewritten_question.strip()

    # Safety fallback:
    # If the model returns an empty response,
    # preserve the original question.

    if not rewritten_question:

        return question

    return rewritten_question
