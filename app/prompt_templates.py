
"""
Prompt Templates

This module contains reusable prompts for our
Enterprise Knowledge Assistant.
"""

from langchain_core.prompts import ChatPromptTemplate


def create_learning_prompt():

    """
    Creates a reusable prompt for explaining
    technical concepts.
    """

    prompt = ChatPromptTemplate.from_messages([

        # System instruction: defines model behaviour.
        (
            "system",
            """
            You are a senior AI and software engineering instructor.

            Your responsibility is to teach technical concepts
            clearly and accurately.

            Follow these rules:

            1. Start with a clear definition.
            2. Explain why the concept is important.
            3. Explain how it works internally.
            4. Provide practical examples.
            5. Use simple language without losing technical accuracy.
            6. Highlight common mistakes where relevant.
            """
        ),

        # Human message: contains dynamic variables.
        (
            "human",
            """
            Explain the following topic:

            Topic: {topic}

            Experience level: {experience_level}

            Response format: {response_format}
            """
        )

    ])

    return prompt
