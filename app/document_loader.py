"""
Document Loader

Responsible for loading documents
and converting them into LangChain Document objects.
"""

from pathlib import Path

from langchain_community.document_loaders import (
    TextLoader,
    DirectoryLoader
)


def load_single_text_file(file_path: str):

    """
    Load one text file.
    """

    loader = TextLoader(
        file_path,
        encoding="utf-8"
    )

    documents = loader.load()

    return documents


def load_documents_from_directory(directory_path: str):

    """
    Load all TXT files from a directory.
    """

    loader = DirectoryLoader(
        path=directory_path,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={
            "encoding": "utf-8"
        },
        show_progress=True,
        use_multithreading=False
    )

    documents = loader.load()

    return documents


def inspect_documents(documents):

    """
    Display document information.
    """

    print("\nDOCUMENT LOADING RESULTS")
    print("--------------------------------------")

    print("Total documents:", len(documents))

    for index, document in enumerate(documents, start=1):

        print(f"\nDocument {index}")

        print("Source:", document.metadata.get("source"))

        print("Content length:", len(document.page_content))

        print("Content preview:")
        print(document.page_content[:200])