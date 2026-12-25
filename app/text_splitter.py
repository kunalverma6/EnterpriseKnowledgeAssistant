"""
Text Splitter

Responsible for dividing large documents
into smaller, overlapping chunks.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_text_splitter():

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=300,

        chunk_overlap=50,

        length_function=len,

        separators=[
            "\n\n",
            "\n",
            " ",
            ""
        ]

    )

    return splitter


def split_documents(documents):

    splitter = create_text_splitter()

    chunks = splitter.split_documents(documents)

    return chunks


def inspect_chunks(chunks):

    print("\nDOCUMENT CHUNKING RESULTS")
    print("--------------------------------------")

    print("Total chunks:", len(chunks))

    for index, chunk in enumerate(chunks, start=1):

        print(f"\nChunk {index}")

        print("Source:", chunk.metadata.get("source"))

        print("Chunk length:", len(chunk.page_content))

        print("Content:")
        print(chunk.page_content)