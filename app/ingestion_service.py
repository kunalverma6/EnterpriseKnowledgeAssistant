
"""
Enterprise Knowledge Assistant

Lesson 8:
Idempotent and Incremental Document Ingestion
"""

import hashlib
import uuid

from pathlib import Path

from dotenv import load_dotenv
import os

from sqlalchemy import create_engine, text

from app.text_splitter import split_documents


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

REGISTRY_TABLE = "document_ingestion_state"


# --------------------------------------------------
# STEP 1: INITIALIZE DATABASE REGISTRY
# --------------------------------------------------

def initialize_ingestion_registry(engine):
    """
    Creates a separate table to track processed documents.

    This table stores:
    - Document source path
    - SHA256 content hash
    - Last successful ingestion timestamp
    """

    create_table_query = text(f"""
        CREATE TABLE IF NOT EXISTS {REGISTRY_TABLE}
        (
            source_path TEXT PRIMARY KEY,
            content_hash VARCHAR(64) NOT NULL,
            updated_at TIMESTAMPTZ DEFAULT NOW()
        );
    """)

    with engine.begin() as connection:
        connection.execute(create_table_query)


# --------------------------------------------------
# STEP 2: CALCULATE DOCUMENT HASH
# --------------------------------------------------

def calculate_file_hash(file_path):
    """
    Calculates SHA256 using the original file bytes.

    If even one byte changes, the hash will normally change.
    """

    file_content = Path(file_path).read_bytes()

    return hashlib.sha256(file_content).hexdigest()


# --------------------------------------------------
# STEP 3: GENERATE DETERMINISTIC CHUNK IDs
# --------------------------------------------------

def generate_chunk_id(source_path, chunk_index):
    """
    Generates a stable UUID for each document chunk.

    Same source path + same chunk position = same UUID.

    This allows PGVectorStore to update an existing record
    instead of inserting another record.
    """

    stable_source = str(
        Path(source_path).resolve()
    ).casefold()

    unique_value = f"{stable_source}:{chunk_index}"

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            unique_value
        )
    )


# --------------------------------------------------
# STEP 4: CHECK DOCUMENT REGISTRY
# --------------------------------------------------

def get_existing_document_hash(engine, source_path):

    query = text(f"""
        SELECT content_hash
        FROM {REGISTRY_TABLE}
        WHERE source_path = :source_path
    """)

    with engine.connect() as connection:

        result = connection.execute(
            query,
            {"source_path": source_path}
        ).scalar_one_or_none()

    return result


# --------------------------------------------------
# STEP 5: REMOVE OBSOLETE CHUNKS
# --------------------------------------------------

def remove_obsolete_chunks(
    engine,
    vector_store,
    source_path,
    current_chunk_ids
):
    """
    Removes old chunks that no longer exist.

    Example:

    Old document: 5 chunks
    Updated document: 3 chunks

    First 3 chunks get updated using stable IDs.
    Remaining 2 old chunks are deleted.
    """

    query = text("""
        SELECT langchain_id
        FROM enterprise_knowledge_chunks
        WHERE langchain_metadata ->> 'source' = :source_path
    """)

    with engine.connect() as connection:

        existing_ids = connection.execute(
            query,
            {"source_path": source_path}
        ).scalars().all()

    current_ids = set(current_chunk_ids)

    obsolete_ids = [
        str(record_id)
        for record_id in existing_ids
        if str(record_id) not in current_ids
    ]

    if obsolete_ids:

        vector_store.delete(
            ids=obsolete_ids
        )

    return len(obsolete_ids)


# --------------------------------------------------
# STEP 6: UPDATE DOCUMENT REGISTRY
# --------------------------------------------------

def update_document_registry(
    engine,
    source_path,
    content_hash
):

    query = text(f"""
        INSERT INTO {REGISTRY_TABLE}
        (
            source_path,
            content_hash,
            updated_at
        )
        VALUES
        (
            :source_path,
            :content_hash,
            NOW()
        )
        ON CONFLICT (source_path)
        DO UPDATE SET
            content_hash = EXCLUDED.content_hash,
            updated_at = NOW();
    """)

    with engine.begin() as connection:

        connection.execute(
            query,
            {
                "source_path": source_path,
                "content_hash": content_hash
            }
        )


# --------------------------------------------------
# STEP 7: MAIN INGESTION PIPELINE
# --------------------------------------------------

def ingest_documents(vector_store, documents):

    if not DATABASE_URL:
        raise ValueError(
            "DATABASE_URL is missing from .env"
        )

    if not documents:
        print("No documents available for ingestion.")
        return {}

    engine = create_engine(DATABASE_URL)

    try:

        initialize_ingestion_registry(engine)

        # Group loaded documents by their source file.

        documents_by_source = {}

        for document in documents:

            source_path = document.metadata.get("source")

            if not source_path:
                raise ValueError(
                    "Document is missing source metadata."
                )

            documents_by_source.setdefault(
                source_path,
                []
            ).append(document)

        # Track ingestion statistics.

        statistics = {
            "documents_processed": 0,
            "documents_skipped": 0,
            "chunks_added_or_updated": 0,
            "obsolete_chunks_deleted": 0
        }

        # Process each source file independently.

        for source_path, source_documents in documents_by_source.items():

            print(f"\nProcessing: {source_path}")

            # 1. Calculate file hash.

            current_hash = calculate_file_hash(
                source_path
            )

            # 2. Check whether the file has changed.

            existing_hash = get_existing_document_hash(
                engine,
                source_path
            )

            if existing_hash == current_hash:

                print("Document unchanged. Skipping ingestion.")

                statistics["documents_skipped"] += 1

                continue

            if existing_hash is None:
                print("New document detected.")
            else:
                print("Document modification detected.")

            # 3. Split the current document into chunks.

            chunks = split_documents(
                source_documents
            )

            print("Chunks generated:", len(chunks))

            # 4. Generate stable IDs and enrich metadata.

            chunk_ids = []

            for index, chunk in enumerate(chunks):

                chunk_id = generate_chunk_id(
                    source_path,
                    index
                )

                chunk_ids.append(chunk_id)

                chunk.metadata["chunk_index"] = index

                chunk.metadata["document_hash"] = current_hash

            # 5. Insert or update vectors.

            if chunks:

                vector_store.add_documents(
                    documents=chunks,
                    ids=chunk_ids
                )

            # 6. Delete obsolete chunks.

            deleted_count = remove_obsolete_chunks(
                engine,
                vector_store,
                source_path,
                chunk_ids
            )

            # 7. Update registry only after vector operations succeed.

            update_document_registry(
                engine,
                source_path,
                current_hash
            )

            statistics["documents_processed"] += 1

            statistics["chunks_added_or_updated"] += len(chunks)

            statistics["obsolete_chunks_deleted"] += deleted_count

            print("Ingestion completed.")
            print("Chunks added/updated:", len(chunks))
            print("Obsolete chunks deleted:", deleted_count)

        return statistics

    finally:

        engine.dispose()
