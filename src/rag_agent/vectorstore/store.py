"""
store.py
========
ChromaDB vector store management.

Handles all interactions with the persistent ChromaDB collection:
initialisation, ingestion, duplicate detection, and retrieval.

PEP 8 | OOP | Single Responsibility
"""
from __future__ import annotations

import chromadb
from pathlib import Path
import hashlib

from loguru import logger

from rag_agent.agent.state import (
    ChunkMetadata,
    DocumentChunk,
    IngestionResult,
    RetrievedChunk,
)
from rag_agent.config import EmbeddingFactory, Settings, get_settings


class VectorStoreManager:
    """
    Manages the ChromaDB persistent vector store for the corpus.

    All corpus ingestion and retrieval operations pass through this class.
    It is the single point of contact between the application and ChromaDB.

    Parameters
    ----------
    settings : Settings, optional
        Application settings. Uses get_settings() singleton if not provided.

    Example
    -------
    >>> manager = VectorStoreManager()
    >>> result = manager.ingest(chunks)
    >>> print(f"Ingested: {result.ingested}, Skipped: {result.skipped}")
    >>>
    >>> chunks = manager.query("explain the vanishing gradient problem", k=4)
    >>> for chunk in chunks:
    ...     print(chunk.to_citation(), chunk.score)
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._embeddings = EmbeddingFactory(self._settings).create()
        self._client = None
        self._collection = None
        self._initialise()

    # -----------------------------------------------------------------------
    # Initialisation
    # -----------------------------------------------------------------------

    def _initialise(self) -> None:
        try:
            db_path = Path(self._settings.chroma_db_path)
            db_path.mkdir(parents=True, exist_ok=True)

            self._client = chromadb.PersistentClient(path=str(db_path))
            self._collection = self._client.get_or_create_collection(
                name=self._settings.chroma_collection_name,
                metadata={"hnsw:space": "cosine"},
            )

            logger.info(
                f"ChromaDB initialised: {self._settings.chroma_collection_name}"
            )

        except Exception as e:
            raise RuntimeError(f"Failed to initialise ChromaDB: {e}") from e
    
    
    
        # 1. Ensure Path(self._settings.chroma_db_path).mkdir(parents=True, exist_ok=True)
        # 2. chromadb.PersistentClient(path=self._settings.chroma_db_path)
        # 3. client.get_or_create_collection(
        #        name=self._settings.chroma_collection_name,
        #        metadata={"hnsw:space": "cosine"}   # cosine similarity
        #    )
        # 4. Log successful initialisation with collection name and item count
        

    # -----------------------------------------------------------------------
    # Duplicate Detection
    # -----------------------------------------------------------------------

    @staticmethod
    def generate_chunk_id(source: str, chunk_text: str) -> str:
        """
        Generate a deterministic chunk ID from source filename and content.

        Using a content hash ensures two uploads of the same file produce
        the same IDs, making duplicate detection reliable regardless of
        filename changes.

        Parameters
        ----------
        source : str
            The source filename (e.g. 'lstm.md').
        chunk_text : str
            The full text content of the chunk.

        Returns
        -------
        str
            A 16-character hex string derived from SHA-256 of the inputs.
        """
        content = f"{source}::{chunk_text}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def check_duplicate(self, chunk_id: str) -> bool:
        result = self._collection.get(ids=[chunk_id])
        ids = result.get("ids", [])
        return len(ids) > 0  
    
        """
        Check whether a chunk with this ID already exists in the collection.

        Parameters
        ----------
        chunk_id : str
            The deterministic chunk ID to check.

        Returns
        -------
        bool
            True if the chunk already exists (duplicate). False otherwise.

        Interview talking point: content-addressed deduplication is more
        robust than filename-based deduplication because it detects identical
        content even when files are renamed or re-uploaded.
        """
        # TODO: implement
        # self._collection.get(ids=[chunk_id])
        # Return True if the result contains the ID, False otherwise
    

    # -----------------------------------------------------------------------
    # Ingestion
    # -----------------------------------------------------------------------

    def ingest(self, chunks: list[DocumentChunk]) -> IngestionResult:
        """
        Embed and store a list of DocumentChunks in ChromaDB.

        Checks each chunk for duplicates before embedding. Skips duplicates
        silently and records the count in the returned IngestionResult.
        """
        result = IngestionResult()
        batch_size = 100

        pending_chunks: list[DocumentChunk] = []

        def flush_batch(batch: list[DocumentChunk]) -> None:
            if not batch:
                return

            texts = [chunk.chunk_text for chunk in batch]
            embeddings = self._embeddings.embed_documents(texts)

            self._collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=embeddings,
                documents=texts,
                metadatas=[chunk.metadata.to_dict() for chunk in batch],
            )

        for chunk in chunks:
            try:
                if self.check_duplicate(chunk.chunk_id):
                    result.skipped += 1
                    continue

                pending_chunks.append(chunk)

                if len(pending_chunks) >= batch_size:
                    flush_batch(pending_chunks)
                    result.ingested += len(pending_chunks)
                    pending_chunks = []

            except Exception as e:
                logger.error(f"Error ingesting chunk {chunk.chunk_id}: {e}")
                result.errors += 1

        if pending_chunks:
            try:
                flush_batch(pending_chunks)
                result.ingested += len(pending_chunks)
            except Exception as e:
                logger.error(f"Error flushing final batch: {e}")
                result.errors += len(pending_chunks)

        logger.info(
            f"Ingestion complete — ingested: {result.ingested}, "
            f"skipped: {result.skipped}, errors: {result.errors}"
        )
        return result


        """
        Embed and store a list of DocumentChunks in ChromaDB.

        Checks each chunk for duplicates before embedding. Skips duplicates
        silently and records the count in the returned IngestionResult.

        Parameters
        ----------
        chunks : list[DocumentChunk]
            Prepared chunks with text and metadata. Use DocumentChunker
            to produce these from raw files.

        Returns
        -------
        IngestionResult
            Summary with counts of ingested, skipped, and errored chunks.

        Notes
        -----
        Embeds in batches of 100 to avoid memory issues with large corpora.
        Uses upsert (not add) so re-ingestion of modified content updates
        existing chunks rather than raising an error.

        Interview talking point: batch processing with a configurable
        batch size is a production pattern that prevents OOM errors when
        ingesting large document sets.
        """
        # TODO: implement
        # result = IngestionResult()
        # For each chunk:
        #   - check_duplicate(chunk.chunk_id) → if True, result.skipped += 1, continue
        #   - embed chunk.chunk_text using self._embeddings.embed_documents([chunk.chunk_text])
        #   - self._collection.upsert(
        #         ids=[chunk.chunk_id],
        #         embeddings=[embedding],
        #         documents=[chunk.chunk_text],
        #         metadatas=[chunk.metadata.to_dict()]
        #     )
        #   - result.ingested += 1
        # Log summary and return result


    # -----------------------------------------------------------------------
    # Retrieval
    # -----------------------------------------------------------------------

    def query(
        self,
        query_text: str,
        k: int | None = None,
        topic_filter: str | None = None,
        difficulty_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        
        k = k or self._settings.retrieval_k

        where_filter = None
        filters = {}

        if topic_filter:
            filters["topic"] = topic_filter
        if difficulty_filter:
            filters["difficulty"] = difficulty_filter

        if len(filters) == 1:
            where_filter = filters
        elif len(filters) > 1:
            where_filter = {"$and": [{k: v} for k, v in filters.items()]}

        query_embedding = self._embeddings.embed_query(query_text)

        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        retrieved = []

        ids = raw.get("ids", [[]])[0]
        documents = raw.get("documents", [[]])[0]
        metadatas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        for chunk_id, doc, meta, distance in zip(ids, documents, metadatas, distances):
            score = 1.0 - distance

            if score < self._settings.similarity_threshold:
                continue

            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    chunk_text=doc,
                    metadata=ChunkMetadata(**meta),
                    score=score,
                )
            )

        retrieved.sort(key=lambda c: c.score, reverse=True)

        return retrieved
        """
        Retrieve the top-k most relevant chunks for a query.

        Applies similarity threshold filtering — chunks below
        settings.similarity_threshold are excluded from results.

        Parameters
        ----------
        query_text : str
            The user query or rewritten query to retrieve against.
        k : int, optional
            Number of chunks to retrieve. Defaults to settings.retrieval_k.
        topic_filter : str, optional
            Restrict retrieval to a specific topic (e.g. 'LSTM').
            Maps to ChromaDB where-filter on metadata.topic.
        difficulty_filter : str, optional
            Restrict retrieval to a difficulty level.
            Maps to ChromaDB where-filter on metadata.difficulty.

        Returns
        -------
        list[RetrievedChunk]
            Chunks sorted by similarity score descending.
            Empty list if no chunks meet the similarity threshold.

        Interview talking point: returning an empty list (not hallucinating)
        when no relevant context exists is the hallucination guard. This is
        a critical production RAG pattern — the system must know what it
        does not know.
        """
        # TODO: implement
        # k = k or self._settings.retrieval_k
        # Build where_filter dict from topic_filter and difficulty_filter if provided
        # Embed query_text using self._embeddings.embed_query(query_text)
        # self._collection.query(
        #     query_embeddings=[query_embedding],
        #     n_results=k,
        #     where=where_filter,      # None if no filters
        #     include=["documents", "metadatas", "distances"]
        # )
        # Convert distances to similarity scores: score = 1 - distance (for cosine)
        # Filter out chunks below self._settings.similarity_threshold
        # Return list of RetrievedChunk objects sorted by score descending

    # -----------------------------------------------------------------------
    # Corpus Inspection
    # -----------------------------------------------------------------------


    def list_documents(self) -> list[dict]:
        result = self._collection.get(include=["metadatas"])
        metadatas = result.get("metadatas", [])

        sources: dict[str, dict] = {}
        for meta in metadatas:
            source = meta.get("source", "unknown")
            if source not in sources:
                sources[source] = {
                    "source": source,
                    "topic": meta.get("topic", ""),
                    "chunk_count": 0,
                }
            sources[source]["chunk_count"] += 1

        return sorted(sources.values(), key=lambda d: d["source"])
    
        """
        Return a list of all unique source documents in the collection.

        Used by the UI to populate the document viewer panel.

        Returns
        -------
        list[dict]
            Each item contains: source (str), topic (str), chunk_count (int).
        """
        # TODO: implement
        # Query all metadata from the collection
        # Group by metadata["source"] and count chunks per source
        # Return sorted list of dicts
        

    def get_document_chunks(self, source: str) -> list[DocumentChunk]:
        """
        Retrieve all chunks belonging to a specific source document.

        Used by the document viewer to display document content.

        Parameters
        ----------
        source : str
            The source filename to retrieve chunks for.

        Returns
        -------
        list[DocumentChunk]
            All chunks from this source.
        """
        result = self._collection.get(
            where={"source": source},
            include=["documents", "metadatas"],
        )

        chunks: list[DocumentChunk] = []

        for chunk_id, doc, meta in zip(
            result.get("ids", []),
            result.get("documents", []),
            result.get("metadatas", []),
        ):
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    chunk_text=doc,
                    metadata=ChunkMetadata(**meta),
                )
            )

        return chunks



    def get_collection_stats(self) -> dict:
        """
        Return summary statistics about the current collection.
        """
        result = self._collection.get(include=["metadatas"])
        metadatas = result.get("metadatas", [])

        topics = sorted(
            {
                meta.get("topic", "")
                for meta in metadatas
                if meta.get("topic")
            }
        )
        sources = sorted(
            {
                meta.get("source", "")
                for meta in metadatas
                if meta.get("source")
            }
        )

        bonus_topics = {"attention", "transformer", "bert", "gpt", "rag"}
        bonus_topics_present = any(topic.lower() in bonus_topics for topic in topics)

        return {
            "total_chunks": self._collection.count(),
            "topics": topics,
            "sources": sources,
            "bonus_topics_present": bonus_topics_present,
        }
    
        """
        Return summary statistics about the current collection.

        Used by the UI to show corpus health at a glance.

        Returns
        -------
        dict
            Keys: total_chunks, topics (list), sources (list),
            bonus_topics_present (bool).
        """
        # TODO: implement

    def delete_document(self, source: str) -> int:
        """
        Remove all chunks from a specific source document.

        Parameters
        ----------
        source : str
            Source filename to remove.

        Returns
        -------
        int
            Number of chunks deleted.
        """
        existing = self._collection.get(where={"source": source}, include=[])

        ids = existing.get("ids", [])
        deleted_count = len(ids)

        if deleted_count == 0:
            return 0

        self._collection.delete(where={"source": source})
        logger.info(f"Deleted {deleted_count} chunks for source: {source}")
        return deleted_count



    