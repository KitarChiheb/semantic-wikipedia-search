"""
Semantic Wikipedia Search Package

This package demonstrates vector database concepts through a practical
semantic search system built on Wikipedia articles.

EDUCATIONAL GOAL:
    - Understand how text becomes searchable vectors
    - Compare similarity metrics (cosine vs dot product vs L2)
    - See why semantic search beats keyword search
    - Learn vector database indexing strategies

ARCHITECTURE:
    Articles → Chunks → Embeddings → Vector DB → Semantic Search
    
Each module teaches a specific concept:
    - wikipedia_fetcher.py: Data acquisition and API handling
    - chunker.py: Text preprocessing for optimal embeddings
    - embedder.py: Vector space representation and visualization
    - vector_store.py: Indexing and similarity metrics
    - similarity_demo.py: Mathematical foundations

WHY THIS MATTERS:
    Vector databases are the foundation of modern AI search.
    Understanding these concepts prepares you for production RAG systems,
    semantic recommendation engines, and AI-powered applications.
"""

__version__ = "1.0.0"
__author__ = "Vector Database Learning Project"
