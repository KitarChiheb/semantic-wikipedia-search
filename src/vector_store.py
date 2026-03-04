"""
vector_store.py — Chroma vector database with educational metric comparisons

DISTANCE METRICS EXPLAINED:

1. COSINE SIMILARITY (default for embeddings)
   Formula: cos(θ) = (A·B) / (||A|| × ||B||)
   Range: -1 to 1 (1 = identical direction)
   Why: Ignores magnitude, focuses on direction (meaning)
   
   Visual:
        y
        │  A •
        │   ╱ θ  (small angle = high similarity)
        │  ╱
        │ ╱
        │╱_______ B •
        └────────────> x

2. L2 DISTANCE (Euclidean)
   Formula: √(Σ(aᵢ - bᵢ)²)
   Range: 0 to ∞ (0 = identical)
   Why: Measures straight-line distance
   Problem: Sensitive to vector magnitude (length)

3. DOT PRODUCT (Inner Product)
   Formula: Σ(aᵢ × bᵢ)
   Range: -∞ to ∞
   Why: If vectors normalized, equivalent to cosine (faster)
   Use: When embeddings are pre-normalized to unit length

CHROMA DB ARCHITECTURE:
  Chroma uses HNSW (Hierarchical Navigable Small World) indexing:
  - Approximate Nearest Neighbor (ANN) search
  - Fast queries even with millions of vectors
  - Configurable accuracy vs speed trade-off
  
  HNSW VISUALIZATION:
      ┌─Level 2─┐
      │    •    │ ← Few long-range connections
      │   / \   │
      └─Level 1─┘
      │  •   •  │ ← Medium-range connections  
      │ /|\\ /| │
      └─Level 0─┘
      │•••••••••│ ← Many local connections
      └───────────┘

WHY CHROMA FOR THIS DEMO:
  - Local, no API keys needed
  - Built-in HNSW indexing (production-ready)
  - Easy metadata handling
  - Multiple distance metrics supported
"""

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
import numpy as np
from typing import List, Dict, Any, Optional
import time
from pathlib import Path
import json


class VectorStore:
    """
    Chroma vector database with educational metric comparisons.
    
    DESIGN PHILOSOPHY:
      - Wrap Chroma with educational explanations
      - Compare different distance metrics
      - Show what's happening under the hood
      - Demonstrate production best practices
    """
    
    def __init__(self, persist_directory: str = "chroma_db"):
        print(f"🗄️  Initializing Chroma vector database...")
        print(f"📁 Storage location: {persist_directory}")
        
        # Configure Chroma with local storage
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,  # No telemetry for educational demo
                allow_reset=True  # Allow database reset for testing
            )
        )
        
        print(f"✅ Chroma client initialized")
        print(f"🔧 Index type: HNSW (Hierarchical Navigable Small World)")
        print(f"⚡ Query type: Approximate Nearest Neighbor (ANN)")
    
    def create_collection(self, name: str, distance_metric: str = "cosine") -> chromadb.Collection:
        """
        Create a Chroma collection with specified distance metric.
        
        DISTANCE METRICS SUPPORTED:
          - "cosine": Cosine similarity (default for embeddings)
          - "l2": Euclidean distance  
          - "ip": Inner product (dot product)
        
        EDUCATIONAL NOTE:
          Each metric produces different search results.
          We'll compare them to see which works best!
        """
        print(f"📋 Creating collection: {name}")
        print(f"📏 Distance metric: {distance_metric}")
        
        # Validate metric choice
        valid_metrics = ["cosine", "l2", "ip"]
        if distance_metric not in valid_metrics:
            raise ValueError(f"Invalid metric: {distance_metric}. Use: {valid_metrics}")
        
        # Delete existing collection if it exists
        try:
            self.client.delete_collection(name)
            print(f"🗑️  Deleted existing collection: {name}")
        except:
            pass  # Collection doesn't exist
        
        # Create new collection
        collection = self.client.create_collection(
            name=name,
            metadata={"hnsw:space": distance_metric}
        )
        
        print(f"✅ Collection created successfully!")
        print(f"📊 Collection info:")
        print(f"   - Name: {collection.name}")
        print(f"   - ID: {collection.id}")
        print(f"   - Distance metric: {distance_metric}")
        
        return collection
    
    def add_documents(self, collection: chromadb.Collection, chunks: List[Dict], 
                     embeddings: np.ndarray, batch_size: int = 100):
        """
        Add documents and embeddings to Chroma collection.
        
        BATCHING STRATEGY:
          - Add documents in batches to avoid memory issues
          - Show progress for large datasets
          - Handle errors gracefully
        
        METADATA ENRICHMENT:
          Each document gets rich metadata for better search:
          - Article title and URL
          - Section information
          - Chunk position
          - Text statistics
        """
        print(f"📝 Adding {len(chunks)} documents to collection...")
        print(f"📦 Batch size: {batch_size}")
        print(f"📏 Embedding dimensions: {embeddings.shape[1]}")
        
        # Prepare data for Chroma
        ids = [f"doc_{i:06d}" for i in range(len(chunks))]
        documents = [chunk["text"] for chunk in chunks]
        
        # Prepare metadata (Chroma requires all metadata to be serializable)
        metadatas = []
        for i, chunk in enumerate(chunks):
            metadata = {
                "article_title": chunk.get("article_title", "Unknown"),
                "article_url": chunk.get("article_url", ""),
                "section": chunk.get("section", "Unknown"),
                "chunk_index": chunk.get("chunk_index", i),
                "char_count": chunk.get("char_count", len(chunk["text"])),
                "paragraph_count": chunk.get("paragraph_count", 1),
                "chunk_position": chunk.get("chunk_position", i + 1),
                "total_chunks": chunk.get("total_chunks", len(chunks))
            }
            metadatas.append(metadata)
        
        # Add in batches
        start_time = time.time()
        
        for i in range(0, len(chunks), batch_size):
            end_idx = min(i + batch_size, len(chunks))
            
            batch_ids = ids[i:end_idx]
            batch_docs = documents[i:end_idx]
            batch_embeddings = embeddings[i:end_idx].tolist()
            batch_metadatas = metadatas[i:end_idx]
            
            collection.add(
                ids=batch_ids,
                documents=batch_docs,
                embeddings=batch_embeddings,
                metadatas=batch_metadatas
            )
            
            # Progress update
            progress = (end_idx / len(chunks)) * 100
            print(f"   Progress: {progress:.1f}% ({end_idx}/{len(chunks)})")
        
        elapsed_time = time.time() - start_time
        
        print(f"✅ Documents added successfully!")
        print(f"⏱️  Time taken: {elapsed_time:.1f} seconds")
        print(f"⚡ Speed: {len(chunks)/elapsed_time:.1f} docs/second")
        
        # Verify collection
        collection_count = collection.count()
        print(f"📊 Collection count: {collection_count}")
        
        if collection_count != len(chunks):
            print(f"⚠️  Warning: Expected {len(chunks)}, got {collection_count}")
    
    def search(self, collection: chromadb.Collection, query: str, 
               k: int = 5, include_metadata: bool = True) -> List[Dict]:
        """
        Search the vector database for similar documents.
        
        SEARCH PROCESS:
          1. Embed the query text (same model as documents)
          2. Find k most similar vectors using ANN
          3. Return documents with similarity scores
          4. Include rich metadata for result display
        
        RETURNS:
          [
            {
              "id": "doc_000123",
              "text": "Neural networks learn through...",
              "metadata": {...},
              "score": 0.89,
              "rank": 1
            },
            ...
          ]
        """
        print(f"🔍 Searching for: \"{query}\"")
        print(f"📊 Top-k results: {k}")
        
        start_time = time.time()
        
        # Perform search
        results = collection.query(
            query_texts=[query],
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )
        
        elapsed_time = time.time() - start_time
        
        # Format results
        formatted_results = []
        
        for i in range(len(results["ids"][0])):
            result = {
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i] if include_metadata else {},
                "score": results["distances"][0][i],
                "rank": i + 1
            }
            formatted_results.append(result)
        
        print(f"✅ Search completed in {elapsed_time:.3f} seconds")
        
        return formatted_results
    
    def compare_distance_metrics(self, query_texts: List[str], 
                               chunks: List[Dict], embeddings: np.ndarray) -> Dict[str, List[Dict]]:
        """
        Educational comparison of different distance metrics.
        
        PURPOSE:
          Show how cosine, L2, and dot product produce
          different search results and why cosine is usually best.
        
        METHODOLOGY:
          1. Create identical collections with different metrics
          2. Run same queries on each
          3. Compare results and explain differences
        """
        print(f"🔬 COMPARING DISTANCE METRICS")
        print("=" * 60)
        print(f"📝 Test queries: {len(query_texts)}")
        print(f"📊 Documents: {len(chunks)}")
        print()
        
        metrics = ["cosine", "l2", "ip"]
        collections = {}
        results = {}
        
        # Create collections with different metrics
        for metric in metrics:
            print(f"📋 Creating {metric} collection...")
            collection_name = f"test_{metric}"
            collections[metric] = self.create_collection(collection_name, metric)
            
            # Add same data to each collection
            self.add_documents(collections[metric], chunks, embeddings, batch_size=50)
        
        # Test each metric with same queries
        for metric in metrics:
            print(f"\n🔍 Testing {metric.upper()} metric:")
            print("-" * 40)
            
            results[metric] = []
            
            for query in query_texts:
                search_results = self.search(collections[metric], query, k=3)
                results[metric].append({
                    "query": query,
                    "results": search_results
                })
                
                # Show top result
                if search_results:
                    top_result = search_results[0]
                    print(f"   Query: \"{query}\"")
                    print(f"   Top result: {top_result['metadata']['article_title']} (score: {top_result['score']:.3f})")
        
        # Educational analysis
        print(f"\n🎓 METRIC COMPARISON ANALYSIS:")
        print("=" * 60)
        
        for i, query in enumerate(query_texts):
            print(f"\n📝 Query: \"{query}\"")
            print("-" * 50)
            
            for metric in metrics:
                top_result = results[metric][i]["results"][0] if results[metric][i]["results"] else None
                if top_result:
                    title = top_result["metadata"]["article_title"]
                    score = top_result["score"]
                    
                    if metric == "cosine":
                        interpretation = "🟢" if score > 0.7 else "🟡" if score > 0.4 else "🔴"
                    elif metric == "l2":
                        interpretation = "🟢" if score < 0.5 else "🟡" if score < 1.0 else "🔴"
                    else:  # ip
                        interpretation = "🟢" if score > 0.7 else "🟡" if score > 0.3 else "🔴"
                    
                    print(f"   {metric.upper():8s}: {title[:30]:30s} ({score:.3f}) {interpretation}")
        
        # Clean up test collections
        for metric in metrics:
            try:
                self.client.delete_collection(f"test_{metric}")
            except:
                pass
        
        return results
    
    def get_collection_stats(self, collection: chromadb.Collection) -> Dict:
        """
        Get detailed statistics about a collection.
        
        STATS INCLUDE:
          - Document count
          - Embedding dimensions
          - Memory usage
          - Index information
        """
        print(f"📊 Collection Statistics")
        print("=" * 40)
        
        # Basic stats
        count = collection.count()
        
        # Get a sample to infer embedding dimensions
        sample = collection.peek(limit=1)
        embedding_dim = len(sample["embeddings"][0]) if sample["embeddings"] else 0
        
        stats = {
            "name": collection.name,
            "count": count,
            "embedding_dim": embedding_dim,
            "id": str(collection.id)
        }
        
        print(f"📋 Name: {stats['name']}")
        print(f"📊 Count: {stats['count']:,} documents")
        print(f"📏 Dimensions: {stats['embedding_dim']}")
        print(f"🆔 ID: {stats['id']}")
        
        return stats
    
    def export_collection(self, collection: chromadb.Collection, output_path: str = "collection_export.json"):
        """
        Export collection data for backup or analysis.
        
        USE CASES:
          - Backup important collections
          - Analyze embedding distributions
          - Share datasets with others
          - Debug search quality issues
        """
        print(f"💾 Exporting collection data...")
        
        # Get all data
        all_data = collection.get(include=["documents", "metadatas", "embeddings"])
        
        export_data = {
            "collection_info": self.get_collection_stats(collection),
            "export_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_documents": len(all_data["ids"]),
            "data": {
                "ids": all_data["ids"],
                "documents": all_data["documents"],
                "metadatas": all_data["metadatas"],
                "embeddings": all_data["embeddings"]
            }
        }
        
        # Save to file
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        file_size = output_file.stat().st_size / 1024 / 1024
        print(f"✅ Exported {len(all_data['ids'])} documents")
        print(f"💾 File size: {file_size:.1f} MB")
        print(f"📁 Saved to: {output_file.absolute()}")


def demo_chroma_basics():
    """
    Educational demonstration of Chroma DB basics.
    
    PURPOSE:
      Show how vector databases work with a simple example
      before diving into the full Wikipedia dataset.
    """
    print("🎓 CHROMA DB BASICS DEMO")
    print("=" * 60)
    
    # Initialize vector store
    vector_store = VectorStore("demo_chroma_db")
    
    # Sample documents
    sample_docs = [
        "Machine learning uses algorithms to find patterns in data",
        "Neural networks are inspired by biological brain structures", 
        "Deep learning uses multiple layers to extract features",
        "Natural language processing helps computers understand text",
        "Computer vision enables machines to interpret images",
        "Baking requires mixing ingredients and applying heat"
    ]
    
    # Create sample embeddings (using simple approach for demo)
    print(f"📝 Creating sample embeddings...")
    
    # For demo, we'll use simple hash-based embeddings
    # In real usage, we'd use sentence-transformers
    def simple_embedding(text: str) -> np.ndarray:
        """Simple hash-based embedding for demo purposes"""
        # Create 384-dimensional vector based on text hash
        np.random.seed(hash(text) % 2**32)
        return np.random.randn(384).astype(np.float32)
    
    embeddings = np.array([simple_embedding(doc) for doc in sample_docs])
    
    # Create collection
    collection = vector_store.create_collection("demo_collection", "cosine")
    
    # Add documents
    chunks = [{"text": doc, "article_title": f"Sample {i+1}"} for i, doc in enumerate(sample_docs)]
    vector_store.add_documents(collection, chunks, embeddings)
    
    # Test search
    print(f"\n🔍 Testing semantic search:")
    query = "how do machines learn from data"
    results = vector_store.search(collection, query, k=3)
    
    for result in results:
        print(f"   {result['rank']}. {result['text'][:50]}... (score: {result['score']:.3f})")
    
    # Show collection stats
    vector_store.get_collection_stats(collection)
    
    print(f"\n🎓 KEY TAKEAWAYS:")
    print(f"   • Vector databases store text as numerical embeddings")
    print(f"   • Search finds similar vectors, not exact text matches")
    print(f"   • Cosine similarity measures semantic direction")
    print(f"   • HNSW indexing enables fast approximate search")


if __name__ == "__main__":
    # Run educational demo
    demo_chroma_basics()
    
    print("\n" + "="*60)
    print("🚀 Ready to build Wikipedia vector database!")
    print("Run: python ingest.py to create the full semantic search system")
    print("="*60)
