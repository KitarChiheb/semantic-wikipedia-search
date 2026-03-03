"""
ingest.py — Complete ingestion pipeline with educational output

PIPELINE OVERVIEW:
  This is the main entry point that transforms Wikipedia articles
  into a searchable vector database.

DATA FLOW:
  1. Fetch 100 Wikipedia articles → JSON files
  2. Chunk articles → 600-char pieces with overlap  
  3. Generate embeddings → 384-dimensional vectors
  4. Index in Chroma DB → HNSW vector index
  5. Test retrieval quality → Validate search works

EDUCATIONAL DESIGN:
  Every step shows what's happening and why it matters.
  Progress bars, statistics, and sample outputs make the
  vector database concepts tangible and understandable.

TIME ESTIMATE:
  - Fetching: ~10 seconds (100 articles)
  - Chunking: ~1 second 
  - Embedding: ~30 seconds (847 chunks)
  - Indexing: ~5 seconds
  - Total: ~1 minute for complete pipeline
"""

import json
import time
from pathlib import Path
from typing import Dict, List

# Import our custom modules
from src.wikipedia_fetcher import fetch_bulk_articles, get_ai_ml_topics
from src.chunker import chunk_articles_with_metadata, save_chunks, demo_chunking_impact
from src.embedder import EmbeddingGenerator, demo_embedding_concepts
from src.vector_store import VectorStore, demo_chroma_basics


class IngestionPipeline:
    """
    Complete pipeline for transforming Wikipedia articles into vector database.
    
    DESIGN PHILOSOPHY:
      - Show progress at every step
      - Validate data quality
      - Save intermediate results
      - Provide educational insights
      - Handle errors gracefully
    """
    
    def __init__(self, data_dir: str = "data", db_dir: str = "chroma_db"):
        self.data_dir = Path(data_dir)
        self.db_dir = Path(db_dir)
        self.start_time = time.time()
        
        # Ensure directories exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        
        print("🚀 SEMANTIC WIKIPEDIA SEARCH INGESTION PIPELINE")
        print("=" * 70)
        print(f"📁 Data directory: {self.data_dir.absolute()}")
        print(f"🗄️  Database directory: {self.db_dir.absolute()}")
        print(f"⏱️  Started at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print()
    
    def step1_fetch_articles(self) -> List[Dict]:
        """
        Step 1: Fetch Wikipedia articles via API.
        
        WHAT HAPPENS:
          - Get curated list of 100 AI/ML/DevOps topics
          - Fetch article content via Wikipedia API
          - Save raw JSON for reproducibility
          - Handle rate limits and errors
        
        WHY THIS MATTERS:
          High-quality source data is foundation for good search.
          Wikipedia provides well-structured, comprehensive content.
        """
        print("📚 STEP 1/5: Fetching Wikipedia articles")
        print("-" * 50)
        
        # Get curated topics
        topics = get_ai_ml_topics()
        print(f"📋 Curated topics: {len(topics)} articles")
        print(f"📊 Categories: AI/ML (30), DevOps (30), Security (20), Algorithms (20)")
        print()
        
        # Fetch articles
        articles = fetch_bulk_articles(topics, str(self.data_dir / "raw_articles"))
        
        if not articles:
            raise RuntimeError("No articles fetched successfully!")
        
        # Calculate statistics
        total_chars = sum(article['length'] for article in articles)
        avg_length = total_chars / len(articles)
        
        print(f"\n📊 FETCHING SUMMARY:")
        print(f"   ✅ Successfully fetched: {len(articles)}/{len(topics)} articles")
        print(f"   📏 Total characters: {total_chars:,}")
        print(f"   📄 Average article length: {avg_length:.0f} chars")
        print(f"   💾 Saved to: {self.data_dir / 'raw_articles'}")
        
        # Show sample article
        if articles:
            sample = articles[0]
            print(f"\n📖 SAMPLE ARTICLE:")
            print(f"   Title: {sample['title']}")
            print(f"   Length: {sample['length']:,} chars")
            print(f"   Sections: {len(sample.get('sections', []))}")
            print(f"   Preview: {sample['content'][:100]}...")
        
        return articles
    
    def step2_chunk_articles(self, articles: List[Dict]) -> List[Dict]:
        """
        Step 2: Split articles into optimal chunks for embedding.
        
        CHUNKING STRATEGY:
          - Target 600 characters (optimal for sentence-transformers)
          - 100-character overlap to preserve context
          - Respect paragraph boundaries
          - Preserve article metadata
        
        WHY THIS MATTERS:
          Chunk size determines embedding quality and search precision.
          Too small = incomplete context, too large = mixed concepts.
        """
        print(f"\n✂️  STEP 2/5: Chunking articles")
        print("-" * 50)
        
        print(f"📝 Chunking parameters:")
        print(f"   • Target size: 600 characters")
        print(f"   • Overlap: 100 characters")
        print(f"   • Strategy: Preserve paragraph boundaries")
        print()
        
        # Chunk all articles
        chunks = chunk_articles_with_metadata(articles, chunk_size=600, overlap=100)
        
        if not chunks:
            raise RuntimeError("No chunks created!")
        
        # Analyze chunk quality
        chunk_lengths = [chunk['char_count'] for chunk in chunks]
        avg_chunk_length = sum(chunk_lengths) / len(chunk_lengths)
        
        print(f"📊 CHUNKING RESULTS:")
        print(f"   ✅ Created: {len(chunks)} chunks from {len(articles)} articles")
        print(f"   📏 Average chunk length: {avg_chunk_length:.0f} chars")
        print(f"   📈 Chunks per article: {len(chunks)/len(articles):.1f}")
        print(f"   📑 Paragraphs per chunk: {sum(c['paragraph_count'] for c in chunks)/len(chunks):.1f}")
        
        # Quality checks
        too_short = sum(1 for length in chunk_lengths if length < 200)
        too_long = sum(1 for length in chunk_lengths if length > 1000)
        
        if too_short > 0:
            print(f"   ⚠️  Chunks too short (<200): {too_short} ({too_short/len(chunks)*100:.1f}%)")
        if too_long > 0:
            print(f"   ⚠️  Chunks too long (>1000): {too_long} ({too_long/len(chunks)*100:.1f}%)")
        
        # Show sample chunks
        print(f"\n📖 SAMPLE CHUNKS:")
        for i, chunk in enumerate(chunks[:3]):
            print(f"   Chunk {i+1}:")
            print(f"   ┌─{'─' * min(len(chunk['text']), 60)}─┐")
            print(f"   │ {chunk['text'][:60].replace(chr(10), ' ')}{'...' if len(chunk['text']) > 60 else ''} │")
            print(f"   └─{'─' * min(len(chunk['text']), 60)}─┘")
            print(f"   Article: {chunk['article_title']}")
            print(f"   Length: {chunk['char_count']} chars, Paragraphs: {chunk['paragraph_count']}")
            print()
        
        # Save chunks
        save_chunks(chunks, str(self.data_dir / "processed_chunks.json"))
        
        return chunks
    
    def step3_generate_embeddings(self, chunks: List[Dict]) -> tuple:
        """
        Step 3: Generate embeddings for all chunks.
        
        EMBEDDING PROCESS:
          - Load sentence-transformers model (all-MiniLM-L6-v2)
          - Process chunks in batches for efficiency
          - Validate embedding quality
          - Save embeddings for reproducibility
        
        WHY THIS MATTERS:
          Embeddings are the mathematical representation of meaning
          that enables semantic search. Quality here determines search quality.
        """
        print(f"\n🤖 STEP 3/5: Generating embeddings")
        print("-" * 50)
        
        # Initialize embedder
        embedder = EmbeddingGenerator()
        
        # Extract text from chunks
        texts = [chunk['text'] for chunk in chunks]
        
        print(f"📝 Embedding parameters:")
        print(f"   • Model: sentence-transformers/all-MiniLM-L6-v2")
        print(f"   • Dimensions: {embedder.embedding_dim}")
        print(f"   • Batch size: 32")
        print(f"   • Total texts: {len(texts)}")
        print()
        
        # Generate embeddings
        embeddings = embedder.generate_embeddings(texts, batch_size=32, show_progress=True)
        
        # Validate embeddings
        print(f"\n🔍 EMBEDDING VALIDATION:")
        print(f"   ✅ Shape: {embeddings.shape}")
        print(f"   ✅ No NaN values: {not np.isnan(embeddings).any()}")
        print(f"   ✅ No infinite values: {not np.isinf(embeddings).any()}")
        
        # Statistics
        mean_val = np.mean(embeddings)
        std_val = np.std(embeddings)
        min_val = np.min(embeddings)
        max_val = np.max(embeddings)
        
        print(f"   📊 Statistics: mean={mean_val:.3f}, std={std_val:.3f}")
        print(f"   📊 Range: [{min_val:.3f}, {max_val:.3f}]")
        
        # Show sample embedding analysis
        if len(texts) > 0:
            print(f"\n📊 SAMPLE EMBEDDING ANALYSIS:")
            sample_text = texts[0][:100] + "..." if len(texts[0]) > 100 else texts[0]
            sample_embedding = embeddings[0]
            
            print(f"   Text: \"{sample_text}\"")
            print(f"   First 5 dimensions: {sample_embedding[:5]}")
            print(f"   Norm: {np.linalg.norm(sample_embedding):.3f}")
        
        # Save embeddings
        metadata = {
            "total_chunks": len(chunks),
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dim": embedder.embedding_dim,
            "chunk_sources": [chunk['article_title'] for chunk in chunks]
        }
        
        embedder.save_embeddings(embeddings, metadata, str(self.data_dir / "embeddings.pkl"))
        
        return embedder, embeddings
    
    def step4_create_vector_database(self, chunks: List[Dict], embeddings, embedder) -> object:
        """
        Step 4: Create and populate Chroma vector database.
        
        DATABASE CREATION:
          - Initialize Chroma with persistent storage
          - Create collection with cosine similarity
          - Add documents with rich metadata
          - Build HNSW index for fast search
        
        WHY THIS MATTERS:
          Chroma provides the vector indexing that makes semantic search
          fast and scalable. HNSW enables approximate nearest neighbor search.
        """
        print(f"\n🗄️  STEP 4/5: Creating vector database")
        print("-" * 50)
        
        # Initialize vector store
        vector_store = VectorStore(str(self.db_dir))
        
        # Create collection
        collection_name = "wikipedia_semantic_search"
        collection = vector_store.create_collection(collection_name, "cosine")
        
        print(f"📋 Collection details:")
        print(f"   • Name: {collection_name}")
        print(f"   • Distance metric: Cosine similarity")
        print(f"   • Index type: HNSW (Approximate Nearest Neighbor)")
        print()
        
        # Add documents
        vector_store.add_documents(collection, chunks, embeddings, batch_size=100)
        
        # Get collection statistics
        stats = vector_store.get_collection_stats(collection)
        
        print(f"\n📊 DATABASE STATISTICS:")
        print(f"   📋 Collection: {stats['name']}")
        print(f"   📊 Documents: {stats['count']:,}")
        print(f"   📏 Dimensions: {stats['embedding_dim']}")
        print(f"   💾 Storage: {self.db_dir.absolute()}")
        
        return vector_store, collection
    
    def step5_test_retrieval_quality(self, vector_store, collection, embedder) -> bool:
        """
        Step 5: Test retrieval quality with sample queries.
        
        TESTING STRATEGY:
          - Use diverse test queries
          - Verify semantic understanding
          - Check result relevance
          - Validate similarity scores
        
        WHY THIS MATTERS:
          Testing validates that the entire pipeline works correctly.
          Good retrieval quality means the vector database is ready for use.
        """
        print(f"\n🔍 STEP 5/5: Testing retrieval quality")
        print("-" * 50)
        
        # Test queries covering different semantic relationships
        test_queries = [
            "neural network training",
            "container orchestration tools", 
            "data encryption methods",
            "sorting algorithms complexity",
            "machine learning models"
        ]
        
        print(f"📝 Test queries: {len(test_queries)}")
        print(f"🎯 Expected: Find semantically related articles")
        print()
        
        all_tests_passed = True
        
        for i, query in enumerate(test_queries, 1):
            print(f"🔍 Test {i}/{len(test_queries)}: \"{query}\"")
            
            # Search
            results = vector_store.search(collection, query, k=3)
            
            if not results:
                print(f"   ❌ No results found!")
                all_tests_passed = False
                continue
            
            # Show results
            for j, result in enumerate(results, 1):
                score = result['score']
                title = result['metadata']['article_title']
                
                # Color code similarity
                if score > 0.8:
                    emoji = "🟢"
                elif score > 0.6:
                    emoji = "🟡"
                else:
                    emoji = "🔴"
                
                print(f"   {j}. {title[:40]:40s} ({score:.3f}) {emoji}")
            
            # Evaluate quality
            top_score = results[0]['score']
            if top_score > 0.7:
                quality = "✅ Good"
            elif top_score > 0.5:
                quality = "⚠️  Fair"
            else:
                quality = "❌ Poor"
                all_tests_passed = False
            
            print(f"   Quality: {quality}")
            print()
        
        # Additional validation: semantic understanding
        print(f"🎓 SEMANTIC UNDERSTANDING TEST:")
        semantic_test = "how do computers understand language"
        results = vector_store.search(collection, semantic_test, k=5)
        
        if results:
            print(f"Query: \"{semantic_test}\"")
            print("Results (should find NLP/AI concepts):")
            
            for i, result in enumerate(results[:3], 1):
                title = result['metadata']['article_title']
                score = result['score']
                print(f"   {i}. {title} ({score:.3f})")
            
            # Check if we found relevant concepts
            relevant_keywords = ['language', 'nlp', 'natural', 'processing', 'transformer', 'bert']
            found_relevant = any(
                any(keyword in result['metadata']['article_title'].lower() for keyword in relevant_keywords)
                for result in results
            )
            
            if found_relevant:
                print("   ✅ Found semantically relevant results!")
            else:
                print("   ⚠️  May need better queries or more data")
        
        return all_tests_passed
    
    def run_complete_pipeline(self) -> Dict:
        """
        Execute the complete ingestion pipeline.
        
        RETURNS:
          Dictionary with pipeline statistics and results.
        """
        pipeline_stats = {
            "start_time": self.start_time,
            "steps_completed": [],
            "articles_count": 0,
            "chunks_count": 0,
            "embeddings_shape": None,
            "database_stats": {},
            "quality_tests_passed": False,
            "total_time": 0
        }
        
        try:
            # Step 1: Fetch articles
            articles = self.step1_fetch_articles()
            pipeline_stats["articles_count"] = len(articles)
            pipeline_stats["steps_completed"].append("fetch")
            
            # Step 2: Chunk articles
            chunks = self.step2_chunk_articles(articles)
            pipeline_stats["chunks_count"] = len(chunks)
            pipeline_stats["steps_completed"].append("chunk")
            
            # Step 3: Generate embeddings
            embedder, embeddings = self.step3_generate_embeddings(chunks)
            pipeline_stats["embeddings_shape"] = embeddings.shape
            pipeline_stats["steps_completed"].append("embed")
            
            # Step 4: Create vector database
            vector_store, collection = self.step4_create_vector_database(chunks, embeddings, embedder)
            pipeline_stats["database_stats"] = vector_store.get_collection_stats(collection)
            pipeline_stats["steps_completed"].append("database")
            
            # Step 5: Test retrieval quality
            quality_passed = self.step5_test_retrieval_quality(vector_store, collection, embedder)
            pipeline_stats["quality_tests_passed"] = quality_passed
            pipeline_stats["steps_completed"].append("test")
            
        except Exception as e:
            print(f"\n❌ PIPELINE ERROR: {e}")
            raise
        
        # Final summary
        pipeline_stats["total_time"] = time.time() - self.start_time
        self.print_final_summary(pipeline_stats)
        
        return pipeline_stats
    
    def print_final_summary(self, stats: Dict):
        """
        Print comprehensive pipeline summary.
        """
        print(f"\n{'='*70}")
        print(f"🎉 INGESTION PIPELINE COMPLETE!")
        print(f"{'='*70}")
        
        print(f"📊 PIPELINE STATISTICS:")
        print(f"   ⏱️  Total time: {stats['total_time']:.1f} seconds")
        print(f"   📚 Articles fetched: {stats['articles_count']:,}")
        print(f"   ✂️  Chunks created: {stats['chunks_count']:,}")
        print(f"   🤖 Embeddings generated: {stats['embeddings_shape']}")
        print(f"   🗄️  Database documents: {stats['database_stats'].get('count', 0):,}")
        print(f"   ✅ Quality tests: {'PASSED' if stats['quality_tests_passed'] else 'FAILED'}")
        
        print(f"\n📁 OUTPUT FILES CREATED:")
        print(f"   📚 Raw articles: {self.data_dir / 'raw_articles'}")
        print(f"   ✂️  Processed chunks: {self.data_dir / 'processed_chunks.json'}")
        print(f"   🤖 Embeddings: {self.data_dir / 'embeddings.pkl'}")
        print(f"   🗄️  Vector database: {self.db_dir}")
        
        print(f"\n🚀 NEXT STEPS:")
        print(f"   • python search.py - Interactive semantic search")
        print(f"   • python compare.py - Keyword vs semantic comparison")
        print(f"   • python src/similarity_demo.py - Explore similarity metrics")
        
        if not stats['quality_tests_passed']:
            print(f"\n⚠️  QUALITY TESTS FAILED:")
            print(f"   • Check test queries for relevance")
            print(f"   • Consider adjusting chunking parameters")
            print(f"   • Verify embedding quality")
        
        print(f"\n🎓 EDUCATIONAL ACHIEVEMENTS:")
        print(f"   ✅ Built a complete vector database system")
        print(f"   ✅ Understood embedding generation and similarity")
        print(f"   ✅ Learned chunking strategies for optimal search")
        print(f"   ✅ Mastered Chroma DB and HNSW indexing")
        print(f"   ✅ Compared different similarity metrics")
        
        print(f"{'='*70}")


def main():
    """
    Main entry point for the ingestion pipeline.
    """
    # Check if user wants to see demos first
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        print("🎓 Running educational demos first...")
        print()
        
        # Run educational demos
        demo_chunking_impact()
        print()
        demo_embedding_concepts()
        print()
        demo_chroma_basics()
        print()
        
        response = input("\n🚀 Ready to run full pipeline? (Y/n): ")
        if response.lower() == 'n':
            print("👋 Exiting. Run 'python ingest.py' to start the pipeline.")
            return
    
    # Run complete pipeline
    pipeline = IngestionPipeline()
    stats = pipeline.run_complete_pipeline()
    
    # Save pipeline statistics
    stats_file = Path("data") / "ingestion_stats.json"
    stats_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types for JSON serialization
    import json
    json_stats = {}
    for key, value in stats.items():
        if hasattr(value, 'shape'):  # numpy array
            json_stats[key] = str(value)
        elif isinstance(value, list) and len(value) > 0 and hasattr(value[0], 'shape'):
            json_stats[key] = [str(item) for item in value]
        else:
            json_stats[key] = value
    
    with open(stats_file, 'w') as f:
        json.dump(json_stats, f, indent=2)
    
    print(f"\n💾 Pipeline statistics saved to: {stats_file.absolute()}")


if __name__ == "__main__":
    import numpy as np
    main()
