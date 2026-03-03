"""
search.py — Interactive semantic search with detailed output

SEARCH INTERFACE DESIGN:
  This module provides an interactive interface to explore the
  semantic search capabilities of the vector database.

FEATURES:
  - Interactive query mode with real-time search
  - Example queries demonstrating different scenarios
  - Color-coded similarity scores
  - Detailed result display with metadata
  - Educational explanations of search behavior

SEMANTIC SEARCH VS KEYWORD SEARCH:
  Keyword search finds exact word matches
  Semantic search finds related concepts and meanings
  
  Example:
    Query: "how do neural networks learn?"
    
    Keyword finds: "neural networks", "learn" (exact words)
    Semantic finds: "backpropagation", "gradient descent", "training"
    
  This is the power of vector embeddings!
"""

import sys
from pathlib import Path
from typing import List, Dict
import time

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.vector_store import VectorStore
from src.embedder import EmbeddingGenerator


class SemanticSearchInterface:
    """
    Interactive interface for semantic search with educational features.
    
    DESIGN GOALS:
      - Make vector database search tangible and understandable
      - Show why semantic search beats keyword search
      - Provide real-time feedback and explanations
      - Demonstrate different types of semantic understanding
    """
    
    def __init__(self, db_path: str = "chroma_db"):
        self.db_path = Path(db_path)
        self.vector_store = None
        self.collection = None
        self.embedder = None
        
        print("🔍 SEMANTIC WIKIPEDIA SEARCH")
        print("=" * 60)
        
        # Initialize components
        self._initialize_search_system()
        
        # Display system info
        self._display_system_info()
    
    def _initialize_search_system(self):
        """
        Initialize vector database and embedding model.
        """
        try:
            print("🗄️  Loading vector database...")
            self.vector_store = VectorStore(str(self.db_path))
            
            # Get the main collection
            collections = self.vector_store.client.list_collections()
            if not collections:
                raise RuntimeError("No collections found! Run 'python ingest.py' first.")
            
            # Use the first collection (should be wikipedia_semantic_search)
            collection_name = collections[0].name
            self.collection = self.vector_store.client.get_collection(collection_name)
            
            print(f"✅ Loaded collection: {collection_name}")
            
            # Initialize embedder (same model used for ingestion)
            print("🤖 Loading embedding model...")
            self.embedder = EmbeddingGenerator()
            
            # Get collection stats
            stats = self.vector_store.get_collection_stats(self.collection)
            print(f"📊 Ready to search {stats['count']:,} documents!")
            
        except Exception as e:
            print(f"❌ Initialization failed: {e}")
            print("💡 Make sure you've run 'python ingest.py' first!")
            sys.exit(1)
    
    def _display_system_info(self):
        """
        Display information about the search system.
        """
        stats = self.vector_store.get_collection_stats(self.collection)
        
        print(f"\n╔{'═' * 58}╗")
        print(f"║     Wikipedia Semantic Search — Vector Database Demo     ║")
        print(f"╠{'═' * 58}╣")
        print(f"║  • {stats['count']:,} chunks indexed from 100 Wikipedia articles        ║")
        print(f"║  • Embedding model: all-MiniLM-L6-v2 (384 dimensions)   ║")
        print(f"║  • Similarity metric: Cosine                             ║")
        print(f"║  • Index type: Chroma (HNSW under the hood)             ║")
        print(f"╚{'═' * 58}╝")
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Perform semantic search with detailed output.
        
        RETURNS:
          List of search results with metadata and scores.
        """
        if not query.strip():
            return []
        
        print(f"\n🔎 Searching {self.collection.count():,} embeddings...")
        print(f"📝 Query: \"{query}\"")
        
        start_time = time.time()
        results = self.vector_store.search(self.collection, query, k)
        search_time = time.time() - start_time
        
        print(f"⚡ Search completed in {search_time:.3f} seconds")
        
        return results
    
    def display_results(self, results: List[Dict], query: str):
        """
        Display search results with educational formatting.
        """
        if not results:
            print("🔍 No results found. Try a different query!")
            return
        
        print(f"\n📊 Found {len(results)} results:")
        print()
        
        for i, result in enumerate(results, 1):
            # Color code similarity
            score = result['score']
            if score > 0.8:
                color_emoji = "🟢"
                quality = "Highly Relevant"
            elif score > 0.6:
                color_emoji = "🟡"
                quality = "Moderately Relevant"
            else:
                color_emoji = "🔴"
                quality = "Less Relevant"
            
            # Format result box
            print(f"╔{'═' * 58}╗")
            print(f"║ RESULT #{i} — Similarity: {score:.3f} {color_emoji} ({quality})       ║")
            print(f"╠{'═' * 58}╣")
            
            # Article info
            metadata = result['metadata']
            title = metadata.get('article_title', 'Unknown')
            section = metadata.get('section', 'Unknown')
            chunk_pos = metadata.get('chunk_position', 0)
            total_chunks = metadata.get('total_chunks', 0)
            
            print(f"║ Article: {title[:45]:45s} ║")
            print(f"║ Section: {section[:45]:45s} ║")
            print(f"║ Chunk: {chunk_pos}/{total_chunks} ({result['metadata']['char_count']} chars)           ║")
            print(f"╠{'═' * 58}╣")
            
            # Content preview
            content = result['text']
            preview = content[:200] + "..." if len(content) > 200 else content
            # Break preview into lines for better formatting
            preview_lines = [preview[j:j+54] for j in range(0, len(preview), 54)]
            
            for line in preview_lines[:3]:  # Max 3 lines
                print(f"║ {line[:54]:54s} ║")
            
            if len(preview_lines) > 3:
                print(f"║ ...                                         ║")
            
            print(f"╚{'═' * 58}╝")
            print()
        
        # Educational explanation
        self._explain_search_behavior(query, results)
    
    def _explain_search_behavior(self, query: str, results: List[Dict]):
        """
        Provide educational explanation of why the search returned these results.
        """
        print(f"🎓 WHY THESE RESULTS?")
        print("-" * 40)
        
        # Analyze top result
        if results:
            top_result = results[0]
            top_title = top_result['metadata']['article_title']
            top_score = top_result['score']
            
            print(f"📊 Top result: \"{top_title}\" (similarity: {top_score:.3f})")
            
            # Check for semantic understanding
            query_words = set(query.lower().split())
            title_words = set(top_title.lower().split())
            
            # Find semantic matches (words that are related but not identical)
            semantic_matches = []
            
            # Simple semantic relationship detection
            if any(word in query for word in ['neural', 'network', 'learn']):
                if any(word in title_words for word in ['backprop', 'gradient', 'train']):
                    semantic_matches.append("training concepts")
            
            if any(word in query for word in ['container', 'orchestration']):
                if any(word in title_words for word in ['kubernetes', 'docker', 'swarm']):
                    semantic_matches.append("container technologies")
            
            if any(word in query for word in ['encrypt', 'security', 'protect']):
                if any(word in title_words for word in ['tls', 'ssl', 'cryptograph']):
                    semantic_matches.append("security methods")
            
            if semantic_matches:
                print(f"🧠 Semantic understanding: Found {', '.join(semantic_matches)}")
                print(f"   Even though exact words don't match, the concepts are related!")
            else:
                # Check for keyword matches
                word_matches = query_words.intersection(title_words)
                if word_matches:
                    print(f"🔍 Keyword matches: {', '.join(word_matches)}")
                else:
                    print(f"🧠 Pure semantic match: Found related concepts without exact words")
        
        print(f"\n💡 SEMANTIC SEARCH INSIGHTS:")
        print(f"   • Vector embeddings capture meaning, not just words")
        print(f"   • Similarity scores show how related concepts are")
        print(f"   • Higher scores = more semantically similar")
        print(f"   • This enables finding related articles without exact keywords!")
    
    def interactive_mode(self):
        """
        Run interactive search mode.
        """
        print(f"\n🎯 INTERACTIVE SEARCH MODE")
        print("=" * 40)
        print("Type your queries or 'help' for commands")
        print("Type 'quit' or 'exit' to stop")
        print()
        
        while True:
            try:
                query = input("🔍 Your search: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Thanks for searching! Goodbye!")
                    break
                
                if query.lower() == 'help':
                    self._show_help()
                    continue
                
                if query.lower() == 'examples':
                    self._show_examples()
                    continue
                
                if not query:
                    continue
                
                # Perform search
                results = self.search(query)
                self.display_results(results, query)
                
                # Ask if user wants more results
                if results and len(results) == 5:
                    more = input("\n📊 Show more results? (Y/n): ").strip().lower()
                    if more in ['', 'y', 'yes']:
                        more_results = self.search(query, k=10)
                        self.display_results(more_results[5:], query)
                
                print("\n" + "-" * 60)
                
            except KeyboardInterrupt:
                print("\n\n👋 Search interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Search error: {e}")
                continue
    
    def _show_help(self):
        """
        Show help information.
        """
        print(f"\n📖 SEARCH HELP")
        print("=" * 30)
        print("Commands:")
        print("  help     - Show this help")
        print("  examples - Show example queries")
        print("  quit     - Exit search")
        print()
        print("Search tips:")
        print("  • Use natural language questions")
        print("  • Try different phrasings of the same concept")
        print("  • Look for semantic relationships, not exact words")
        print("  • Notice how similarity scores indicate relevance")
        print()
        print("Example queries:")
        print("  • how do neural networks learn?")
        print("  • container orchestration tools")
        print("  • data encryption methods")
        print("  • sorting algorithms complexity")
    
    def _show_examples(self):
        """
        Show example queries that demonstrate semantic search.
        """
        examples = [
            {
                "query": "how do neural networks learn?",
                "concept": "AI/ML training methods",
                "expected": ["backpropagation", "gradient descent", "optimization"]
            },
            {
                "query": "container orchestration tools",
                "concept": "DevOps container management",
                "expected": ["kubernetes", "docker", "microservices"]
            },
            {
                "query": "data encryption methods",
                "concept": "Security cryptography",
                "expected": ["encryption", "cryptography", "tls", "ssl"]
            },
            {
                "query": "sorting algorithms complexity",
                "concept": "Algorithm analysis",
                "expected": ["sorting", "algorithms", "complexity", "big o"]
            },
            {
                "query": "continuous integration deployment",
                "concept": "DevOps practices",
                "expected": ["continuous integration", "devops", "jenkins", "cicd"]
            },
            {
                "query": "how do computers understand language?",
                "concept": "Natural language processing",
                "expected": ["natural language processing", "nlp", "transformers", "bert"]
            },
            {
                "query": "cloud computing platforms comparison",
                "concept": "Cloud services",
                "expected": ["aws", "azure", "google cloud", "cloud computing"]
            },
            {
                "query": "machine learning model optimization",
                "concept": "ML performance tuning",
                "expected": ["optimization", "machine learning", "model", "performance"]
            }
        ]
        
        print(f"\n🎯 EXAMPLE QUERIES")
        print("=" * 40)
        print("These examples demonstrate semantic understanding:")
        print()
        
        for i, example in enumerate(examples, 1):
            print(f"{i}. \"{example['query']}\"")
            print(f"   🎯 Concept: {example['concept']}")
            print(f"   📋 Should find: {', '.join(example['expected'])}")
            print()
        
        print("💡 Try these queries to see semantic search in action!")
    
    def demo_mode(self):
        """
        Run demonstration mode with pre-selected queries.
        """
        print(f"\n🎭 DEMONSTRATION MODE")
        print("=" * 40)
        print("Showing semantic search capabilities with example queries...")
        print()
        
        demo_queries = [
            "how do neural networks learn?",
            "container orchestration tools", 
            "data encryption methods",
            "how do computers understand language?",
            "cloud computing platforms"
        ]
        
        for i, query in enumerate(demo_queries, 1):
            print(f"\n{'='*60}")
            print(f"🎯 DEMO QUERY {i}/{len(demo_queries)}")
            print(f"{'='*60}")
            
            results = self.search(query, k=3)
            self.display_results(results, query)
            
            if i < len(demo_queries):
                input("\n⏸️  Press Enter for next demo query...")
        
        print(f"\n🎉 DEMONSTRATION COMPLETE!")
        print("💡 Try interactive mode with your own queries!")


def main():
    """
    Main entry point for the search interface.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="Interactive semantic search")
    parser.add_argument("--demo", action="store_true", help="Run demonstration mode")
    parser.add_argument("--query", type=str, help="Run single query and exit")
    parser.add_argument("--db", type=str, default="chroma_db", help="Database path")
    
    args = parser.parse_args()
    
    # Initialize search interface
    search_interface = SemanticSearchInterface(args.db)
    
    if args.query:
        # Single query mode
        results = search_interface.search(args.query)
        search_interface.display_results(results, args.query)
    elif args.demo:
        # Demonstration mode
        search_interface.demo_mode()
    else:
        # Interactive mode
        search_interface.interactive_mode()


if __name__ == "__main__":
    main()
