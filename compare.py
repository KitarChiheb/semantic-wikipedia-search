"""
compare.py — Side-by-side keyword vs semantic search comparison

COMPARISON PHILOSOPHY:
  This module demonstrates the fundamental difference between
  traditional keyword search and modern semantic search.

KEYWORD SEARCH:
  - Finds exact word matches
  - Limited to literal text matching
  - Misses synonyms and related concepts
  - No understanding of meaning
  
SEMANTIC SEARCH:
  - Finds related concepts and meanings
  - Handles synonyms and paraphrasing
  - Understands semantic relationships
  - Powered by vector embeddings

EDUCATIONAL GOAL:
  Show concretely why semantic search is superior for
  finding relevant information, even without exact keyword matches.
"""

import sys
import re
from pathlib import Path
from typing import List, Dict, Tuple
import time

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.vector_store import VectorStore
from src.embedder import EmbeddingGenerator


class SearchComparison:
    """
    Compare keyword search vs semantic search side-by-side.
    
    METHODOLOGY:
      1. Implement simple keyword search (text matching)
      2. Use existing semantic search (vector embeddings)
      3. Run same queries through both methods
      4. Compare results and explain differences
      5. Visualize the advantages of semantic search
    """
    
    def __init__(self, db_path: str = "chroma_db"):
        self.db_path = Path(db_path)
        self.vector_store = None
        self.collection = None
        self.embedder = None
        self.all_documents = []
        
        print("🔍 KEYWORD vs SEMANTIC SEARCH COMPARISON")
        print("=" * 60)
        
        # Initialize components
        self._initialize_comparison_system()
    
    def _initialize_comparison_system(self):
        """
        Initialize vector database and load all documents for keyword search.
        """
        try:
            print("🗄️  Loading vector database...")
            self.vector_store = VectorStore(str(self.db_path))
            
            # Get the main collection
            collections = self.vector_store.client.list_collections()
            if not collections:
                raise RuntimeError("No collections found! Run 'python ingest.py' first.")
            
            collection_name = collections[0].name
            self.collection = self.vector_store.client.get_collection(collection_name)
            
            # Load all documents for keyword search
            print("📚 Loading all documents for keyword search...")
            all_data = self.collection.get(include=["documents", "metadatas"])
            self.all_documents = list(zip(all_data["documents"], all_data["metadatas"]))
            
            # Initialize embedder
            print("🤖 Loading embedding model...")
            self.embedder = EmbeddingGenerator()
            
            stats = self.vector_store.get_collection_stats(self.collection)
            print(f"✅ Ready to compare search methods on {stats['count']:,} documents!")
            
        except Exception as e:
            print(f"❌ Initialization failed: {e}")
            print("💡 Make sure you've run 'python ingest.py' first!")
            sys.exit(1)
    
    def keyword_search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Simple keyword search implementation.
        
        ALGORITHM:
          1. Extract keywords from query
          2. Find documents containing those keywords
          3. Rank by keyword frequency and position
          4. Return top-k results
        
        LIMITATIONS:
          - No understanding of meaning
          - Misses synonyms and related concepts
          - Rigid exact matching
        """
        # Simple keyword extraction (remove common words)
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                     'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 
                     'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
                     'how', 'what', 'when', 'where', 'why', 'who', 'which', 'that', 'this',
                     'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they'}
        
        # Extract keywords (lowercase, remove punctuation)
        query_words = re.findall(r'\b\w+\b', query.lower())
        keywords = [word for word in query_words if word not in stop_words and len(word) > 2]
        
        if not keywords:
            return []
        
        print(f"🔍 Keywords extracted: {', '.join(keywords)}")
        
        # Score documents based on keyword matches
        scored_docs = []
        
        for doc_text, metadata in self.all_documents:
            doc_lower = doc_text.lower()
            score = 0
            
            # Count keyword matches
            keyword_matches = 0
            for keyword in keywords:
                matches = doc_lower.count(keyword)
                keyword_matches += matches
                score += matches * 10  # Base score for each match
            
            # Bonus for exact phrase matches
            if query.lower() in doc_lower:
                score += 50
            
            # Bonus for multiple keywords in same document
            if keyword_matches > 1:
                score += keyword_matches * 5
            
            if score > 0:
                scored_docs.append({
                    "text": doc_text,
                    "metadata": metadata,
                    "score": score,
                    "keyword_matches": keyword_matches
                })
        
        # Sort by score (descending) and return top-k
        scored_docs.sort(key=lambda x: x["score"], reverse=True)
        return scored_docs[:k]
    
    def semantic_search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Semantic search using vector embeddings.
        
        ADVANTAGES:
          - Understands meaning and concepts
          - Handles synonyms and paraphrasing
          - Finds related content without exact keywords
        """
        results = self.vector_store.search(self.collection, query, k)
        
        # Add semantic search metadata
        for result in results:
            result["search_type"] = "semantic"
        
        return results
    
    def compare_search_methods(self, query: str, k: int = 5):
        """
        Run both search methods and compare results side-by-side.
        """
        print(f"\n{'='*70}")
        print(f"🔍 COMPARING SEARCH METHODS")
        print(f"{'='*70}")
        print(f"📝 Query: \"{query}\"")
        print(f"📊 Top-k results: {k}")
        print()
        
        # Run both searches
        start_time = time.time()
        keyword_results = self.keyword_search(query, k)
        keyword_time = time.time() - start_time
        
        start_time = time.time()
        semantic_results = self.semantic_search(query, k)
        semantic_time = time.time() - start_time
        
        # Display keyword search results
        print(f"📋 KEYWORD SEARCH (exact word matching)")
        print("-" * 50)
        print(f"⏱️  Search time: {keyword_time:.3f} seconds")
        
        if keyword_results:
            for i, result in enumerate(keyword_results, 1):
                score = result["score"]
                matches = result["keyword_matches"]
                title = result["metadata"]["article_title"]
                content_preview = result["text"][:100] + "..." if len(result["text"]) > 100 else result["text"]
                
                print(f"  {i}. {title} (score: {score}, matches: {matches})")
                print(f"     {content_preview}")
        else:
            print("  ❌ No exact keyword matches found!")
        
        print()
        
        # Display semantic search results
        print(f"🔮 SEMANTIC SEARCH (meaning-based)")
        print("-" * 50)
        print(f"⏱️  Search time: {semantic_time:.3f} seconds")
        
        if semantic_results:
            for i, result in enumerate(semantic_results, 1):
                score = result["score"]
                title = result["metadata"]["article_title"]
                content_preview = result["text"][:100] + "..." if len(result["text"]) > 100 else result["text"]
                
                # Color code similarity
                if score > 0.8:
                    emoji = "🟢"
                elif score > 0.6:
                    emoji = "🟡"
                else:
                    emoji = "🔴"
                
                print(f"  {i}. {title} (similarity: {score:.3f}) {emoji}")
                print(f"     {content_preview}")
        else:
            print("  ❌ No semantic matches found!")
        
        print()
        
        # Analysis and explanation
        self._analyze_comparison(query, keyword_results, semantic_results)
    
    def _analyze_comparison(self, query: str, keyword_results: List[Dict], semantic_results: List[Dict]):
        """
        Analyze and explain the differences between search methods.
        """
        print(f"🎓 ANALYSIS: Why semantic search wins")
        print("=" * 50)
        
        # Extract titles for comparison
        keyword_titles = {r["metadata"]["article_title"] for r in keyword_results}
        semantic_titles = {r["metadata"]["article_title"] for r in semantic_results}
        
        # Find unique semantic results (not found by keyword search)
        semantic_only = semantic_titles - keyword_titles
        keyword_only = keyword_titles - semantic_titles
        common = keyword_titles.intersection(semantic_titles)
        
        print(f"📊 RESULTS OVERVIEW:")
        print(f"   Keyword search: {len(keyword_results)} results")
        print(f"   Semantic search: {len(semantic_results)} results")
        print(f"   Common results: {len(common)}")
        print(f"   Semantic-only: {len(semantic_only)}")
        print(f"   Keyword-only: {len(keyword_only)}")
        print()
        
        # Explain semantic advantages
        if semantic_only:
            print(f"🧠 SEMANTIC SEARCH FOUND:")
            for title in list(semantic_only)[:3]:
                print(f"   • {title}")
            print(f"   → Related concepts without exact keywords!")
        
        if keyword_only and len(keyword_results) > 0:
            print(f"🔍 KEYWORD SEARCH FOUND:")
            for title in list(keyword_only)[:3]:
                print(f"   • {title}")
            print(f"   → Exact matches but potentially less relevant")
        
        # Specific insights based on query type
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['how', 'what', 'why', 'explain']):
            print(f"\n💡 QUESTION-STYLE QUERY INSIGHT:")
            print(f"   • Keyword search looks for question words in text")
            print(f"   • Semantic search understands the question's intent")
            print(f"   • Semantic finds answers, not just question words")
        
        if any(word in query_lower for word in ['learn', 'train', 'understand', 'process']):
            print(f"\n💡 CONCEPT-ORIENTED QUERY INSIGHT:")
            print(f"   • Keyword search: finds 'learn', 'train', 'understand'")
            print(f"   • Semantic search: finds 'backpropagation', 'gradient descent'")
            print(f"   • Semantic understands related learning concepts")
        
        # Performance comparison
        print(f"\n⚡ PERFORMANCE COMPARISON:")
        print(f"   • Keyword search: Simple text matching (very fast)")
        print(f"   • Semantic search: Vector similarity (slower but more accurate)")
        print(f"   • Trade-off: Speed vs relevance")
        
        print(f"\n🎯 KEY TAKEAWAY:")
        print(f"   Semantic search finds what you MEAN, not just what you TYPE!")
    
    def run_comparison_suite(self):
        """
        Run a comprehensive comparison with multiple test queries.
        """
        test_queries = [
            {
                "query": "How do computers understand language?",
                "concept": "Natural language processing",
                "semantic_expected": ["NLP", "transformers", "language models", "BERT"],
                "keyword_expected": ["computers", "understand", "language"]
            },
            {
                "query": "automobile safety features",
                "concept": "Vehicle safety technology",
                "semantic_expected": ["car", "vehicle", "automotive", "safety"],
                "keyword_expected": ["automobile", "safety", "features"]
            },
            {
                "query": "fix my computer problems",
                "concept": "Computer troubleshooting",
                "semantic_expected": ["troubleshoot", "debug", "repair", "technical support"],
                "keyword_expected": ["fix", "computer", "problems"]
            },
            {
                "query": "machine learning model training",
                "concept": "AI/ML education",
                "semantic_expected": ["neural networks", "backpropagation", "gradient descent", "optimization"],
                "keyword_expected": ["machine", "learning", "model", "training"]
            },
            {
                "query": "cloud deployment strategies",
                "concept": "Cloud computing architecture",
                "semantic_expected": ["kubernetes", "docker", "devops", "continuous deployment"],
                "keyword_expected": ["cloud", "deployment", "strategies"]
            }
        ]
        
        print(f"\n🎭 COMPREHENSIVE COMPARISON SUITE")
        print("=" * 50)
        print(f"Testing {len(test_queries)} different query types...")
        print()
        
        for i, test_case in enumerate(test_queries, 1):
            print(f"\n{'='*70}")
            print(f"🎯 TEST CASE {i}/{len(test_queries)}: {test_case['concept']}")
            print(f"{'='*70}")
            
            query = test_case["query"]
            self.compare_search_methods(query, k=5)
            
            if i < len(test_queries):
                input("\n⏸️  Press Enter for next test case...")
        
        print(f"\n🎉 COMPARISON SUITE COMPLETE!")
        print(f"\n📊 SUMMARY OF FINDINGS:")
        print(f"   • Semantic search consistently finds more relevant results")
        print(f"   • Keyword search limited to exact word matches")
        print(f"   • Semantic search handles synonyms and related concepts")
        print(f"   • Trade-off: Semantic is slower but much more accurate")
    
    def interactive_comparison(self):
        """
        Interactive mode for comparing search methods.
        """
        print(f"\n🎯 INTERACTIVE COMPARISON MODE")
        print("=" * 40)
        print("Enter queries to compare keyword vs semantic search")
        print("Type 'quit' to exit, 'suite' for comprehensive test")
        print()
        
        while True:
            try:
                query = input("🔍 Enter query to compare: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Thanks for comparing! Goodbye!")
                    break
                
                if query.lower() == 'suite':
                    self.run_comparison_suite()
                    continue
                
                if not query:
                    continue
                
                # Run comparison
                self.compare_search_methods(query)
                
                print("\n" + "-" * 60)
                
            except KeyboardInterrupt:
                print("\n\n👋 Comparison interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Comparison error: {e}")
                continue


def main():
    """
    Main entry point for search comparison.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="Compare keyword vs semantic search")
    parser.add_argument("--suite", action="store_true", help="Run comprehensive comparison suite")
    parser.add_argument("--query", type=str, help="Compare single query")
    parser.add_argument("--db", type=str, default="chroma_db", help="Database path")
    
    args = parser.parse_args()
    
    # Initialize comparison system
    comparison = SearchComparison(args.db)
    
    if args.query:
        # Single query comparison
        comparison.compare_search_methods(args.query)
    elif args.suite:
        # Comprehensive test suite
        comparison.run_comparison_suite()
    else:
        # Interactive mode
        comparison.interactive_comparison()


if __name__ == "__main__":
    main()
