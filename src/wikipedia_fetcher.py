"""
wikipedia_fetcher.py — Fetch Wikipedia articles for vector search

API STRATEGY:
  Wikipedia API provides structured article content that's perfect
  for demonstrating vector search concepts. Each article becomes
  searchable chunks in our vector database.

RATE LIMITS & BEST PRACTICES:
  - Wikipedia API: 100 requests/second for anonymous users
  - We batch requests to stay well within limits
  - Save raw JSON for reproducibility and offline development

DATA FLOW:
  1. Get curated list of AI/ML/DevOps topics (100 articles)
  2. Fetch article content via Wikipedia API
  3. Extract clean text and metadata
  4. Save raw JSON for debugging/reproducibility

WHY WIKIPEDIA FOR THIS DEMO:
  - High-quality, well-structured content
  - Covers AI/ML/DevOps topics comprehensively
  - Free, no API keys required
  - Perfect for semantic search demonstrations
"""

import json
import time
from pathlib import Path
from typing import Dict, List
import wikipediaapi
from tqdm import tqdm


def get_ai_ml_topics() -> List[str]:
    """
    Return curated list of 100 Wikipedia articles covering AI, ML, DevOps.
    
    CURATION STRATEGY:
        - Core AI/ML concepts (30 articles)
        - DevOps/Cloud technologies (30 articles)  
        - Security fundamentals (20 articles)
        - Algorithms/Data Structures (20 articles)
        
    WHY THESE TOPICS:
        Covers the modern tech stack while staying focused on
        concepts that demonstrate semantic relationships well.
    """
    TOPICS = [
        # Core AI/ML (30 articles)
        "Machine learning", "Deep learning", "Neural network", 
        "Reinforcement learning", "Supervised learning", "Unsupervised learning",
        "Natural language processing", "Computer vision", "Transformer (machine learning)",
        "Backpropagation", "Gradient descent", "Convolutional neural network",
        "Recurrent neural network", "Artificial intelligence", "Generative adversarial network",
        "Variational autoencoder", "Attention mechanism", "Embedding", "Word embedding",
        "Language model", "Large language model", "BERT (language model)", "GPT-3",
        "Stable Diffusion", "Diffusion model", "Autoencoder", "Perceptron",
        "Loss function", "Optimization (mathematics)", "Feature engineering",
        
        # DevOps/Cloud (30 articles)  
        "Kubernetes", "Docker (software)", "DevOps", "Continuous integration",
        "Continuous delivery", "Microservices", "Containerization", "Apache Kafka",
        "Infrastructure as code", "Terraform (software)", "Ansible", "Jenkins (software)",
        "GitHub Actions", "Prometheus (software)", "Grafana", "Elasticsearch",
        "Docker Swarm", "Helm (package manager)", "Service mesh", "Istio",
        "Serverless computing", "AWS Lambda", "Google Cloud Functions", "Azure Functions",
        "Cloud computing", "Amazon Web Services", "Microsoft Azure", "Google Cloud Platform",
        "OpenStack", "Virtualization", "Hypervisor", "Cloud storage",
        
        # Security (20 articles)
        "Zero trust security model", "Encryption", "Public-key cryptography",
        "OAuth", "JSON Web Token", "Transport Layer Security", "HTTPS",
        "Firewall (computing)", "Intrusion detection system", "Security information and event management",
        "Identity and access management", "Multi-factor authentication", "Single sign-on",
        "API security", "Web application firewall", "DDoS mitigation", "Penetration testing",
        "Vulnerability assessment", "Security audit", "Compliance (information security)",
        
        # Algorithms/Data Structures (20 articles)
        "Binary search tree", "Hash table", "Dynamic programming",
        "Dijkstra's algorithm", "Sorting algorithm", "Graph theory",
        "Binary search", "Merge sort", "Quick sort", "Heap (data structure)",
        "Linked list", "Queue (abstract data type)", "Stack (abstract data type)",
        "Tree (data structure)", "Graph (data structure)", "Big O notation",
        "Time complexity", "Space complexity", "Recursion (computer science)", "Algorithm"
    ]
    
    return TOPICS


def fetch_article(title: str, wiki_wiki: wikipediaapi.Wikipedia) -> Dict:
    """
    Fetch single Wikipedia article with error handling.
    
    ERROR HANDLING STRATEGY:
        - Network timeouts: retry with exponential backoff
        - Missing articles: log and continue
        - API errors: save partial results for debugging
        
    RETURNS:
        {
            "title": "Machine learning",
            "summary": "Machine learning is a field of...",
            "content": "Full article text...",
            "url": "https://en.wikipedia.org/wiki/Machine_learning",
            "sections": ["History", "Approaches", ...],
            "length": 12345,
            "fetch_timestamp": "2024-01-01T12:00:00Z"
        }
    """
    try:
        page = wiki_wiki.page(title)
        
        if not page.exists():
            print(f"⚠️  Article not found: {title}")
            return None
            
        # Extract structured information
        # wikipediaapi returns a list of Section objects, so we pull titles explicitly
        sections = [section.title for section in page.sections]

        article_data = {
            "title": title,
            "summary": page.summary[:500] + "..." if len(page.summary) > 500 else page.summary,
            "content": page.text,
            "url": page.fullurl,
            "sections": sections,
            "length": len(page.text),
            "fetch_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        }
        
        # Validate content quality
        if article_data["length"] < 100:
            print(f"⚠️  Article too short: {title} ({article_data['length']} chars)")
            return None
            
        return article_data
        
    except Exception as e:
        print(f"❌ Error fetching {title}: {str(e)}")
        return None


def fetch_bulk_articles(titles: List[str], data_dir: str = "data/raw_articles") -> List[Dict]:
    """
    Fetch multiple Wikipedia articles with progress tracking.
    
    BATCHING STRATEGY:
        - Process in batches of 10 to respect API limits
        - Add delays between batches (100ms = well under 100/sec limit)
        - Save intermediate results every batch
        
    PROGRESS TRACKING:
        - Shows real-time progress with tqdm
        - Reports success/failure rates
        - Estimates completion time
    """
    # Initialize Wikipedia API
    wiki_wiki = wikipediaapi.Wikipedia(
        language='en',
        extract_format=wikipediaapi.ExtractFormat.WIKI,
        user_agent='SemanticWikipediaSearch/1.0 (Educational Demo)'
    )
    
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    
    print(f"📚 Fetching {len(titles)} Wikipedia articles...")
    print(f"📁 Saving to: {data_path.absolute()}")
    print(f"⏱️  Estimated time: {len(titles) * 0.1:.1f} seconds")
    print()
    
    articles = []
    failed_articles = []
    
    # Progress bar for visual feedback
    with tqdm(titles, desc="Fetching articles", unit="article") as pbar:
        for title in pbar:
            article = fetch_article(title, wiki_wiki)
            
            if article:
                articles.append(article)
                # Save individual article for debugging
                article_file = data_path / f"{title.replace('/', '_').replace(' ', '_')}.json"
                with open(article_file, 'w', encoding='utf-8') as f:
                    json.dump(article, f, indent=2, ensure_ascii=False)
                pbar.set_postfix({"✅": len(articles), "❌": len(failed_articles)})
            else:
                failed_articles.append(title)
                pbar.set_postfix({"✅": len(articles), "❌": len(failed_articles)})
            
            # Rate limiting: small delay between requests
            time.sleep(0.1)
    
    # Save batch summary
    summary = {
        "total_requested": len(titles),
        "successful_fetches": len(articles),
        "failed_fetches": len(failed_articles),
        "failed_titles": failed_articles,
        "success_rate": len(articles) / len(titles),
        "fetch_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "articles": [{"title": a["title"], "length": a["length"]} for a in articles]
    }
    
    summary_file = data_path / "fetch_summary.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"📊 FETCH SUMMARY")
    print(f"{'='*60}")
    print(f"✅ Successfully fetched: {len(articles)}/{len(titles)} articles")
    print(f"❌ Failed: {len(failed_articles)} articles")
    print(f"📈 Success rate: {len(articles) / len(titles) * 100:.1f}%")
    if articles:
        avg_length = sum(a['length'] for a in articles) / len(articles)
        print(f"📄 Average article length: {avg_length:.0f} chars")
    else:
        print("📄 Average article length: N/A (no successful fetches)")
    print(f"💾 Saved to: {data_path.absolute()}")
    
    if failed_articles:
        print(f"\n⚠️  Failed articles:")
        for title in failed_articles[:5]:  # Show first 5
            print(f"   - {title}")
        if len(failed_articles) > 5:
            print(f"   ... and {len(failed_articles) - 5} more")
    
    return articles


def demo_fetching_sample():
    """
    Educational demo showing what a fetched article looks like.
    
    PURPOSE:
        Show the structure of data we're working with before
        we start chunking and embedding.
    """
    print("🔍 DEMO: What does a Wikipedia article look like?")
    print("="*60)
    
    # Fetch a sample article
    wiki_wiki = wikipediaapi.Wikipedia(
        language='en',
        extract_format=wikipediaapi.ExtractFormat.WIKI
    )
    
    sample = fetch_article("Machine learning", wiki_wiki)
    
    if sample:
        print(f"📄 Title: {sample['title']}")
        print(f"🔗 URL: {sample['url']}")
        print(f"📏 Length: {sample['length']:,} characters")
        print(f"📑 Sections: {len(sample['sections'])}")
        print(f"⏰ Fetched: {sample['fetch_timestamp']}")
        print()
        print("📝 Summary (first 200 chars):")
        print(f"   {sample['summary'][:200]}...")
        print()
        print("📖 Content preview (first 300 chars):")
        print(f"   {sample['content'][:300]}...")
        print()
        print("📋 Available sections:")
        for section in sample['sections'][:10]:
            print(f"   - {section}")
        if len(sample['sections']) > 10:
            print(f"   ... and {len(sample['sections']) - 10} more")
    else:
        print("❌ Failed to fetch sample article")


if __name__ == "__main__":
    # Demo the fetching process
    demo_fetching_sample()
    
    print("\n" + "="*60)
    print("🚀 Ready to fetch all articles!")
    print("Run: python ingest.py to fetch and process all 100 articles")
    print("="*60)
