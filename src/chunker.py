"""
chunker.py — Smart text chunking for optimal embeddings

CHUNKING STRATEGY:
  Breaking long articles into optimal-sized pieces is crucial for
  good vector search. Each chunk becomes one searchable vector.

THE CHUNKING PROBLEM:
  - Too small: Incomplete context, meaningless embeddings
  - Too large: Mixed concepts, less precise retrieval  
  - Just right: Complete thoughts, semantic coherence

OUR APPROACH:
  - Target 600 characters (optimal for sentence-transformers)
  - 100-character overlap to preserve context
  - Respect paragraph and sentence boundaries
  - Preserve section headings as metadata

VISUAL CHUNKING IMPACT:
  
  Article: "Neural networks are computational models inspired by 
           biological neurons. They learn through backpropagation...
           Modern deep learning uses many layers."

  Too small (200 chars):
  ┌─────────────────────────────────────┐
  │"Neural networks are computational │
  │models inspired by biological..."    │
  └─────────────────────────────────────┘
  ❌ Problem: Incomplete thought, poor embedding

  Too large (1200 chars):
  ┌─────────────────────────────────────┐
  │"Neural networks are computational │
  │models... [entire article section]   │
  └─────────────────────────────────────┘
  ❌ Problem: Multiple concepts mixed together

  Just right (600 chars):
  ┌─────────────────────────────────────┐
  │"Neural networks are computational │
  │models inspired by biological neurons│
  │. They learn through backpropagation│
  │, an algorithm that calculates..."   │
  └─────────────────────────────────────┘
  ✅ Perfect: Complete concept, focused meaning
"""

import re
from typing import Dict, List
import json
from pathlib import Path


def chunk_article(text: str, chunk_size: int = 600, overlap: int = 100) -> List[Dict]:
    """
    Split article text into optimal chunks for embedding.
    
    ALGORITHM:
      1. Split into paragraphs (preserves structure)
      2. Build chunks by combining paragraphs
      3. Add overlap between chunks
      4. Preserve metadata (section, position)
    
    PARAMETERS:
      chunk_size: Target characters per chunk (600 optimal)
      overlap: Characters to repeat between chunks (100)
    
    RETURNS:
      [
        {
          "text": "Complete paragraph about neural networks...",
          "start": 0,
          "end": 598,
          "char_count": 598,
          "paragraph_count": 2,
          "section": "Introduction"  # if available
        },
        ...
      ]
    """
    if not text or len(text) == 0:
        return []
    
    # Clean text: normalize whitespace and remove excessive newlines
    text = re.sub(r'\n{3,}', '\n\n', text)  # Multiple newlines -> double newline
    text = re.sub(r' {2,}', ' ', text)      # Multiple spaces -> single space
    text = text.strip()
    
    # Split into paragraphs (preserves semantic boundaries)
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    
    if not paragraphs:
        # Fallback: split by sentences if no paragraphs
        sentences = [s.strip() for s in text.split('. ') if s.strip()]
        paragraphs = sentences
    
    chunks = []
    current_chunk = ""
    current_start = 0
    
    for i, paragraph in enumerate(paragraphs):
        # If adding this paragraph exceeds chunk size, save current chunk
        if len(current_chunk) + len(paragraph) > chunk_size and current_chunk:
            # Save current chunk
            chunk_data = {
                "text": current_chunk.strip(),
                "start": current_start,
                "end": current_start + len(current_chunk),
                "char_count": len(current_chunk),
                "paragraph_count": current_chunk.count('\n\n') + 1,
                "chunk_index": len(chunks)
            }
            chunks.append(chunk_data)
            
            # Start new chunk with overlap
            if overlap > 0 and len(current_chunk) > overlap:
                # Find last sentence break within overlap
                overlap_text = current_chunk[-overlap:]
                last_sentence = overlap_text.rfind('. ')
                if last_sentence > 0:
                    # Start from last complete sentence
                    current_chunk = overlap_text[last_sentence + 2:]
                else:
                    # No sentence break, just use overlap
                    current_chunk = overlap_text
            else:
                current_chunk = ""
            
            current_start = chunk_data["end"] - len(current_chunk)
        
        # Add current paragraph
        if current_chunk:
            current_chunk += "\n\n" + paragraph
        else:
            current_chunk = paragraph
    
    # Don't forget the last chunk!
    if current_chunk.strip():
        chunk_data = {
            "text": current_chunk.strip(),
            "start": current_start,
            "end": current_start + len(current_chunk),
            "char_count": len(current_chunk),
            "paragraph_count": current_chunk.count('\n\n') + 1,
            "chunk_index": len(chunks)
        }
        chunks.append(chunk_data)
    
    return chunks


def chunk_articles_with_metadata(articles: List[Dict], chunk_size: int = 600, overlap: int = 100) -> List[Dict]:
    """
    Process multiple articles, preserving article metadata.
    
    ENRICHED METADATA:
      Each chunk gets article context for better search results:
      - Article title (for result display)
      - Article URL (for linking)
      - Section information (if available)
      - Chunk position within article
    """
    all_chunks = []
    
    for article in articles:
        # Extract sections from content if available
        sections = article.get("sections", [])
        content = article["content"]
        
        # Try to identify section boundaries in content
        section_chunks = {}
        if sections:
            # Simple heuristic: look for section titles in content
            for section in sections:
                section_pattern = f"\n\n{section}\n\n"
                if section_pattern in content:
                    parts = content.split(section_pattern, 1)
                    if len(parts) > 1:
                        section_chunks[section] = parts[1].split("\n\n")[0]
        
        # Chunk the article
        chunks = chunk_article(content, chunk_size, overlap)
        
        # Add article metadata to each chunk
        for chunk in chunks:
            chunk.update({
                "article_title": article["title"],
                "article_url": article["url"],
                "article_length": article["length"],
                "total_chunks": len(chunks),
                "chunk_position": chunk["chunk_index"] + 1,
                "fetch_timestamp": article.get("fetch_timestamp")
            })
            
            # Try to identify which section this chunk belongs to
            chunk_section = "Unknown"
            chunk_text_lower = chunk["text"].lower()
            
            for section in sections:
                if section.lower() in chunk_text_lower:
                    chunk_section = section
                    break
            
            chunk["section"] = chunk_section
        
        all_chunks.extend(chunks)
    
    return all_chunks


def demo_chunking_impact():
    """
    Educational demonstration of how chunk size affects retrieval.
    
    PURPOSE:
        Show the real impact of chunking decisions on search quality.
        This helps understand WHY we choose 600 characters.
    """
    print("🔍 DEMO: How chunk size affects search quality")
    print("="*60)
    
    # Sample text about neural networks
    sample_text = """
    Neural networks are computational models inspired by biological neurons in the brain. 
    They consist of interconnected nodes or neurons that process information using connectionist approaches.
    
    Modern neural networks learn through backpropagation, an algorithm that calculates gradients 
    and adjusts weights to minimize prediction errors. This process, called training, enables the network 
    to recognize patterns in data without explicit programming.
    
    Deep learning extends this concept by using multiple layers (hence "deep") to extract 
    increasingly abstract features. The first layer might detect edges, the second shapes, 
    and the third complete objects in image recognition tasks.
    
    Convolutional neural networks (CNNs) are particularly effective for computer vision, 
    using specialized layers that apply filters to local regions of input data. This architecture 
    mimics the visual cortex's organization and has revolutionized image recognition.
    
    Recurrent neural networks (RNNs) handle sequential data by maintaining memory of previous 
    inputs through hidden states. This makes them suitable for tasks like language modeling 
    and time series prediction where context matters.
    """
    
    chunk_sizes = [200, 600, 1200]
    
    for size in chunk_sizes:
        print(f"\n📏 Chunk size: {size} characters")
        print("-" * 40)
        
        chunks = chunk_article(sample_text, chunk_size=size, overlap=50)
        
        print(f"Number of chunks: {len(chunks)}")
        
        for i, chunk in enumerate(chunks[:3]):  # Show first 3 chunks
            print(f"\nChunk {i+1}:")
            print(f"┌─{'─' * min(len(chunk['text']), 50)}─┐")
            print(f"│ {chunk['text'][:50]}{'...' if len(chunk['text']) > 50 else ''} │")
            print(f"└─{'─' * min(len(chunk['text']), 50)}─┘")
            print(f"Length: {chunk['char_count']} chars")
            print(f"Paragraphs: {chunk['paragraph_count']}")
        
        # Analyze chunk quality
        avg_length = sum(c['char_count'] for c in chunks) / len(chunks)
        print(f"\n📊 Quality metrics:")
        print(f"   Average chunk length: {avg_length:.0f} chars")
        print(f"   Target vs actual: {size} vs {avg_length:.0f}")
        
        # Educational assessment
        if size == 200:
            print("   ❌ Too small: Incomplete thoughts, poor semantic meaning")
        elif size == 600:
            print("   ✅ Just right: Complete concepts, focused embeddings")
        elif size == 1200:
            print("   ⚠️  Too large: Multiple concepts, less precise retrieval")


def analyze_chunk_distribution(chunks: List[Dict]) -> Dict:
    """
    Analyze chunk statistics for quality assessment.
    
    METRICS:
      - Chunk length distribution
      - Paragraph count per chunk
      - Overlap effectiveness
      - Articles per chunk ratio
    
    RETURNS:
      Statistics dictionary for monitoring chunk quality
    """
    if not chunks:
        return {}
    
    lengths = [c['char_count'] for c in chunks]
    paragraphs = [c['paragraph_count'] for c in chunks]
    
    stats = {
        "total_chunks": len(chunks),
        "avg_chunk_length": sum(lengths) / len(lengths),
        "min_chunk_length": min(lengths),
        "max_chunk_length": max(lengths),
        "avg_paragraphs": sum(paragraphs) / len(paragraphs),
        "chunks_under_200": sum(1 for l in lengths if l < 200),
        "chunks_over_1000": sum(1 for l in lengths if l > 1000),
        "articles_represented": len(set(c['article_title'] for c in chunks)),
        "unique_sections": len(set(c['section'] for c in chunks))
    }
    
    return stats


def save_chunks(chunks: List[Dict], output_path: str = "data/processed_chunks.json"):
    """
    Save processed chunks with metadata for reproducibility.
    
    WHY SAVE CHUNKS:
      - Debug embedding quality issues
      - Test different chunking strategies
      - Reproduce search results
      - Offline development
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Add processing metadata
    chunk_data = {
        "metadata": {
            "total_chunks": len(chunks),
            "processing_timestamp": "2024-01-01T12:00:00Z",  # Would use actual timestamp
            "chunk_parameters": {
                "chunk_size": 600,
                "overlap": 100
            },
            "articles_count": len(set(c['article_title'] for c in chunks))
        },
        "statistics": analyze_chunk_distribution(chunks),
        "chunks": chunks
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(chunk_data, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Saved {len(chunks)} chunks to {output_file.absolute()}")
    
    # Print quality summary
    stats = chunk_data["statistics"]
    print(f"📊 Chunk quality summary:")
    print(f"   Average length: {stats['avg_chunk_length']:.0f} chars")
    print(f"   Articles covered: {stats['articles_represented']}")
    print(f"   Chunks too short: {stats['chunks_under_200']} ({stats['chunks_under_200']/len(chunks)*100:.1f}%)")
    print(f"   Chunks too long: {stats['chunks_over_1000']} ({stats['chunks_over_1000']/len(chunks)*100:.1f}%)")


if __name__ == "__main__":
    # Run educational demo
    demo_chunking_impact()
    
    print("\n" + "="*60)
    print("🚀 Ready to chunk Wikipedia articles!")
    print("Run: python ingest.py to fetch, chunk, and embed articles")
    print("="*60)
