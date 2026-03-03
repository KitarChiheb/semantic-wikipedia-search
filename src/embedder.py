"""
embedder.py — Generate and understand vector embeddings

MATHEMATICAL FOUNDATION:
  Embeddings map text to high-dimensional space (384D in our case)
  where semantic similarity = geometric proximity.
  
  Example:
    "machine learning" → [0.23, -0.45, 0.12, ...]
    "neural networks"  → [0.25, -0.43, 0.15, ...]
    Distance between vectors ≈ 0.05 (very similar!)

WHAT HAPPENS UNDER THE HOOD:
  1. Tokenization: Text → token IDs
  2. Transformer encoding: Tokens → contextual representations
  3. Pooling: Multiple vectors → single sentence vector
  4. Normalization: Scale to unit length (optional)

WHY THIS MATTERS FOR VECTOR DATABASES:
  These 384-dimensional vectors are what we store in Chroma.
  The vector space structure determines search quality.

EMBEDDING DIMENSIONS EXPLAINED:
  
  "machine learning" → [ 0.23, -0.45,  0.67, -0.12,  0.34, ..., 0.12 ]
                         ↑     ↑     ↑     ↑     ↑         ↑
                       dim 0  dim 1  dim 2  dim 3  dim 4    dim 383
  
  Each dimension captures SOME aspect of meaning:
    - We don't know exactly what each dimension means
    - But collectively, they encode semantic information
    - Similar meanings → similar vectors
  
  Visualization (first 5 dimensions):
    "machine learning": [ 0.23, -0.45,  0.67, -0.12,  0.34]
    "neural networks":  [ 0.25, -0.43,  0.65, -0.10,  0.32]
                           ↑      ↑       ↑      ↑      ↑
                         Almost identical across dimensions!
"""

import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from typing import List, Dict, Tuple
import time
from pathlib import Path
import pickle
from tqdm import tqdm


class EmbeddingGenerator:
    """
    Generate embeddings with educational insights and quality validation.
    
    MODEL CHOICE: all-MiniLM-L6-v2
      - 384 dimensions (good balance of quality vs speed)
      - Trained on diverse text (works well for Wikipedia)
      - Local execution (no API keys needed)
      - Fast inference (~1000 texts/second)
    """
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        print(f"🤖 Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"✅ Model loaded successfully!")
        print(f"📏 Embedding dimensions: {self.embedding_dim}")
        print(f"🔧 Device: {self.model.device}")
    
    def generate_embeddings(self, texts: List[str], batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for multiple texts with batching and validation.
        
        BATCHING STRATEGY:
          - Process 32 texts at a time (optimal for GPU/CPU)
          - Prevents memory issues with large datasets
          - Shows progress for long-running operations
        
        QUALITY VALIDATION:
          - Check for NaN values (indicates model issues)
          - Verify correct dimensions
          - Monitor embedding statistics
        """
        if not texts:
            return np.array([])
        
        print(f"📝 Generating embeddings for {len(texts)} texts...")
        print(f"📦 Batch size: {batch_size}")
        print(f"🎯 Target dimensions: {self.embedding_dim}")
        
        start_time = time.time()
        
        # Generate embeddings with progress bar
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        
        elapsed_time = time.time() - start_time
        
        # Quality validation
        self._validate_embeddings(embeddings, texts)
        
        print(f"✅ Embeddings generated in {elapsed_time:.1f} seconds")
        print(f"⚡ Speed: {len(texts)/elapsed_time:.1f} texts/second")
        
        return embeddings
    
    def _validate_embeddings(self, embeddings: np.ndarray, texts: List[str]):
        """
        Validate embedding quality and detect potential issues.
        
        CHECKS PERFORMED:
          - Shape correctness
          - NaN/infinite values
          - Reasonable value ranges
          - Statistical distribution
        """
        print(f"\n🔍 Validating embedding quality...")
        
        # Shape validation
        expected_shape = (len(texts), self.embedding_dim)
        if embeddings.shape != expected_shape:
            raise ValueError(f"Wrong shape! Expected {expected_shape}, got {embeddings.shape}")
        
        # NaN/Inf check
        nan_count = np.isnan(embeddings).sum()
        inf_count = np.isinf(embeddings).sum()
        
        if nan_count > 0:
            raise ValueError(f"Found {nan_count} NaN values in embeddings!")
        if inf_count > 0:
            raise ValueError(f"Found {inf_count} infinite values in embeddings!")
        
        # Statistical analysis
        mean_val = np.mean(embeddings)
        std_val = np.std(embeddings)
        min_val = np.min(embeddings)
        max_val = np.max(embeddings)
        
        print(f"   Shape: {embeddings.shape} ✓")
        print(f"   Range: [{min_val:.3f}, {max_val:.3f}] ✓")
        print(f"   Mean: {mean_val:.3f}, Std: {std_val:.3f} ✓")
        print(f"   No NaN/Inf values ✓")
        
        # Check for reasonable distribution (should be roughly normal)
        if abs(mean_val) > 0.5:
            print(f"   ⚠️  Mean seems high: {mean_val:.3f}")
        if std_val < 0.1 or std_val > 1.0:
            print(f"   ⚠️  Std seems unusual: {std_val:.3f}")
    
    def explain_single_embedding(self, text: str, embedding: np.ndarray = None):
        """
        Educational explanation of what a single embedding represents.
        
        PURPOSE:
          Demystify embeddings by showing concrete examples and
          explaining what the numbers actually mean.
        """
        if embedding is None:
            embedding = self.model.encode([text])[0]
        
        print(f"🔍 EMBEDDING ANALYSIS")
        print("=" * 60)
        print(f"📝 Text: \"{text}\"")
        print(f"📏 Dimensions: {len(embedding)}")
        print()
        
        # Show first 10 dimensions
        print(f"📊 First 10 dimensions:")
        print("┌─" + "─" * 50 + "─┐")
        for i in range(min(10, len(embedding))):
            val = embedding[i]
            bar = "█" * int(abs(val) * 20)  # Visual representation
            sign = "+" if val >= 0 else "-"
            print(f"│ Dim {i:2d}: {sign}{abs(val):.3f} {bar:<20} │")
        print("└─" + "─" * 50 + "─┘")
        print()
        
        # Statistics
        print(f"📈 Statistics:")
        print(f"   Mean: {np.mean(embedding):.3f}")
        print(f"   Std:  {np.std(embedding):.3f}")
        print(f"   Min:  {np.min(embedding):.3f}")
        print(f"   Max:  {np.max(embedding):.3f}")
        print()
        
        # Educational explanation
        print(f"🎓 WHAT THESE NUMBERS MEAN:")
        print(f"   • Each dimension captures some semantic aspect")
        print(f"   • Positive values might indicate 'technical' concepts")
        print(f"   • Negative values might indicate 'abstract' concepts")
        print(f"   • We don't know exactly what each dimension means")
        print(f"   • But similar texts have similar patterns!")
        print()
        
        # Magnitude (norm) explanation
        norm = np.linalg.norm(embedding)
        print(f"📐 Vector magnitude (norm): {norm:.3f}")
        print(f"   • If normalized to 1.0: pure direction (cosine similarity)")
        print(f"   • If not normalized: magnitude + direction (dot product)")
    
    def visualize_embedding_space(self, embeddings: np.ndarray, labels: List[str], 
                                method: str = "pca", save_path: str = "embedding_space_visualization.png"):
        """
        Visualize high-dimensional embeddings in 2D space.
        
        DIMENSIONALITY REDUCTION:
          - PCA: Linear, preserves global structure
          - t-SNE: Non-linear, preserves local relationships
          - UMAP: Non-linear, preserves both (not shown here)
        
        PURPOSE:
          Show how similar concepts cluster together in vector space.
          This is the foundation of semantic search!
        """
        print(f"🎨 Visualizing {len(embeddings)} embeddings in 2D...")
        
        if len(embeddings) < 2:
            print("❌ Need at least 2 embeddings to visualize!")
            return
        
        # Choose dimensionality reduction method
        if method.lower() == "pca":
            reducer = PCA(n_components=2, random_state=42)
            reduced = reducer.fit_transform(embeddings)
            explained_variance = reducer.explained_variance_ratio_
            print(f"📊 Using PCA (explains {sum(explained_variance)*100:.1f}% of variance)")
        elif method.lower() == "tsne":
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(embeddings)-1))
            reduced = reducer.fit_transform(embeddings)
            print(f"📊 Using t-SNE (perplexity: {min(30, len(embeddings)-1)})")
        else:
            raise ValueError(f"Unknown method: {method}. Use 'pca' or 'tsne'")
        
        # Create visualization
        plt.figure(figsize=(12, 8))
        
        # Plot points
        scatter = plt.scatter(reduced[:, 0], reduced[:, 1], c=range(len(reduced)), 
                            cmap='viridis', s=60, alpha=0.7)
        
        # Add labels (if not too many)
        if len(labels) <= 20:
            for i, label in enumerate(labels):
                plt.annotate(label[:20] + "..." if len(label) > 20 else label,
                           (reduced[i, 0], reduced[i, 1]),
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=8, alpha=0.8)
        
        plt.title(f'Embedding Space Visualization ({method.upper()})', fontsize=14, fontweight='bold')
        plt.xlabel(f'{method.upper()} Component 1', fontsize=12)
        plt.ylabel(f'{method.upper()} Component 2', fontsize=12)
        
        # Add grid and styling
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"💾 Visualization saved to: {output_path.absolute()}")
        
        # Educational explanation
        print(f"\n🎓 WHAT THIS VISUALIZATION SHOWS:")
        print(f"   • Each point represents a text chunk in 2D space")
        print(f"   • Points close together = semantically similar")
        print(f"   • Points far apart = different meanings")
        print(f"   • This is why semantic search works!")
    
    def compare_embeddings(self, text1: str, text2: str):
        """
        Compare two texts and show their embedding similarity.
        
        EDUCATIONAL PURPOSE:
          Show concrete examples of how semantic similarity works
          and why it's better than keyword matching.
        """
        print(f"🔍 EMBEDDING COMPARISON")
        print("=" * 60)
        print(f"📝 Text 1: \"{text1}\"")
        print(f"📝 Text 2: \"{text2}\"")
        print()
        
        # Generate embeddings
        emb1, emb2 = self.model.encode([text1, text2])
        
        # Calculate similarities
        cosine_sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        l2_distance = np.linalg.norm(emb1 - emb2)
        dot_product = np.dot(emb1, emb2)
        
        print(f"📊 SIMILARITY METRICS:")
        print(f"   Cosine similarity: {cosine_sim:.3f}")
        print(f"   L2 distance:       {l2_distance:.3f}")
        print(f"   Dot product:       {dot_product:.3f}")
        print()
        
        # Visual comparison of first 10 dimensions
        print(f"📈 FIRST 10 DIMENSIONS COMPARISON:")
        print("┌─" + "─" * 70 + "─┐")
        print("│ Dimension │ Text 1 │ Text 2 │ Difference │")
        print("├─" + "─" * 70 + "─┤")
        
        for i in range(min(10, len(emb1))):
            val1 = emb1[i]
            val2 = emb2[i]
            diff = abs(val1 - val2)
            print(f"│ {i:9d} │ {val1:6.3f} │ {val2:6.3f} │ {diff:10.3f} │")
        
        print("└─" + "─" * 70 + "─┘")
        print()
        
        # Educational interpretation
        if cosine_sim > 0.8:
            similarity_level = "🟢 Very Similar"
        elif cosine_sim > 0.5:
            similarity_level = "🟡 Moderately Similar"
        else:
            similarity_level = "🔴 Different"
        
        print(f"🎓 INTERPRETATION: {similarity_level}")
        print(f"   • Cosine > 0.8: Same concept (e.g., 'car' vs 'automobile')")
        print(f"   • Cosine 0.5-0.8: Related concepts (e.g., 'car' vs 'bus')")
        print(f"   • Cosine < 0.5: Different concepts (e.g., 'car' vs 'apple')")
    
    def save_embeddings(self, embeddings: np.ndarray, metadata: Dict, save_path: str = "embeddings.pkl"):
        """
        Save embeddings and metadata for later use.
        
        WHY SAVE:
          - Avoid re-computing expensive embeddings
          - Reproducible experiments
          - Share embeddings with others
        """
        save_data = {
            "embeddings": embeddings,
            "metadata": metadata,
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dim": self.embedding_dim,
            "save_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        }
        
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"💾 Embeddings saved to: {output_path.absolute()}")
        print(f"📊 Shape: {embeddings.shape}")
        print(f"📏 Size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")


def demo_embedding_concepts():
    """
    Educational demonstration of core embedding concepts.
    
    PURPOSE:
      Show beginners what embeddings are and why they matter
      for semantic search and vector databases.
    """
    print("🎓 EMBEDDING CONCEPTS DEMO")
    print("=" * 60)
    
    # Initialize embedder
    embedder = EmbeddingGenerator()
    
    # Demo texts showing semantic relationships
    demo_texts = [
        "Machine learning is a subset of artificial intelligence",
        "Neural networks learn from data through backpropagation",
        "Deep learning uses multiple layers to extract features",
        "Natural language processing helps computers understand text",
        "Computer vision enables machines to interpret images",
        "Baking cookies requires flour, sugar, and butter",
        "The sun rises in the east and sets in the west"
    ]
    
    print(f"\n📝 Demo texts:")
    for i, text in enumerate(demo_texts, 1):
        print(f"   {i}. {text}")
    
    # Generate embeddings
    print(f"\n🤖 Generating embeddings...")
    embeddings = embedder.generate_embeddings(demo_texts, batch_size=8, show_progress=False)
    
    # Show similarity matrix
    print(f"\n📊 SIMILARITY MATRIX (Cosine Similarity):")
    print("┌─" + "─" * 80 + "─┐")
    
    # Header
    header = "│ Text     │"
    for i in range(len(demo_texts)):
        header += f" {i+1:3d} │"
    print(header)
    print("├─" + "─" * 80 + "─┤")
    
    # Matrix rows
    for i in range(len(demo_texts)):
        row = f"│ {i+1:3d} ({demo_texts[i][:8]:8s}) │"
        for j in range(len(demo_texts)):
            if i == j:
                sim = 1.000
            else:
                sim = np.dot(embeddings[i], embeddings[j]) / (
                    np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j])
                )
            row += f" {sim:5.3f} │"
        print(row)
    
    print("└─" + "─" * 80 + "─┘")
    
    # Educational insights
    print(f"\n🎓 KEY INSIGHTS:")
    print(f"   • Texts 1-3 (AI/ML) are very similar to each other")
    print(f"   • Texts 4-5 (AI applications) are moderately similar")
    print(f"   • Text 6 (baking) and 7 (astronomy) are different")
    print(f"   • This is why semantic search finds related concepts!")
    
    # Visualize
    embedder.visualize_embedding_space(embeddings, demo_texts, method="pca")


if __name__ == "__main__":
    # Run educational demo
    demo_embedding_concepts()
    
    print("\n" + "="*60)
    print("🚀 Ready to embed Wikipedia articles!")
    print("Run: python ingest.py to fetch, chunk, and embed articles")
    print("="*60)
