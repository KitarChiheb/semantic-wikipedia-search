"""
similarity_demo.py — Interactive demonstration of similarity metrics

SIMILARITY METRICS COMPARISON:

This module demonstrates the mathematical foundations of vector similarity
and shows why different metrics produce different search results.

KEY CONCEPTS:
  1. COSINE SIMILARITY: Measures angle between vectors
  2. L2 DISTANCE: Measures straight-line distance  
  3. DOT PRODUCT: Measures alignment (works for normalized vectors)

MATHEMATICAL INTUITION:
  Think of vectors as arrows in space:
  
  Similar vectors (same direction):
      A → 
      B → 
      Small angle = high cosine similarity
  
  Different vectors (opposite directions):
      A → 
           ← B
      Large angle = low cosine similarity
  
  Same direction, different lengths:
      A → 
      B →→→
      Same angle = high cosine, different L2 distance

WHY THIS MATTERS:
  The choice of similarity metric affects search quality.
  Cosine is generally best for embeddings because it focuses
  on semantic direction, not text length.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import math


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Calculate cosine similarity between two vectors.
    
    FORMULA:
        cos(θ) = (A · B) / (||A|| × ||B||)
        
    WHERE:
        A · B = dot product = Σ(aᵢ × bᵢ)
        ||A|| = magnitude = √(Σ(aᵢ²))
        
    INTUITION:
        Measures angle between vectors, not distance.
        1.0 = same direction (identical meaning)
        0.0 = perpendicular (unrelated)
        -1.0 = opposite direction (rare)
        
    EXAMPLE:
        vec1 = [1, 2, 3]
        vec2 = [4, 5, 6]
        
        dot = (1×4) + (2×5) + (3×6) = 32
        mag1 = √(1² + 2² + 3²) = √14 = 3.74
        mag2 = √(4² + 5² + 6²) = √77 = 8.77
        
        cosine = 32 / (3.74 × 8.77) = 0.975
        → Very similar direction!
    """
    dot_product = np.dot(vec1, vec2)
    magnitude_1 = np.linalg.norm(vec1)
    magnitude_2 = np.linalg.norm(vec2)
    
    # Handle edge cases
    if magnitude_1 == 0 or magnitude_2 == 0:
        return 0.0
    
    return dot_product / (magnitude_1 * magnitude_2)


def l2_distance(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Calculate L2 (Euclidean) distance between two vectors.
    
    FORMULA:
        L2 = √(Σ(aᵢ - bᵢ)²)
        
    INTUITION:
        Measures straight-line distance between vector endpoints.
        0.0 = identical vectors
        Higher values = more different
        
    LIMITATIONS FOR EMBEDDINGS:
        Sensitive to vector magnitude (length).
        Two vectors with same direction but different lengths
        will have high L2 distance despite semantic similarity.
        
    EXAMPLE:
        vec1 = [1, 1]  (length = √2 ≈ 1.41)
        vec2 = [2, 2]  (length = √8 ≈ 2.83)
        
        L2 = √((1-2)² + (1-2)²) = √2 ≈ 1.41
        → High distance despite same direction!
    """
    return np.linalg.norm(vec1 - vec2)


def dot_product(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Calculate dot product between two vectors.
    
    FORMULA:
        dot = Σ(aᵢ × bᵢ)
        
    INTUITION:
        Measures alignment and magnitude.
        High positive = similar direction
        Near zero = perpendicular
        Negative = opposite direction
        
    FOR NORMALIZED EMBEDDINGS:
        If vectors are normalized to unit length:
        dot_product = cosine_similarity
        
        WHY? Because ||A|| = ||B|| = 1
        So: cos(θ) = (A·B) / (1×1) = A·B
        
    SPEED ADVANTAGE:
        Dot product is faster than cosine (no division needed).
        Use when embeddings are pre-normalized.
    """
    return np.dot(vec1, vec2)


def compute_all_similarities(vec1: np.ndarray, vec2: np.ndarray) -> Dict[str, float]:
    """
    Compute all similarity metrics between two vectors.
    
    RETURNS:
        {
            "cosine": 0.95,
            "l2": 0.23,
            "dot": 0.87
        }
    """
    return {
        "cosine": cosine_similarity(vec1, vec2),
        "l2": l2_distance(vec1, vec2),
        "dot": dot_product(vec1, vec2)
    }


def demonstrate_metric_differences():
    """
    Demonstrate how different metrics behave with various vector relationships.
    
    TEST CASES:
      1. Same direction, different magnitude
      2. Different directions, same magnitude
      3. Real embedding examples
      4. Orthogonal vectors (perpendicular)
    """
    print("🔬 SIMILARITY METRICS COMPARISON DEMO")
    print("=" * 70)
    
    # Test Case 1: Same direction, different magnitude
    print("\n📊 TEST CASE 1: Same direction, different magnitude")
    print("-" * 50)
    
    vec_a = np.array([1.0, 1.0, 1.0])
    vec_b = np.array([2.0, 2.0, 2.0])  # Same direction, double magnitude
    
    similarities = compute_all_similarities(vec_a, vec_b)
    
    print(f"Vector A: {vec_a}")
    print(f"Vector B: {vec_b}")
    print(f"Cosine: {similarities['cosine']:.3f} 🟢 (Perfect similarity)")
    print(f"L2:      {similarities['l2']:.3f} 🔴 (High distance)")
    print(f"Dot:     {similarities['dot']:.3f} 🟢 (High alignment)")
    print()
    print("💡 INSIGHT: Cosine ignores magnitude, L2 is sensitive to it")
    
    # Test Case 2: Different directions, same magnitude
    print("\n📊 TEST CASE 2: Different directions, same magnitude")
    print("-" * 50)
    
    vec_c = np.array([1.0, 0.0, 0.0])
    vec_d = np.array([0.0, 1.0, 0.0])  # Perpendicular, same magnitude
    
    similarities = compute_all_similarities(vec_c, vec_d)
    
    print(f"Vector C: {vec_c}")
    print(f"Vector D: {vec_d}")
    print(f"Cosine: {similarities['cosine']:.3f} 🔴 (Unrelated)")
    print(f"L2:      {similarities['l2']:.3f} 🟡 (Moderate distance)")
    print(f"Dot:     {similarities['dot']:.3f} 🔴 (No alignment)")
    print()
    print("💡 INSIGHT: Perpendicular vectors have zero cosine similarity")
    
    # Test Case 3: Realistic embedding-like vectors
    print("\n📊 TEST CASE 3: Realistic embedding examples")
    print("-" * 50)
    
    # Simulate embeddings for "machine learning" and "neural networks"
    ml_embedding = np.array([0.8, 0.2, 0.9, -0.3, 0.7, 0.1, -0.2, 0.6])
    nn_embedding = np.array([0.7, 0.3, 0.8, -0.2, 0.6, 0.2, -0.1, 0.5])
    
    # Simulate embedding for "baking cookies" (different topic)
    baking_embedding = np.array([-0.1, 0.9, -0.2, 0.8, -0.3, 0.7, 0.2, -0.4])
    
    print("🤖 Comparing AI/ML embeddings:")
    similarities_ml_nn = compute_all_similarities(ml_embedding, nn_embedding)
    print(f"Cosine: {similarities_ml_nn['cosine']:.3f} 🟢 (High similarity)")
    print(f"L2:      {similarities_ml_nn['l2']:.3f} 🟢 (Low distance)")
    print(f"Dot:     {similarities_ml_nn['dot']:.3f} 🟢 (High alignment)")
    
    print("\n🍪 Comparing AI vs baking embeddings:")
    similarities_ml_baking = compute_all_similarities(ml_embedding, baking_embedding)
    print(f"Cosine: {similarities_ml_baking['cosine']:.3f} 🔴 (Low similarity)")
    print(f"L2:      {similarities_ml_baking['l2']:.3f} 🔴 (High distance)")
    print(f"Dot:     {similarities_ml_baking['dot']:.3f} 🔴 (Low alignment)")
    
    print()
    print("💡 INSIGHT: Similar concepts have high similarity across all metrics")
    
    # Test Case 4: Normalized vs non-normalized
    print("\n📊 TEST CASE 4: Impact of normalization")
    print("-" * 50)
    
    vec_e = np.array([2.0, 4.0, 6.0])  # Non-normalized
    vec_f = np.array([1.0, 2.0, 3.0])  # Non-normalized, same direction
    
    # Normalize vectors
    vec_e_norm = vec_e / np.linalg.norm(vec_e)
    vec_f_norm = vec_f / np.linalg.norm(vec_f)
    
    print("Before normalization:")
    sim_before = compute_all_similarities(vec_e, vec_f)
    print(f"Cosine: {sim_before['cosine']:.3f}")
    print(f"Dot:   {sim_before['dot']:.3f}")
    
    print("\nAfter normalization:")
    sim_after = compute_all_similarities(vec_e_norm, vec_f_norm)
    print(f"Cosine: {sim_after['cosine']:.3f}")
    print(f"Dot:   {sim_after['dot']:.3f}")
    
    print()
    print("💡 INSIGHT: For normalized vectors, cosine = dot product")


def visualize_similarity_metrics():
    """
    Create visual comparison of similarity metrics.
    
    VISUALIZATION SHOWS:
      - How metrics change with angle between vectors
      - Why cosine is preferred for embeddings
      - Relationship between different metrics
    """
    print("🎨 Creating similarity metrics visualization...")
    
    # Generate test vectors at different angles
    angles = np.linspace(0, np.pi, 100)  # 0 to 180 degrees
    vec1 = np.array([1.0, 0.0])  # Fixed vector along x-axis
    
    cosine_scores = []
    l2_scores = []
    dot_scores = []
    
    for angle in angles:
        # Create vector at given angle
        vec2 = np.array([np.cos(angle), np.sin(angle)])
        
        # Calculate all metrics
        cosine_scores.append(cosine_similarity(vec1, vec2))
        l2_scores.append(l2_distance(vec1, vec2))
        dot_scores.append(dot_product(vec1, vec2))
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    
    # Plot metrics
    angles_degrees = np.degrees(angles)
    
    plt.subplot(2, 2, 1)
    plt.plot(angles_degrees, cosine_scores, 'b-', linewidth=2, label='Cosine Similarity')
    plt.xlabel('Angle (degrees)')
    plt.ylabel('Cosine Similarity')
    plt.title('Cosine Similarity vs Angle')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    
    plt.subplot(2, 2, 2)
    plt.plot(angles_degrees, l2_scores, 'r-', linewidth=2, label='L2 Distance')
    plt.xlabel('Angle (degrees)')
    plt.ylabel('L2 Distance')
    plt.title('L2 Distance vs Angle')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 3)
    plt.plot(angles_degrees, dot_scores, 'g-', linewidth=2, label='Dot Product')
    plt.xlabel('Angle (degrees)')
    plt.ylabel('Dot Product')
    plt.title('Dot Product vs Angle')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    
    plt.subplot(2, 2, 4)
    plt.plot(angles_degrees, cosine_scores, 'b-', linewidth=2, label='Cosine')
    plt.plot(angles_degrees, np.array(l2_scores)/max(l2_scores), 'r--', linewidth=2, label='L2 (normalized)')
    plt.plot(angles_degrees, (np.array(dot_scores)+1)/2, 'g:', linewidth=2, label='Dot (normalized)')
    plt.xlabel('Angle (degrees)')
    plt.ylabel('Normalized Score')
    plt.title('All Metrics (Normalized)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save visualization
    output_path = "similarity_metrics_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"💾 Visualization saved to: {output_path}")
    
    # Educational explanation
    print(f"\n🎓 WHAT THIS VISUALIZATION SHOWS:")
    print(f"   • Cosine: Decreases smoothly from 1 to -1")
    print(f"   • L2: Increases with angle, but not linearly")
    print(f"   • Dot: Similar to cosine for unit vectors")
    print(f"   • Cosine is most interpretable for semantic similarity")


def interactive_similarity_calculator():
    """
    Interactive tool for calculating similarities between custom vectors.
    
    PURPOSE:
      Allow hands-on exploration of similarity metrics
      to build intuitive understanding.
    """
    print("🧮 INTERACTIVE SIMILARITY CALCULATOR")
    print("=" * 50)
    print("Enter two vectors to compare (comma-separated values)")
    print("Example: 1, 2, 3, 4")
    print()
    
    while True:
        try:
            # Get user input
            vec1_input = input("Vector 1 (or 'quit' to exit): ").strip()
            if vec1_input.lower() == 'quit':
                break
            
            vec2_input = input("Vector 2: ").strip()
            
            # Parse vectors
            vec1 = np.array([float(x.strip()) for x in vec1_input.split(',')])
            vec2 = np.array([float(x.strip()) for x in vec2_input.split(',')])
            
            # Calculate similarities
            similarities = compute_all_similarities(vec1, vec2)
            
            # Display results with formatting
            print(f"\n📊 SIMILARITY RESULTS:")
            print("┌─" + "─" * 40 + "─┐")
            print(f"│ Cosine Similarity: {similarities['cosine']:+.4f} │")
            print(f"│ L2 Distance:        {similarities['l2']:+.4f} │")
            print(f"│ Dot Product:        {similarities['dot']:+.4f} │")
            print("└─" + "─" * 40 + "─┘")
            
            # Interpretation
            cosine = similarities['cosine']
            if cosine > 0.8:
                interpretation = "🟢 Very Similar"
            elif cosine > 0.5:
                interpretation = "🟡 Moderately Similar"
            elif cosine > 0.2:
                interpretation = "🟠 Slightly Similar"
            else:
                interpretation = "🔴 Different"
            
            print(f"🎓 Interpretation: {interpretation}")
            print()
            
            # Additional insights
            print(f"📈 Vector Statistics:")
            print(f"   Vector 1 magnitude: {np.linalg.norm(vec1):.3f}")
            print(f"   Vector 2 magnitude: {np.linalg.norm(vec2):.3f}")
            print(f"   Angle between: {np.arccos(np.clip(cosine, -1, 1)) * 180 / np.pi:.1f}°")
            print()
            
        except Exception as e:
            print(f"❌ Error: {e}")
            print("Please enter valid comma-separated numbers")
            print()


def benchmark_similarity_metrics():
    """
    Benchmark performance of different similarity metrics.
    
    PERFORMANCE CONSIDERATIONS:
      - Cosine: 2 dot products + division + sqrt
      - L2: Subtraction + sqrt
      - Dot: Single dot product
      
    For large-scale search, these differences matter!
    """
    print("⚡ SIMILARITY METRICS PERFORMANCE BENCHMARK")
    print("=" * 60)
    
    # Generate test data
    sizes = [100, 1000, 10000, 100000]
    vector_dim = 384  # Same as our embedding model
    
    print(f"📏 Vector dimension: {vector_dim}")
    print(f"🔄 Running benchmarks...")
    print()
    
    results = {}
    
    for size in sizes:
        print(f"📊 Testing {size:,} vector pairs:")
        
        # Generate random vectors
        vecs1 = np.random.randn(size, vector_dim).astype(np.float32)
        vecs2 = np.random.randn(size, vector_dim).astype(np.float32)
        
        # Benchmark cosine similarity
        start_time = time.time()
        for i in range(size):
            cosine_similarity(vecs1[i], vecs2[i])
        cosine_time = time.time() - start_time
        
        # Benchmark L2 distance
        start_time = time.time()
        for i in range(size):
            l2_distance(vecs1[i], vecs2[i])
        l2_time = time.time() - start_time
        
        # Benchmark dot product
        start_time = time.time()
        for i in range(size):
            dot_product(vecs1[i], vecs2[i])
        dot_time = time.time() - start_time
        
        results[size] = {
            "cosine": cosine_time,
            "l2": l2_time,
            "dot": dot_time
        }
        
        print(f"   Cosine: {cosine_time:.3f}s ({size/cosine_time:.0f} ops/sec)")
        print(f"   L2:      {l2_time:.3f}s ({size/l2_time:.0f} ops/sec)")
        print(f"   Dot:     {dot_time:.3f}s ({size/dot_time:.0f} ops/sec)")
        print()
    
    # Performance insights
    print("🎓 PERFORMANCE INSIGHTS:")
    print("   • Dot product is fastest (single operation)")
    print("   • L2 is moderate (subtraction + sqrt)")
    print("   • Cosine is slowest (multiple operations)")
    print("   • For normalized vectors: use dot product!")
    print("   • Modern vector databases optimize these operations")


def main():
    """
    Main demonstration function showing all similarity concepts.
    """
    print("🎓 SIMILARITY METRICS EDUCATIONAL DEMO")
    print("=" * 70)
    print("This demo teaches the mathematical foundations of vector similarity")
    print("and shows why different metrics matter for semantic search.")
    print()
    
    # Run all demonstrations
    demonstrate_metric_differences()
    print("\n" + "="*70)
    
    visualize_similarity_metrics()
    print("\n" + "="*70)
    
    # Uncomment for interactive mode
    # interactive_similarity_calculator()
    
    benchmark_similarity_metrics()
    
    print("\n" + "="*70)
    print("🚀 KEY TAKEAWAYS:")
    print("   • Cosine similarity measures semantic direction")
    print("   • L2 distance is sensitive to vector magnitude")
    print("   • Dot product is fastest for normalized vectors")
    print("   • Choice of metric affects search quality!")
    print("="*70)


if __name__ == "__main__":
    import time
    main()
