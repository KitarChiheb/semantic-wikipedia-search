import json
from pathlib import Path

cells = []

intro_md = """# 🔎 Semantic Similarity Exploration

This notebook is an educational companion to the Semantic Wikipedia Search project.
It demonstrates how vector similarity metrics behave, how real embeddings cluster,
and how metric choices affect semantic search quality.

**What you will do here**
- Build intuition for cosine similarity, L2 distance, and dot product
- Generate real sentence embeddings with `EmbeddingGenerator`
- Visualize vector neighborhoods with PCA and t-SNE
- Compare semantic vs. keyword tendencies using live queries
- Inspect how chunking impacts the context stored in vectors
"""

usage_md = """> ℹ️ **Tip:** Run cells in order. The notebook loads the local `src/` modules, so
> make sure you've installed requirements with `pip install -r requirements.txt`.
"""

setup_code = """from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

plt.style.use(\"seaborn-v0_8\")
project_root = Path(\"..\").resolve()
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.similarity_demo import compute_all_similarities
from src.embedder import EmbeddingGenerator
from src.chunker import chunk_article

np.random.seed(42)
"""

section_vectors_md = """## 1. Quick intuition with simple vectors
We start with tiny 3D vectors so you can see how each metric responds to directional vs. magnitude changes."""

example_vectors_code = """example_pairs = {
    \"Same direction, different magnitude\": (
        np.array([1.0, 1.0, 1.0]),
        np.array([2.0, 2.0, 2.0])
    ),
    \"Perpendicular vectors\": (
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0])
    ),
    \"Opposite direction\": (
        np.array([1.0, -1.0, 0.5]),
        np.array([-1.0, 1.0, -0.5])
    ),
    \"Unrelated random vectors\": (
        np.array([0.7, -0.2, 0.4]),
        np.array([-0.1, 0.6, -0.3])
    ),
}

for label, (vec_a, vec_b) in example_pairs.items():
    sims = compute_all_similarities(vec_a, vec_b)
    print(f"--- {label} ---")
    print(f"Vector A: {vec_a}")
    print(f"Vector B: {vec_b}")
    print(f"Cosine similarity: {sims['cosine']:.3f}")
    print(f"L2 distance:      {sims['l2']:.3f}")
    print(f"Dot product:      {sims['dot']:.3f}")
    print()
"""

section_angles_md = """## 2. How metrics change with vector angles
Cosine is angle-based, L2 cares about absolute positions, and the dot product mirrors cosine only when vectors are normalized."""

angle_code = """angles = np.linspace(0, np.pi, 181)
vec1 = np.array([1.0, 0.0])

cosine_scores = []
l2_scores = []
dot_scores = []

for angle in angles:
    vec2 = np.array([np.cos(angle), np.sin(angle)])
    cosine_scores.append(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))
    l2_scores.append(np.linalg.norm(vec1 - vec2))
    dot_scores.append(np.dot(vec1, vec2))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].plot(np.degrees(angles), cosine_scores, color=\"#2563eb\", linewidth=2)
axes[0].set_title(\"Cosine Similarity vs Angle\")
axes[0].set_xlabel(\"Angle (degrees)\")
axes[0].set_ylabel(\"Cosine similarity\")
axes[0].grid(alpha=0.3)

axes[1].plot(np.degrees(angles), l2_scores, color=\"#dc2626\", linewidth=2)
axes[1].set_title(\"L2 Distance vs Angle\")
axes[1].set_xlabel(\"Angle (degrees)\")
axes[1].set_ylabel(\"Distance (lower is better)\")
axes[1].grid(alpha=0.3)

axes[2].plot(np.degrees(angles), dot_scores, color=\"#16a34a\", linewidth=2)
axes[2].set_title(\"Dot Product vs Angle\")
axes[2].set_xlabel(\"Angle (degrees)\")
axes[2].set_ylabel(\"Dot product\")
axes[2].axhline(0, color=\"black\", linewidth=1, linestyle=\"--\", alpha=0.4)
axes[2].grid(alpha=0.3)

plt.suptitle(\"How Similarity Metrics React to Vector Angles\", fontsize=16, fontweight=\"bold\")
plt.tight_layout()
plt.show()
"""

section_corpus_md = """## 3. Build a tiny semantic corpus
We will embed twelve curated snippets that mimic Wikipedia explanations across AI/ML, DevOps, Security, Algorithms, and everyday topics."""

snippets_code = """sample_snippets = [
    {
        \"topic\": \"Transformers\",
        \"category\": \"AI/ML\",
        \"text\": \"Transformer architectures rely on self-attention layers to weigh every token against every other token, enabling parallel modeling of long-range dependencies in language.\"
    },
    {
        \"topic\": \"Reinforcement Learning\",
        \"category\": \"AI/ML\",
        \"text\": \"Reinforcement learning optimizes behavior by rewarding sequences of actions that increase cumulative return, often through policy gradients or value iteration.\"
    },
    {
        \"topic\": \"Large Language Model Fine-Tuning\",
        \"category\": \"AI/ML\",
        \"text\": \"Instruction fine-tuning steers a pretrained language model toward conversational alignment using curated prompt-completion datasets.\"
    },
    {
        \"topic\": \"Vector Databases\",
        \"category\": \"Data Infra\",
        \"text\": \"Vector databases store high-dimensional embeddings, pair them with metadata, and use ANN indexes such as HNSW to retrieve nearest neighbors quickly.\"
    },
    {
        \"topic\": \"Kubernetes\",
        \"category\": \"DevOps\",
        \"text\": \"Kubernetes schedules containers across clusters, reconciling desired and current state through control loops, health probes, and declarative manifests.\"
    },
    {
        \"topic\": \"Continuous Delivery\",
        \"category\": \"DevOps\",
        \"text\": \"Continuous delivery automates build, test, and deployment pipelines so that every change can be promoted confidently behind feature flags.\"
    },
    {
        \"topic\": \"Observability\",
        \"category\": \"DevOps\",
        \"text\": \"Observability stitches together traces, metrics, and logs, giving engineers the context needed to triage latency regressions in distributed systems.\"
    },
    {
        \"topic\": \"Zero Trust\",
        \"category\": \"Security\",
        \"text\": \"Zero trust architectures authenticate and authorize every request, segmenting networks so that lateral movement is blocked even after a breach.\"
    },
    {
        \"topic\": \"Differential Privacy\",
        \"category\": \"Security\",
        \"text\": \"Differential privacy injects calibrated noise into query results so analysts learn aggregate trends without exposing any single individual's contribution.\"
    },
    {
        \"topic\": \"Graph Algorithms\",
        \"category\": \"Algorithms\",
        \"text\": \"Graph algorithms such as PageRank, Dijkstra, and maximum flow reason over vertices and edges to surface connected structure in data.\"
    },
    {
        \"topic\": \"Sorting Networks\",
        \"category\": \"Algorithms\",
        \"text\": \"Sorting networks execute compare-and-swap stages in parallel, making them ideal for hardware accelerators that need predictable control flow.\"
    },
    {
        \"topic\": \"Baking Bread\",
        \"category\": \"Everyday\",
        \"text\": \"Baking sourdough bread requires long fermentation so wild yeast can develop flavor before the loaf is scored and baked in steam.\"
    },
]

snippet_df = pd.DataFrame(sample_snippets)
snippet_df
"""

section_embeddings_md = """## 4. Generate real embeddings
We reuse the `EmbeddingGenerator` class so the notebook mirrors the production pipeline."""

embedding_code = """embedder = EmbeddingGenerator()
snippet_texts = snippet_df[\"text\"].tolist()
snippet_embeddings = embedder.generate_embeddings(snippet_texts, batch_size=8, show_progress=False)
snippet_norms = np.linalg.norm(snippet_embeddings, axis=1, keepdims=True)
snippet_df[\"vector_norm\"] = snippet_norms.flatten()
snippet_df
"""

section_matrix_md = """## 5. Inspect the cosine similarity matrix
Cosine similarity measures directional agreement between embeddings. Similar topics should produce brighter squares."""

matrix_code = """normalized_embeddings = snippet_embeddings / snippet_norms
cosine_matrix = normalized_embeddings @ normalized_embeddings.T
cosine_df = pd.DataFrame(cosine_matrix, index=snippet_df[\"topic\"], columns=snippet_df[\"topic\"])
display(cosine_df.round(3))

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(cosine_matrix, cmap=\"viridis\", vmin=-1, vmax=1)
ax.set_xticks(range(len(snippet_df)))
ax.set_yticks(range(len(snippet_df)))
ax.set_xticklabels(snippet_df[\"topic\"], rotation=60, ha=\"right\")
ax.set_yticklabels(snippet_df[\"topic\"])
ax.set_title(\"Cosine Similarity Heatmap (snippet embeddings)\")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.show()

category_stats = []
for category in snippet_df[\"category\"].unique():
    mask = snippet_df[\"category\"] == category
    intra = cosine_matrix[np.ix_(mask, mask)]
    if intra.shape[0] > 1:
        tri = intra[np.triu_indices_from(intra, k=1)]
        avg_intra = float(tri.mean())
    else:
        avg_intra = float(\"nan\")
    inter = cosine_matrix[np.ix_(mask, ~mask)]
    avg_inter = float(inter.mean()) if inter.size else float(\"nan\")
    category_stats.append(
        {
            \"category\": category,
            \"avg_intra_cosine\": round(avg_intra, 3) if not np.isnan(avg_intra) else None,
            \"avg_inter_cosine\": round(avg_inter, 3) if not np.isnan(avg_inter) else None,
        }
    )

pd.DataFrame(category_stats)
"""

section_dimred_md = """## 6. Visualize the embedding space
PCA preserves global variance while t-SNE emphasizes local neighborhoods. Consistent clusters mean the embeddings capture category structure."""

dimred_code = """unique_categories = snippet_df[\"category\"].unique()
palette = plt.cm.get_cmap(\"tab10\", len(unique_categories))

pca = PCA(n_components=2, random_state=42)
pca_coords = pca.fit_transform(snippet_embeddings)

tsne = TSNE(n_components=2, random_state=42, perplexity=min(10, len(snippet_embeddings) - 1))
tsne_coords = tsne.fit_transform(snippet_embeddings)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for idx, category in enumerate(unique_categories):
    mask = snippet_df[\"category\"] == category
    axes[0].scatter(
        pca_coords[mask, 0],
        pca_coords[mask, 1],
        label=category,
        s=70,
        alpha=0.8,
        color=palette(idx),
        edgecolors=\"white\",
        linewidth=0.7,
    )
axes[0].set_title(\"PCA (linear, preserves global variance)\")
axes[0].set_xlabel(\"PC 1\")
axes[0].set_ylabel(\"PC 2\")
axes[0].grid(alpha=0.3)

for idx, category in enumerate(unique_categories):
    mask = snippet_df[\"category\"] == category
    axes[1].scatter(
        tsne_coords[mask, 0],
        tsne_coords[mask, 1],
        label=category,
        s=70,
        alpha=0.8,
        color=palette(idx),
        edgecolors=\"white\",
        linewidth=0.7,
    )
axes[1].set_title(\"t-SNE (non-linear, preserves neighborhoods)\")
axes[1].set_xlabel(\"Component 1\")
axes[1].set_ylabel(\"Component 2\")
axes[1].grid(alpha=0.3)

handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc=\"lower center\", ncol=len(unique_categories), bbox_to_anchor=(0.5, -0.02))
plt.suptitle(\"Embedding Space Projections\", fontsize=16, fontweight=\"bold\")
plt.tight_layout()
plt.show()
"""

section_metrics_md = """## 7. Compare metrics on live semantic queries
We reuse the embeddings above and rank matches with cosine, dot product, and L2 to see how the ordering changes."""

search_code = """embedding_norms_flat = snippet_norms.flatten()

def rank_snippets(query: str, metric: str = \"cosine\", top_k: int = 3):
    query_vec = embedder.model.encode([query], convert_to_numpy=True)[0]
    if metric == \"cosine\":
        query_norm = np.linalg.norm(query_vec)
        scores = (snippet_embeddings @ query_vec) / (embedding_norms_flat * query_norm)
        order = np.argsort(scores)[::-1]
        better_is = \"higher\"
    elif metric == \"dot\":
        scores = snippet_embeddings @ query_vec
        order = np.argsort(scores)[::-1]
        better_is = \"higher\"
    elif metric == \"l2\":
        scores = np.linalg.norm(snippet_embeddings - query_vec, axis=1)
        order = np.argsort(scores)
        better_is = \"lower\"
    else:
        raise ValueError(\"metric must be 'cosine', 'dot', or 'l2'\")

    hits = []
    for rank, idx in enumerate(order[:top_k], start=1):
        hits.append(
            {
                \"rank\": rank,
                \"topic\": snippet_df.loc[idx, \"topic\"],
                \"category\": snippet_df.loc[idx, \"category\"],
                \"score\": float(scores[idx]),
                \"better_is\": better_is,
            }
        )
    return hits


test_queries = [
    {\"query\": \"how do transformers leverage self-attention for language modeling\", \"expect\": \"AI/ML\"},
    {\"query\": \"strategies for rolling out microservices in production\", \"expect\": \"DevOps\"},
    {\"query\": \"protect network access with least privilege principles\", \"expect\": \"Security\"},
    {\"query\": \"compare sorting approaches for parallel processors\", \"expect\": \"Algorithms\"},
]

for record in test_queries:
    print(f"🔍 Query: \"{record['query']}\" (expect {record['expect']})")
    for metric in [\"cosine\", \"dot\", \"l2\"]:
        hits = rank_snippets(record[\"query\"], metric=metric, top_k=3)
        readable = \" | \\n".join(
            f"{hit['rank']}. {hit['topic']} [{hit['category']}] ({hit['score']:.3f})" for hit in hits
        )
        qualifier = \"higher better\" if hits[0][\"better_is\"] == \"higher\" else \"lower better\"
        print(f"  {metric.upper():<6}: {readable} ← {qualifier}")
    print()
"""

section_chunking_md = """## 8. Bonus: visualize chunking impact
Short overlapping chunks preserve context for embeddings. Below we chunk an explanatory paragraph and inspect the results."""

chunking_code = """sample_article = \"\"\"
Semantic search systems break long encyclopedic articles into overlapping windows so each vector encodes a coherent idea. 
Chunk overlap keeps entity names and definitions connected across boundaries, which improves recall.
Vector databases then store every chunk with metadata such as article title, section header, and source URL.
When users search for a concept like \"container networking policies\", the system only needs to return the top-scoring chunks rather
than entire articles, which keeps responses focused.\"\"\"

chunks = chunk_article(sample_article, chunk_size=350, overlap=80)
print(f"Created {len(chunks)} chunks\n")
for chunk in chunks:
    preview = chunk['text'].replace('\n', ' ')[:120]
    suffix = '...' if len(chunk['text']) > 120 else ''
    print(f"Chunk {chunk['chunk_index']} | chars: {chunk['char_count']} | paragraphs: {chunk['paragraph_count']}")
    print(f"  Preview: {preview}{suffix}")
    print()
"""

summary_md = """## ✅ Key takeaways
- **Cosine similarity** is the most stable metric for sentence embeddings because it ignores magnitude and focuses on semantic direction.
- **Embeddings of related topics cluster** tightly in both PCA and t-SNE projections, confirming that the `EmbeddingGenerator` produces meaningful vectors.
- **Metric choice influences ranking**: dot product favors larger‑norm vectors, while L2 penalizes magnitude differences, so cosine generally returns the cleanest semantic ordering.
- **Chunking strategy matters**: overlapping windows preserve context, which directly improves the quality of stored vectors and downstream semantic search results.

**Next explorations**
1. Swap in real chunks from the ingestion pipeline (load `data/processed_chunks.json`).
2. Experiment with alternative dimensionality reduction methods such as UMAP.
3. Extend the metric comparison to include approximate nearest-neighbor indexes from `vector_store.py`.
"""

def make_markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True)
    }


def make_code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True)
    }


cells.append(make_markdown_cell(intro_md))
cells.append(make_markdown_cell(usage_md))
cells.append(make_code_cell(setup_code))
cells.append(make_markdown_cell(section_vectors_md))
cells.append(make_code_cell(example_vectors_code))
cells.append(make_markdown_cell(section_angles_md))
cells.append(make_code_cell(angle_code))
cells.append(make_markdown_cell(section_corpus_md))
cells.append(make_code_cell(snippets_code))
cells.append(make_markdown_cell(section_embeddings_md))
cells.append(make_code_cell(embedding_code))
cells.append(make_markdown_cell(section_matrix_md))
cells.append(make_code_cell(matrix_code))
cells.append(make_markdown_cell(section_dimred_md))
cells.append(make_code_cell(dimred_code))
cells.append(make_markdown_cell(section_metrics_md))
cells.append(make_code_cell(search_code))
cells.append(make_markdown_cell(section_chunking_md))
cells.append(make_code_cell(chunking_code))
cells.append(make_markdown_cell(summary_md))

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10",
            "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

dest = Path("notebooks/similarity_exploration.ipynb")
dest.parent.mkdir(parents=True, exist_ok=True)
with dest.open("w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=2)

print(f"Notebook written to {dest.resolve()}")
