"""End-to-end demo of embedalign.

Simulates a vector database migration scenario using two different
TF-IDF + SVD configurations as stand-ins for two different embedding
models. Measures retrieval quality before and after alignment.
"""

import json
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

from embedalign import (
    ProcrustesAligner,
    ScaledProcrustesAligner,
    AffineAligner,
    recall_at_k,
    mean_reciprocal_rank,
    select_calibration_set,
)


CORPUS = [
    "Neural networks learn representations through backpropagation",
    "Gradient descent optimizes the loss function iteratively",
    "Transformers use self-attention to model sequence dependencies",
    "Convolutional layers extract spatial features from images",
    "Recurrent networks maintain hidden state across time steps",
    "Batch normalization stabilizes training of deep networks",
    "Dropout regularization prevents overfitting in neural networks",
    "Learning rate schedules control optimization convergence speed",
    "Residual connections enable training of very deep architectures",
    "Attention mechanisms allow focusing on relevant input parts",
    "Embedding layers map discrete tokens to continuous vectors",
    "Softmax converts logits to probability distributions over classes",
    "Cross-entropy loss measures divergence between predictions and labels",
    "Weight initialization affects convergence speed and final performance",
    "Data augmentation increases effective training set diversity",
    "Transfer learning reuses features from pre-trained models",
    "Fine-tuning adapts pre-trained weights to downstream tasks",
    "Knowledge distillation compresses large models into smaller ones",
    "Pruning removes unnecessary weights to reduce model size",
    "Quantization reduces numerical precision to speed up inference",
    "Mixed precision training uses both float16 and float32 arithmetic",
    "Distributed training parallelizes computation across multiple GPUs",
    "Federated learning trains models without centralizing data",
    "Reinforcement learning optimizes policies through trial and error",
    "Policy gradient methods estimate gradients of expected reward",
    "Value functions estimate expected future returns from states",
    "Actor-critic methods combine policy and value learning",
    "Exploration strategies balance exploiting known rewards with discovering new ones",
    "Reward shaping provides intermediate feedback to guide learning",
    "Model-based RL learns a dynamics model for planning",
    "Generative adversarial networks train a generator against a discriminator",
    "Variational autoencoders learn latent representations with probabilistic encoders",
    "Diffusion models generate data by reversing a noise process",
    "Flow-based models use invertible transformations for exact likelihood",
    "Autoregressive models generate sequences one element at a time",
    "Contrastive learning aligns representations of augmented views",
    "Self-supervised learning creates labels from the data itself",
    "Few-shot learning adapts to new tasks with minimal examples",
    "Meta-learning trains models to learn new tasks quickly",
    "Continual learning avoids catastrophic forgetting across tasks",
    "Graph neural networks propagate information along graph edges",
    "Message passing aggregates neighbor features in graph networks",
    "Spectral graph convolutions operate in the frequency domain",
    "Point cloud networks process unordered 3D point sets",
    "Capsule networks encode part-whole relationships explicitly",
    "Neural architecture search automates network design",
    "Hyperparameter optimization tunes model configuration automatically",
    "Bayesian optimization balances exploration and exploitation efficiently",
    "Ensemble methods combine multiple models for better predictions",
    "Boosting trains models sequentially to correct previous errors",
    "Random forests aggregate predictions from many decision trees",
    "Support vector machines find maximum margin decision boundaries",
    "Kernel methods project data into higher-dimensional feature spaces",
    "Gaussian processes provide probabilistic predictions with uncertainty",
    "Principal component analysis finds directions of maximum variance",
    "T-SNE visualizes high-dimensional data in two dimensions",
    "UMAP preserves both local and global structure in embeddings",
    "Clustering algorithms group similar data points together",
    "K-means partitions data into k clusters by centroid proximity",
    "DBSCAN finds clusters of arbitrary shape using density",
    "Tokenizers split text into subword units for language models",
    "Byte pair encoding merges frequent character pairs iteratively",
    "WordPiece tokenization maximizes likelihood of the training corpus",
    "Positional encodings inject sequence order into transformer inputs",
    "Layer normalization standardizes activations within each sample",
    "Multi-head attention runs several attention functions in parallel",
    "Masked language modeling predicts randomly hidden tokens",
    "Causal language modeling predicts the next token autoregressively",
    "Sequence-to-sequence models map input sequences to output sequences",
    "Beam search explores multiple decoding paths simultaneously",
    "Nucleus sampling truncates the probability tail for diverse generation",
    "Temperature scaling controls the sharpness of output distributions",
    "Prompt engineering designs inputs to elicit desired model behavior",
    "In-context learning adapts model behavior through example demonstrations",
    "Chain-of-thought prompting improves reasoning through intermediate steps",
    "Retrieval-augmented generation grounds responses in retrieved documents",
    "Vector databases store and search embeddings for similarity retrieval",
    "Approximate nearest neighbor search trades accuracy for query speed",
    "Locality-sensitive hashing maps similar items to the same buckets",
    "Product quantization compresses vectors for efficient storage and search",
    "Inverted file indexing partitions the vector space for faster search",
    "HNSW graphs enable logarithmic-time approximate nearest neighbor search",
    "Sparse retrieval uses term matching for document retrieval",
    "Dense retrieval encodes queries and documents as continuous vectors",
    "Hybrid retrieval combines sparse and dense signals for better recall",
    "Cross-encoders jointly encode query-document pairs for precise scoring",
    "Bi-encoders independently encode queries and documents for fast retrieval",
    "Reranking refines initial retrieval results with a more expensive model",
    "Document chunking splits long texts into retrieval-friendly segments",
    "Overlap between chunks preserves context at segment boundaries",
    "Semantic similarity measures how closely two texts match in meaning",
    "Cosine similarity computes the angle between two embedding vectors",
    "Euclidean distance measures straight-line separation in vector space",
    "Manhattan distance sums absolute differences across dimensions",
    "Mahalanobis distance accounts for correlations between dimensions",
    "Embedding dimensionality affects the expressiveness and cost of retrieval",
    "Matryoshka representations allow truncating embeddings with graceful degradation",
    "Model distillation produces smaller embedding models with similar quality",
    "Hard negative mining selects challenging training examples for contrastive learning",
    "InfoNCE loss trains encoders by contrasting positive and negative pairs",
    "Sentence embeddings capture the meaning of entire sentences as vectors",
]


def create_embedding_models(dim: int = 64):
    """Create two 'embedding models' via TF-IDF + SVD with different configs.

    Model A uses character n-grams (2,4) with sublinear TF.
    Model B uses word n-grams (1,2) with L1 normalization.

    These produce embeddings in genuinely different vector spaces,
    simulating what happens when you switch embedding providers.
    """
    model_a = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 4),
        sublinear_tf=True, max_features=5000,
    )
    model_b = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2),
        sublinear_tf=False, norm="l1", max_features=5000,
    )

    tfidf_a = model_a.fit_transform(CORPUS)
    tfidf_b = model_b.fit_transform(CORPUS)

    svd_a = TruncatedSVD(n_components=dim, random_state=42)
    svd_b = TruncatedSVD(n_components=dim, random_state=123)

    return svd_a.fit_transform(tfidf_a), svd_b.fit_transform(tfidf_b)


def run_demo():
    """Run the full alignment demo and return results for chart generation."""
    print("embedalign: cross-model embedding space alignment")
    print("=" * 60)

    dim = 64
    n_docs = len(CORPUS)

    print(f"\n[1] Creating two embedding models ({n_docs} documents, {dim}D)...")
    emb_a, emb_b = create_embedding_models(dim)
    print(f"    Model A: {emb_a.shape}")
    print(f"    Model B: {emb_b.shape}")

    calibration_sizes = [10, 20, 50]
    ground_truth = np.arange(n_docs)
    results = {}

    for cal_size in calibration_sizes:
        print(f"\n--- Calibration size: {cal_size} ---")

        cal_indices = select_calibration_set(emb_a, cal_size, strategy="diverse")

        # Baseline: query model-B index with raw model-A vectors
        print("[2] Baseline (no alignment):")
        bl = {}
        for k in [1, 5, 10]:
            bl[f"recall@{k}"] = recall_at_k(emb_a, emb_b, ground_truth, k)
        bl["mrr"] = mean_reciprocal_rank(emb_a, emb_b, ground_truth)
        for key, val in bl.items():
            print(f"    {key}: {val:.3f}")

        # Align with each method
        aligners = {
            "Procrustes": ProcrustesAligner(),
            "Scaled Procrustes": ScaledProcrustesAligner(),
            "Affine": AffineAligner(regularization=1e-3),
        }

        method_results = {}
        for name, aligner in aligners.items():
            aligner.fit(emb_a[cal_indices], emb_b[cal_indices])
            aligned = aligner.transform(emb_a)

            mr = {}
            for k in [1, 5, 10]:
                mr[f"recall@{k}"] = recall_at_k(aligned, emb_b, ground_truth, k)
            mr["mrr"] = mean_reciprocal_rank(aligned, emb_b, ground_truth)

            print(f"[3] {name}:")
            for key in mr:
                delta = mr[key] - bl[key]
                print(f"    {key}: {mr[key]:.3f} ({delta:+.3f})")

            method_results[name] = mr

        results[cal_size] = {"baseline": bl, "methods": method_results}

    # Confidence scoring
    print("\n[4] Alignment confidence scores (Procrustes, 50 cal pairs):")
    aligner = ProcrustesAligner()
    cal_idx = select_calibration_set(emb_a, 50, strategy="diverse")
    aligner.fit(emb_a[cal_idx], emb_b[cal_idx])
    confidences = aligner.confidence(emb_a, emb_b, k=5)
    print(f"    mean={confidences.mean():.3f}  min={confidences.min():.3f}  max={confidences.max():.3f}")

    # Selection strategy comparison
    print("\n[5] Calibration selection strategy comparison (n=20):")
    strategy_results = {}
    for strategy in ["random", "diverse", "boundary"]:
        ci = select_calibration_set(emb_a, 20, strategy=strategy)
        al = ProcrustesAligner().fit(emb_a[ci], emb_b[ci])
        aligned = al.transform(emb_a)
        r10 = recall_at_k(aligned, emb_b, ground_truth, k=10)
        mrr = mean_reciprocal_rank(aligned, emb_b, ground_truth)
        strategy_results[strategy] = {"recall@10": r10, "mrr": mrr}
        print(f"    {strategy:>10s}: Recall@10={r10:.3f}  MRR={mrr:.3f}")

    results["strategy_comparison"] = strategy_results
    print("\n" + "=" * 60)
    print("Done.")
    return results


def _to_python(obj):
    """Convert numpy types for JSON serialization."""
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    return obj


if __name__ == "__main__":
    results = run_demo()
    os.makedirs("docs", exist_ok=True)
    with open("docs/results.json", "w") as f:
        json.dump(_to_python(results), f, indent=2)
    print("\nResults saved to docs/results.json")
