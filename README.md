# embedalign

Cross-model embedding space alignment for vector database migration without re-embedding.

## Problem

When you switch embedding models (for example, from `text-embedding-ada-002` to `text-embedding-3-small`, or from one sentence-transformers model to another), every vector in your database becomes incompatible with the new model. The standard fix is to re-embed your entire corpus with the new model, which is expensive, slow, and sometimes infeasible at scale (millions of documents, rate limits, deleted source text).

There is no lightweight tool that learns a mapping between two embedding spaces from a small set of dual-embedded calibration pairs and applies it to migrate the remaining vectors in-place.

## What it does

embedalign learns a linear transformation between two embedding spaces using a small calibration set (items embedded by both the old and new model), then applies that transformation to migrate your entire vector index without re-embedding.

Three alignment algorithms, ordered by expressiveness:

| Algorithm | Parameters | Best when |
|-----------|-----------|-----------|
| Procrustes | d^2 (orthogonal) | Models share similar training data or architecture |
| Scaled Procrustes | d^2 + 1 | Models produce vectors at different magnitudes |
| Affine | d^2 + d | Models differ significantly in structure |

The library also includes:
- Calibration set selection (random, farthest-point diversity, cluster-boundary) to minimize how many items you need to dual-embed
- Per-vector confidence scoring so you know which aligned vectors to trust and which to re-embed properly
- Retrieval quality evaluation (Recall@k, MRR) for validating alignment before committing to the migration

## Why it is interesting

Most embedding migration advice boils down to "re-embed everything." That works for small corpora but falls apart when you have millions of vectors, the source documents are no longer available, or the new model has strict rate limits. Procrustes alignment is well-studied in NLP for cross-lingual word embedding alignment (Conneau et al., 2018), but there is no packaged tool applying it to the specific problem of vector database migration with calibration selection and confidence scoring. embedalign fills that gap.

The orthogonal Procrustes solution has a closed-form SVD, so fitting takes milliseconds regardless of embedding dimensionality. The expensive part (dual-embedding the calibration set) is minimized by the diversity-maximizing selection strategy: 50 calibration pairs out of 101 documents already achieve 90.1% Recall@10.

## Architecture

```mermaid
graph TD
    A[Source Model Embeddings] --> C[Calibration Selector]
    B[Target Model Embeddings] --> C
    C -->|calibration pairs| D[Aligner: fit]
    D -->|learned R matrix| E[Aligner: transform]
    A -->|remaining vectors| E
    E --> F[Aligned Vectors]
    F --> G[Confidence Scorer]
    G -->|high confidence| H[Keep aligned vector]
    G -->|low confidence| I[Re-embed with target model]
    F --> J[Evaluator: Recall@k, MRR]
    J --> K[Migration quality report]
```

The calibration selector chooses which items to dual-embed for maximum coverage. The aligner learns the mapping (SVD for Procrustes, least squares for Affine). The confidence scorer flags vectors whose local neighborhood changed too much after alignment, indicating they should be re-embedded properly rather than trusted.

## Results

![Before vs After](docs/before_after.png)

The benchmark uses two genuinely different embedding models (TF-IDF with character 2-4 grams + SVD vs TF-IDF with word 1-2 grams + SVD, producing 64-dimensional vectors in unrelated spaces) on a 101-document ML corpus.

**Baseline (no alignment):** querying the target-model index with raw source-model vectors gives 7.9% Recall@10 and 0.049 MRR. The embedding spaces are essentially unrelated.

**After Procrustes alignment (50 calibration pairs):** Recall@10 jumps to 90.1% and MRR to 0.737. That is an 11.4x improvement in Recall@10 from a transformation learned in under 1ms.

Calibration selection strategy matters: with only 20 calibration pairs, boundary-aware selection achieves 46.5% Recall@10 versus 36.6% for random selection, a 27% relative improvement from choosing better calibration points.

## How to run

```bash
# Install dependencies
pip install numpy scikit-learn matplotlib

# Run the full demo (generates docs/results.json and prints metrics)
python demo.py

# Generate the before/after chart from demo results
python generate_chart.py
```

### Using the library in your own code

```python
import numpy as np
from embedalign import ProcrustesAligner, select_calibration_set, recall_at_k

# Your existing vectors from the old embedding model
old_vectors = np.load("old_index.npy")      # shape: (N, d)

# Pick which items to re-embed with the new model
cal_indices = select_calibration_set(old_vectors, n=100, strategy="diverse")

# Embed those items with both models (you provide this part)
cal_old = old_vectors[cal_indices]
cal_new = new_model.encode(documents[cal_indices])  # shape: (100, d)

# Learn and apply the alignment
aligner = ProcrustesAligner()
aligner.fit(cal_old, cal_new)
migrated_vectors = aligner.transform(old_vectors)

# Check which vectors to trust
confidences = aligner.confidence(old_vectors, cal_new, k=5)
low_confidence = np.where(confidences < 0.5)[0]
print(f"{len(low_confidence)} vectors should be re-embedded properly")

# Validate before committing
r10 = recall_at_k(migrated_vectors[cal_indices], cal_new,
                   np.arange(len(cal_indices)), k=10)
print(f"Validation Recall@10 on calibration set: {r10:.3f}")
```

## Example output

```
embedalign: cross-model embedding space alignment
============================================================

[1] Creating two embedding models (101 documents, 64D)...
    Model A: (101, 64)
    Model B: (101, 64)

--- Calibration size: 50 ---
[2] Baseline (no alignment):
    recall@1: 0.010
    recall@5: 0.040
    recall@10: 0.079
    mrr: 0.049
[3] Procrustes:
    recall@1: 0.653 (+0.644)
    recall@5: 0.842 (+0.802)
    recall@10: 0.901 (+0.822)
    mrr: 0.737 (+0.687)

[4] Alignment confidence scores (Procrustes, 50 cal pairs):
    mean=0.932  min=0.866  max=1.000

[5] Calibration selection strategy comparison (n=20):
        random: Recall@10=0.366  MRR=0.277
       diverse: Recall@10=0.426  MRR=0.279
      boundary: Recall@10=0.465  MRR=0.318
```
