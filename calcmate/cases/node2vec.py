"""Structural node2vec embeddings over the case-similarity graph.

Deliberately independent of the retrievers' *text* embeddings: two cases
end up close here when they sit in the same neighbourhood of the
similarity graph (cases/similarity_graph.py), not because their wording is
similar.

node2vec is transductive - it only has vectors for cases present at
training time - so it never embeds a fresh query. CaseFallbackSolver uses
it to expand outward from a seed case that text retrieval already found.

Training (offline, ``python -m scripts.train_node2vec``):
  build_case_graph -> generate_walks -> train_skipgram -> save_embeddings
Runtime:
  load_embeddings -> nearest_cases

A hand-rolled biased walk + PyTorch skip-gram is used because gensim's
node2vec wheel needs a C toolchain to install.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import networkx as nx

from calcmate.config import NODE2VEC_EMBEDDINGS_PATH

DEFAULT_EMBEDDINGS_PATH = NODE2VEC_EMBEDDINGS_PATH

Embeddings = dict[str, list[float]]


# ---------------------------------------------------------------- random walks

def _biased_neighbor(graph: nx.Graph, previous: str | None, current: str, p: float, q: float) -> str | None:
    """Sample the next node in a 2nd-order random walk (the node2vec bias).

    p controls the likelihood of immediately revisiting `previous` (return
    parameter); q controls how far the walk explores away from `previous`'s
    neighborhood (in-out parameter). p=q=1 degenerates to an unbiased
    weighted walk (~DeepWalk).
    """
    neighbors = list(graph.neighbors(current))
    if not neighbors:
        return None

    previous_neighbors = set(graph.neighbors(previous)) if previous is not None else set()
    weights = []
    for neighbor in neighbors:
        base = graph[current][neighbor].get("weight", 1.0)
        if neighbor == previous:
            factor = 1.0 / p
        elif neighbor in previous_neighbors:
            factor = 1.0
        else:
            factor = 1.0 / q
        weights.append(base * factor)

    return random.choices(neighbors, weights=weights, k=1)[0]


def generate_walks(
    graph: nx.Graph, num_walks: int = 10, walk_length: int = 20, p: float = 1.0, q: float = 1.0
) -> list[list[str]]:
    nodes = list(graph.nodes)
    walks: list[list[str]] = []
    for _ in range(num_walks):
        random.shuffle(nodes)
        for start in nodes:
            walk = [start]
            previous: str | None = None
            current = start
            for _ in range(walk_length - 1):
                nxt = _biased_neighbor(graph, previous, current, p, q)
                if nxt is None:
                    break
                walk.append(nxt)
                previous, current = current, nxt
            walks.append(walk)
    return walks


# ---------------------------------------------------------------- skip-gram training

def train_skipgram(
    walks: list[list[str]],
    dim: int = 32,
    window: int = 5,
    epochs: int = 5,
    negative_samples: int = 5,
    learning_rate: float = 0.02,
    seed: int = 20260717,
) -> Embeddings:
    """Skip-gram with negative sampling over the walks, in PyTorch
    (equivalent in spirit to node2vec's usual gensim.Word2Vec backend)."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    random.seed(seed)

    vocabulary = sorted({node for walk in walks for node in walk})
    index_by_node = {node: i for i, node in enumerate(vocabulary)}
    vocab_size = len(vocabulary)
    if vocab_size == 0:
        return {}

    # Unigram^0.75 negative-sampling distribution (standard word2vec trick).
    frequency = [0] * vocab_size
    for walk in walks:
        for node in walk:
            frequency[index_by_node[node]] += 1
    freq_tensor = torch.tensor(frequency, dtype=torch.float32).clamp(min=1.0)
    neg_distribution = freq_tensor.pow(0.75)
    neg_distribution /= neg_distribution.sum()

    target_embed = nn.Embedding(vocab_size, dim)
    context_embed = nn.Embedding(vocab_size, dim)
    nn.init.uniform_(target_embed.weight, -0.5 / dim, 0.5 / dim)
    nn.init.zeros_(context_embed.weight)

    pairs: list[tuple[int, int]] = []
    for walk in walks:
        indices = [index_by_node[node] for node in walk]
        for center_pos, center in enumerate(indices):
            start = max(0, center_pos - window)
            end = min(len(indices), center_pos + window + 1)
            for context_pos in range(start, end):
                if context_pos != center_pos:
                    pairs.append((center, indices[context_pos]))

    if not pairs:
        return {node: target_embed.weight[i].tolist() for node, i in index_by_node.items()}

    optimizer = torch.optim.Adam(list(target_embed.parameters()) + list(context_embed.parameters()), lr=learning_rate)
    pairs_tensor = torch.tensor(pairs, dtype=torch.long)
    batch_size = min(512, len(pairs))

    for _epoch in range(epochs):
        perm = torch.randperm(pairs_tensor.shape[0])
        for start in range(0, len(perm), batch_size):
            batch = pairs_tensor[perm[start : start + batch_size]]
            centers, contexts = batch[:, 0], batch[:, 1]

            center_vecs = target_embed(centers)
            context_vecs = context_embed(contexts)
            positive_score = (center_vecs * context_vecs).sum(dim=1)
            positive_loss = -torch.log(torch.sigmoid(positive_score) + 1e-10)

            negative_idx = torch.multinomial(neg_distribution, negative_samples * len(centers), replacement=True)
            negative_idx = negative_idx.view(len(centers), negative_samples)
            negative_vecs = context_embed(negative_idx)
            negative_score = torch.bmm(negative_vecs, center_vecs.unsqueeze(2)).squeeze(2)
            negative_loss = -torch.log(torch.sigmoid(-negative_score) + 1e-10).sum(dim=1)

            loss = (positive_loss + negative_loss).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return {node: target_embed.weight[i].detach().tolist() for node, i in index_by_node.items()}


# ---------------------------------------------------------------- persistence + lookup

def save_embeddings(embeddings: Embeddings, path: Path | str = DEFAULT_EMBEDDINGS_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(embeddings), encoding="utf-8")


def load_embeddings(path: Path | str = DEFAULT_EMBEDDINGS_PATH) -> Embeddings:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def nearest_cases(seed_case_id: str, embeddings: Embeddings, top_k: int = 5) -> list[tuple[str, float]]:
    """Structural nearest neighbours of a case already in the graph."""
    if seed_case_id not in embeddings:
        return []
    seed_vector = embeddings[seed_case_id]
    scored = [
        (case_id, _cosine(seed_vector, vector))
        for case_id, vector in embeddings.items()
        if case_id != seed_case_id
    ]
    return sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]
