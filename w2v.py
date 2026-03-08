"""
Word2Vec: Skip-Gram with Negative Sampling (SGNS)
Pure NumPy implementation — no ML frameworks for JetBrains assetment.

Dataset: Text8 (first 1M chars of cleaned Wikipedia)
       
"""

import os
import re
import time
import urllib.request
import collections
import numpy as np

# Hyper-parameters

EMBED_DIM       = 100      # embedding dimensionality
WINDOW          = 5        # max context window radius
NEG_SAMPLES     = 5        # K negative samples per positive pair
MIN_FREQ        = 5        # discard words appearing < MIN_FREQ times
SUBSAMPLE_T     = 1e-4     # subsampling threshold (frequent-word thinning)
LEARNING_RATE   = 0.025    # initial learning rate (linearly decayed)
EPOCHS          = 3        # passes over the corpus
BATCH_SIZE      = 512      # centre words processed per gradient update
NEG_DIST_POW    = 0.75     # unigram^0.75 for negative-sampling distribution
SEED            = 42

# 1. Dataa helpers
def download_text8(path: str = "text8.txt") -> str:
    """Download and cache the text8 corpus (~17 M tokens)."""
    if not os.path.exists(path):
        url = "http://mattmahoney.net/dc/text8.zip"
        zip_path = path + ".zip"
        print(f"Downloading text8 from {url} …")
        urllib.request.urlretrieve(url, zip_path)
        import zipfile
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall()          # extracts file named "text8"
        os.rename("text8", path)
        os.remove(zip_path)
        print("Download complete.")
    return path


def build_vocab(tokens: list[str], min_freq: int):
    """
    Return:
      word2idx  : str → int
      idx2word  : list[str]
      freqs     : np.ndarray of raw counts (indexed by word idx)
    """
    counts = collections.Counter(tokens)
    vocab  = [(w, c) for w, c in counts.items() if c >= min_freq]
    vocab.sort(key=lambda x: -x[1])           # sort by descending frequency
    idx2word = [w for w, _ in vocab]
    word2idx = {w: i for i, w in enumerate(idx2word)}
    freqs    = np.array([c for _, c in vocab], dtype=np.float64)
    return word2idx, idx2word, freqs


def subsample_tokens(token_ids: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """`
    Keeps the array compact so training is faster.
    """
    total = freqs.sum()
    fw    = freqs[token_ids] / total          # relative frequency of each token
    keep  = np.sqrt(SUBSAMPLE_T / np.maximum(fw, 1e-12))
    keep  = np.minimum(keep, 1.0)
    mask  = np.random.random(len(token_ids)) < keep
    return token_ids[mask]


def build_neg_table(freqs: np.ndarray, table_size: int = 10_000_000) -> np.ndarray:
    """
    Pre-build a large integer table for O(1) negative sampling.
    Each word w occupies  freq(w)^NEG_DIST_POW slots.
    """
    powered = freqs ** NEG_DIST_POW
    powered /= powered.sum()
    return np.random.choice(len(freqs), size=table_size, p=powered)

# 2. Model

class Word2Vec:
    """Skip-Gram with Negative Sampling"""

    def __init__(self, vocab_size: int, embed_dim: int, rng: np.random.Generator):
        # W_in  : centre-word  embeddings  (V × D)
        # W_out : context-word embeddings  (V × D)
        self.W_in  = (rng.random((vocab_size, embed_dim)).astype(np.float32) - 0.5) / embed_dim
        self.W_out = np.zeros((vocab_size, embed_dim), dtype=np.float32)

    # Core maths

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid, works on arrays of any shape."""
        return np.where(x >= 0,
                        1.0 / (1.0 + np.exp(-x)),
                        np.exp(x) / (1.0 + np.exp(x)))

    def sgns_loss_and_grad(
        self,
        centre_ids:  np.ndarray,   # (B,)
        context_ids: np.ndarray,   # (B,)
        neg_ids:     np.ndarray,   # (B, K)
    ) -> float:
        """
        Vectorised forward + backward pass for a mini-batch.

        Returns the average negative log-likelihood (for logging only).
        Gradients are accumulated directly into W_in / W_out.

        Shapes
        ------
        u_c  : (B, D)
        v_o  : (B, D)
        v_neg: (B, K, D)
        """
        B, K = neg_ids.shape
        D    = self.W_in.shape[1]

        u_c   = self.W_in[centre_ids]          # (B, D)
        v_o   = self.W_out[context_ids]        # (B, D)
        v_neg = self.W_out[neg_ids]            # (B, K, D)

        #positive pair
        # score_pos[b] = v_o[b] * u_c[b]
        score_pos = np.einsum("bd,bd->b", u_c, v_o)           # (B,)
        sig_pos   = self._sigmoid(score_pos)                   # (B,)
        # log σ(score_pos)
        loss_pos  = -np.log(sig_pos + 1e-10).mean()

        # negative pairs
        # score_neg[b,k] = v_neg[b,k] * u_c[b]
        score_neg = np.einsum("bd,bkd->bk", u_c, v_neg)       # (B, K)
        sig_neg   = self._sigmoid(score_neg)                   # (B, K)
        # log sigmoid(−score_neg) = log(1 − sigmoid(score_neg))
        loss_neg  = -np.log(1.0 - sig_neg + 1e-10).mean()

        loss = loss_pos + loss_neg

        # gradients 
        # d_pos[b]   = sigmoid(score_pos[b]) − 1        shape (B,)
        # d_neg[b,k] = sigmoid(score_neg[b,k])          shape (B, K)
        delta_pos = (sig_pos - 1.0)[:, None]      # (B, 1)  — broadcast over D
        delta_neg = sig_neg                        # (B, K)

        # del L/del u_c = d_pos * v_o + sigma_k d_neg[:,k] * v_neg[:,k]
        grad_u_c = (delta_pos * v_o                                       # (B, D)
                    + np.einsum("bk,bkd->bd", delta_neg, v_neg))          # (B, D)

        # del L/del v_o = d_pos * u_c
        grad_v_o = delta_pos * u_c                                         # (B, D)

        # del L/del v_neg[b,k] = d_neg[b,k] * u_c[b]
        grad_v_neg = delta_neg[:, :, None] * u_c[:, None, :]              # (B, K, D)

        #  parameter updates (SGD) 
        lr = self._lr

        # Accumulate gradients for repeated indices (np.add.at is unbuffered)
        np.add.at(self.W_in,  centre_ids,  -lr * grad_u_c)
        np.add.at(self.W_out, context_ids, -lr * grad_v_o)
        # neg_ids shape (B, K) --> flatten for np.add.at
        np.add.at(self.W_out, neg_ids.ravel(),
                  (-lr * grad_v_neg).reshape(-1, D))

        return float(loss)

    
    # Training entry-point

    def train(
        self,
        corpus:    np.ndarray,    # subsampled token ids
        neg_table: np.ndarray,    # pre-built negative-sampling table
        lr0:       float = LEARNING_RATE,
        epochs:    int   = EPOCHS,
        window:    int   = WINDOW,
        batch_sz:  int   = BATCH_SIZE,
        neg_k:     int   = NEG_SAMPLES,
    ):
        rng        = np.random.default_rng(SEED)
        total_words = len(corpus) * epochs
        words_seen  = 0
        t0          = time.time()

        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            n_batches  = 0

            # Collect all (centre, context) pairs for this epoch
            # We build them on-the-fly in a streaming fashion to save RAM.
            centre_buf  = []
            context_buf = []

            for i, centre_id in enumerate(corpus):
                # Dynamic window: sample actual radius uniformly in [1, window]
                radius = rng.integers(1, window + 1)
                lo = max(0, i - radius)
                hi = min(len(corpus), i + radius + 1)

                for j in range(lo, hi):
                    if j == i:
                        continue
                    centre_buf.append(centre_id)
                    context_buf.append(corpus[j])

                # Flush when buffer is large enough
                if len(centre_buf) >= batch_sz:
                    words_seen += batch_sz
                    self._lr    = lr0 * max(1 - words_seen / (total_words + 1), 1e-4)

                    c_arr = np.array(centre_buf[:batch_sz],  dtype=np.int32)
                    o_arr = np.array(context_buf[:batch_sz], dtype=np.int32)
                    n_arr = rng.choice(neg_table, size=(batch_sz, neg_k))

                    loss = self.sgns_loss_and_grad(c_arr, o_arr, n_arr.astype(np.int32))
                    epoch_loss += loss
                    n_batches  += 1

                    centre_buf  = centre_buf[batch_sz:]
                    context_buf = context_buf[batch_sz:]

                # Progress print every ~500 k centre words
                if i % 500_000 == 0 and i > 0:
                    elapsed = time.time() - t0
                    pct     = 100 * words_seen / total_words
                    avg_loss = epoch_loss / max(n_batches, 1)
                    print(f"  epoch {epoch} | {pct:5.1f}% | "
                          f"loss {avg_loss:.4f} | {elapsed:.0f}s elapsed")

            avg = epoch_loss / max(n_batches, 1)
            print(f"Epoch {epoch}/{epochs} done — avg loss: {avg:.4f}")
    
    # inference helpers

    def get_embedding(self, word: str, word2idx: dict) -> np.ndarray:
        idx = word2idx[word]
        return self.W_in[idx]

    def most_similar(self, word: str, word2idx: dict, idx2word: list,
                     top_n: int = 10) -> list[tuple[str, float]]:
        """Cosine-similarity nearest neighbours in W_in."""
        vec   = self.get_embedding(word, word2idx)
        norms = np.linalg.norm(self.W_in, axis=1, keepdims=True) + 1e-10
        sims  = (self.W_in @ vec) / (norms.ravel() * (np.linalg.norm(vec) + 1e-10))
        top   = np.argsort(-sims)[1 : top_n + 1]      # skip self (index 0 after sort)
        return [(idx2word[i], float(sims[i])) for i in top]

    def analogy(self, pos1: str, neg1: str, pos2: str,
                word2idx: dict, idx2word: list, top_n: int = 5):
        """
        Solve: pos1 ~ neg1 + pos2 ≈ ?
        Classic example: king ~ man + woman ≈ queen
        """
        def emb(w):
            return self.W_in[word2idx[w]]

        query = emb(pos1) - emb(neg1) + emb(pos2)
        query /= np.linalg.norm(query) + 1e-10

        norms = np.linalg.norm(self.W_in, axis=1) + 1e-10
        sims  = (self.W_in @ query) / norms

        exclude = {word2idx.get(w) for w in (pos1, neg1, pos2)}
        results = []
        for idx in np.argsort(-sims):
            if idx not in exclude:
                results.append((idx2word[idx], float(sims[idx])))
            if len(results) == top_n:
                break
        return results



# 3. Main


def main():
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    #  load corpus
    corpus_path = download_text8()
    print("Reading corpus …")
    with open(corpus_path) as f:
        raw = f.read()
    tokens = raw.strip().split()
    print(f"  Raw tokens : {len(tokens):,}")

    # vocabulary 
    word2idx, idx2word, freqs = build_vocab(tokens, MIN_FREQ)
    vocab_size = len(idx2word)
    print(f"  Vocabulary : {vocab_size:,} words (min_freq={MIN_FREQ})")

    # Convert corpus to integer ids (drop OOV)
    token_ids = np.array([word2idx[t] for t in tokens if t in word2idx],
                         dtype=np.int32)
    print(f"  Tokens kept: {len(token_ids):,}")

    #  subsamplin
    token_ids = subsample_tokens(token_ids, freqs)
    print(f"  After subsampling: {len(token_ids):,}")

    #  negative-sampling table 
    print("Building negative-sampling table …")
    neg_table = build_neg_table(freqs)

    #  model 
    model = Word2Vec(vocab_size, EMBED_DIM, rng)
    print(f"\nTraining Skip-Gram + NS  |  V={vocab_size}  D={EMBED_DIM}  "
          f"window={WINDOW}  K={NEG_SAMPLES}  epochs={EPOCHS}\n")

    model.train(
        corpus    = token_ids,
        neg_table = neg_table,
        lr0       = LEARNING_RATE,
        epochs    = EPOCHS,
        window    = WINDOW,
        batch_sz  = BATCH_SIZE,
        neg_k     = NEG_SAMPLES,
    )

    # save embeddings 
    out_path = "embeddings.npz"
    np.savez(out_path,
             W_in     = model.W_in,
             W_out    = model.W_out,
             idx2word = np.array(idx2word))
    print(f"\nEmbeddings saved to {out_path}")

    # quick evaluation
    print("\n--- Nearest neighbours ---")
    for probe in ["king", "france", "computer", "music", "river"]:
        if probe in word2idx:
            nbrs = model.most_similar(probe, word2idx, idx2word, top_n=6)
            nbr_str = ", ".join(f"{w}({s:.3f})" for w, s in nbrs)
            print(f"  {probe:12s}: {nbr_str}")

    print("\n--- Analogy: king − man + woman = ? ---")
    for pos1, neg1, pos2 in [("king", "man", "woman"),
                              ("paris", "france", "germany"),
                              ("bigger", "big", "small")]:
        if all(w in word2idx for w in (pos1, neg1, pos2)):
            results = model.analogy(pos1, neg1, pos2, word2idx, idx2word)
            res_str = ", ".join(f"{w}({s:.3f})" for w, s in results)
            print(f"  {pos1} − {neg1} + {pos2} ≈  {res_str}")


if __name__ == "__main__":
    main()