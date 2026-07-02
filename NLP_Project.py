"""
=============================================================
Neural Sentiment Classifier — NLP Course Project
Feed-Forward Neural Network with GloVe/Word2Vec Embeddings
=============================================================

"""

import numpy as np
import pandas as pd
import re
import pickle
import os
import argparse

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


DATASET_PATH  = "reviews.csv"          # CSV with columns: review, sentiment
GLOVE_PATH    = "glove.6B.100d.txt"    # pre-trained GloVe file
MODEL_SAVE    = "sentiment_model.pkl"  # saved model weights
EMBED_SAVE    = "embeddings.pkl"       # saved GloVe embeddings (for fast reload)
EMBEDDING_DIM = 100
BATCH_SIZE    = 64
EPOCHS        = 30
SEED          = 42


# ─────────────────────────────────────────────────────────────
# SPEC A  ▸  PREPROCESSING
# ─────────────────────────────────────────────────────────────

STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","it","this","that","was","are","be","been","as","i",
    "he","she","they","we","you","my","his","her","its","our","your","their",
    "have","has","had","do","does","did","will","would","could","should",
    "may","might","not","no","so","up","out","if","about","into","there",
    "here","can","also","just","than","then","when","where","who","which"
}

def preprocess_text(text, remove_stopwords=True):
    """
    Preprocessing pipeline:
      1. Lowercase
      2. Strip HTML tags  (<br />, <b>, etc.)
      3. Remove non-alpha characters
      4. Tokenize
      5. Remove stopwords  (reduces noise in mean-pooled vectors)
    """
    text = text.lower()
    text = re.sub(r"n\'t", " not", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    tokens = text.split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def load_glove_embeddings(glove_path, embedding_dim=100):
    """Load pre-trained GloVe embeddings from .txt file."""
    print(f"[INFO] Loading GloVe embeddings (dim={embedding_dim}) ...")
    embeddings = {}
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            word = parts[0]
            vec  = np.array(parts[1:], dtype=np.float32)
            if len(vec) == embedding_dim:
                embeddings[word] = vec
    print(f"[INFO] Loaded {len(embeddings):,} word vectors.")
    return embeddings


def text_to_vector(tokens, embeddings, embedding_dim=100):
    """
    Sentence vector via mean pooling over token embeddings.
    OOV tokens are silently ignored.
    Output dimensionality = embedding_dim (100).
    """
    vecs = [embeddings[t] for t in tokens if t in embeddings]
    if not vecs:
        return np.zeros(embedding_dim, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)


def load_review_dataset(path):

    print("[INFO] Loading review dataset ...")

    df = pd.read_csv(path)

    df["sentiment"] = (
        df["sentiment"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "positive": 1,
            "negative": 0,
            "1": 1,
            "0": 0
        })
    )

    df = df.dropna(subset=["sentiment"])
    df["sentiment"] = df["sentiment"].astype(int)

    reviews = df["review"].astype(str).tolist()
    y = df["sentiment"].values

    return reviews, y
# ─────────────────────────────────────────────────────────────
# SPEC A  ▸  ACTIVATION FUNCTIONS
# ─────────────────────────────────────────────────────────────

def sigmoid(x):
    """Sigmoid — constrains output to [0, 1] for binary probability."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def relu(x):
    """ReLU — non-linear activation for hidden layers."""
    return np.maximum(0.0, x)

def relu_grad(x):
    return (x > 0).astype(np.float32)


# ─────────────────────────────────────────────────────────────
# SPEC A  ▸  NEURAL NETWORK ARCHITECTURE
#
#   Input(100)
#     └─ Linear(100 → 128) → ReLU          ← hidden layer 1
#     └─ Linear(128 →  64) → ReLU          ← hidden layer 2
#     └─ Linear( 64 →   1) → Sigmoid       ← output layer → P ∈ [0,1]
#
# Loss      : Binary Cross-Entropy  (standard for binary classification)
# Optimiser : SGD + Momentum (0.9) + L2 weight-decay (1e-4)
# Init      : He initialisation  (recommended for ReLU networks)
# ─────────────────────────────────────────────────────────────

class FeedForwardNet:

    def __init__(self, input_dim=100, hidden1=128, hidden2=64,
                 lr=0.01, momentum=0.9, weight_decay=1e-4, seed=42):

        rng = np.random.default_rng(seed)

        def he(fan_in, fan_out):
            """He initialisation: std = sqrt(2 / fan_in)."""
            return (rng.standard_normal((fan_in, fan_out)).astype(np.float32)
                    * np.sqrt(2.0 / fan_in))

        # ── Learnable weights ──────────────────────────────────
        self.W1 = he(input_dim, hidden1);  self.b1 = np.zeros((1, hidden1), np.float32)
        self.W2 = he(hidden1,   hidden2);  self.b2 = np.zeros((1, hidden2), np.float32)
        self.W3 = he(hidden2,   1);        self.b3 = np.zeros((1, 1),       np.float32)

        # ── Optimiser state ────────────────────────────────────
        self.lr = lr
        self.wd = weight_decay
        self.m  = momentum

        self.vW1 = np.zeros_like(self.W1); self.vb1 = np.zeros_like(self.b1)
        self.vW2 = np.zeros_like(self.W2); self.vb2 = np.zeros_like(self.b2)
        self.vW3 = np.zeros_like(self.W3); self.vb3 = np.zeros_like(self.b3)

        self._cache = {}

    # ── Forward pass ──────────────────────────────────────────
    def forward(self, X):
        z1 = X  @ self.W1 + self.b1;  a1 = relu(z1)
        z2 = a1 @ self.W2 + self.b2;  a2 = relu(z2)
        z3 = a2 @ self.W3 + self.b3;  a3 = sigmoid(z3)
        self._cache = dict(X=X, z1=z1, a1=a1, z2=z2, a2=a2, z3=z3, a3=a3)
        return a3.squeeze(-1)

    # ── Binary Cross-Entropy loss ──────────────────────────────
    def bce_loss(self, y_pred, y_true):
        """BCE = -mean[ y·log(p) + (1-y)·log(1-p) ]"""
        eps = 1e-9
        return -np.mean(y_true * np.log(y_pred + eps) +
                        (1 - y_true) * np.log(1 - y_pred + eps))

    # ── Backward pass (Backpropagation) ───────────────────────
    def backward(self, y_true):
        c = self._cache
        n = len(y_true)

        # ── Output layer ──────────────────────────────────────
        dz3 = (c["a3"] - y_true.reshape(-1, 1)) / n   # BCE + sigmoid combined
        dW3 = c["a2"].T @ dz3 + self.wd * self.W3
        db3 = dz3.sum(axis=0, keepdims=True)           # FIX: bias gradient

        # ── Hidden layer 2 ────────────────────────────────────
        da2 = dz3 @ self.W3.T
        dz2 = da2 * relu_grad(c["z2"])
        dW2 = c["a1"].T @ dz2 + self.wd * self.W2
        db2 = dz2.sum(axis=0, keepdims=True)           

        # ── Hidden layer 1 ────────────────────────────────────
        da1 = dz2 @ self.W2.T
        dz1 = da1 * relu_grad(c["z1"])
        dW1 = c["X"].T @ dz1 + self.wd * self.W1
        db1 = dz1.sum(axis=0, keepdims=True)           

        # ── SGD + Momentum update (ALL weights + biases) ──────
        for W, b, dW, db, vW, vb in [
                (self.W1, self.b1, dW1, db1, self.vW1, self.vb1),
                (self.W2, self.b2, dW2, db2, self.vW2, self.vb2),
                (self.W3, self.b3, dW3, db3, self.vW3, self.vb3)]:
            vW[:] = self.m * vW - self.lr * dW
            vb[:] = self.m * vb - self.lr * db   # FIX: biases now update
            W += vW
            b += vb

    # ── Training loop ─────────────────────────────────────────
    def fit(self, X_train, y_train, X_val, y_val,
            epochs=30, batch_size=64, verbose=True):
        n       = len(y_train)
        history = {"train_loss": [], "val_loss": [], "val_acc": []}

        for epoch in range(1, epochs + 1):
            # shuffle each epoch
            idx  = np.random.permutation(n)
            X_s, y_s = X_train[idx], y_train[idx]

            losses = []
            for start in range(0, n, batch_size):
                Xb = X_s[start:start + batch_size]
                yb = y_s[start:start + batch_size]
                y_hat = self.forward(Xb)
                losses.append(self.bce_loss(y_hat, yb))
                self.backward(yb)

            train_loss = float(np.mean(losses))

            val_prob = self.forward(X_val)
            val_loss = float(self.bce_loss(val_prob, y_val))
            val_pred = (val_prob >= 0.5).astype(int)
            val_acc  = accuracy_score(y_val.astype(int), val_pred)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            if verbose:
                print(f"Epoch {epoch:02d}/{epochs}  |  "
                      f"Train Loss: {train_loss:.4f}  |  "
                      f"Val Loss: {val_loss:.4f}  |  "
                      f"Val Acc: {val_acc:.4f}")

        return history

    def predict_proba(self, X):
        return self.forward(X)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


# ─────────────────────────────────────────────────────────────
# MODEL SAVE / LOAD
# The Prof will test the model live — train once, save, reload
# ─────────────────────────────────────────────────────────────

def save_model(model, path=MODEL_SAVE):
    """Save all model weights + optimiser state to disk."""
    state = {
        "W1": model.W1, "b1": model.b1,
        "W2": model.W2, "b2": model.b2,
        "W3": model.W3, "b3": model.b3,
        "vW1": model.vW1, "vb1": model.vb1,
        "vW2": model.vW2, "vb2": model.vb2,
        "vW3": model.vW3, "vb3": model.vb3,
        "lr": model.lr, "wd": model.wd, "m": model.m
    }
    with open(path, "wb") as f:
        pickle.dump(state, f)
    print(f"[SAVE] Model saved → {path}")


def load_model(path=MODEL_SAVE, input_dim=100, hidden1=128, hidden2=64):
    """Load model weights from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved model found at '{path}'. Run --mode train first.")
    with open(path, "rb") as f:
        state = pickle.load(f)
    model = FeedForwardNet(input_dim=input_dim, hidden1=hidden1, hidden2=hidden2)
    model.W1[:] = state["W1"]; model.b1[:] = state["b1"]
    model.W2[:] = state["W2"]; model.b2[:] = state["b2"]
    model.W3[:] = state["W3"]; model.b3[:] = state["b3"]
    model.vW1[:] = state["vW1"]; model.vb1[:] = state["vb1"]
    model.vW2[:] = state["vW2"]; model.vb2[:] = state["vb2"]
    model.vW3[:] = state["vW3"]; model.vb3[:] = state["vb3"]
    model.lr = state["lr"]; model.wd = state["wd"]; model.m = state["m"]
    print(f"[LOAD] Model loaded ← {path}")
    return model


def save_embeddings(embeddings, path=EMBED_SAVE):
    with open(path, "wb") as f:
        pickle.dump(embeddings, f)
    print(f"[SAVE] Embeddings saved → {path}")


def load_embeddings(path=EMBED_SAVE):
    if not os.path.exists(path):
        raise FileNotFoundError(f"No embeddings found at '{path}'. Run --mode train first.")
    with open(path, "rb") as f:
        embeddings = pickle.load(f)
    print(f"[LOAD] Embeddings loaded ← {path}")
    return embeddings


# ─────────────────────────────────────────────────────────────
# INFERENCE  — used by the doctor during discussion
# ─────────────────────────────────────────────────────────────

def predict_sentiment(text, model, embeddings, embedding_dim=100):
    """
    Full pipeline on a raw text string:
      raw text → preprocess → GloVe vector → model → probability + label
    """
    tokens = preprocess_text(text)
    vec    = text_to_vector(tokens, embeddings, embedding_dim).reshape(1, -1)
    prob   = float(model.predict_proba(vec)[0])
    label  = "Positive " if prob >= 0.5 else "Negative "
    return {
        "text":        text,
        "tokens":      tokens,
        "probability": round(prob, 4),
        "sentiment":   label
    }


# ─────────────────────────────────────────────────────────────
# SYNTHETIC DATA  (fallback when no CSV/GloVe present)
# ─────────────────────────────────────────────────────────────

def generate_synthetic_data(n=4000, embedding_dim=100, seed=42):
    rng = np.random.default_rng(seed)
    pos = (rng.standard_normal((n // 2, embedding_dim)) + 0.4).astype(np.float32)
    neg = (rng.standard_normal((n // 2, embedding_dim)) - 0.4).astype(np.float32)
    X   = np.vstack([pos, neg])
    y   = np.array([1] * (n // 2) + [0] * (n // 2), dtype=np.float32)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


# ─────────────────────────────────────────────────────────────
# TRAIN MODE
# ─────────────────────────────────────────────────────────────

def run_train():
    np.random.seed(SEED)

    print("=" * 62)
    print("  NEURAL SENTIMENT CLASSIFIER  |  NLP Course Project")
    print("=" * 62)
    print(f"\n  Embedding Dim  : {EMBEDDING_DIM}  (GloVe 6B.100d — mean pooling)")
    print(f"  Architecture   : Input(100) → ReLU(128) → ReLU(64) → Sigmoid(1)")
    print(f"  Loss           : Binary Cross-Entropy")
    print(f"  Optimiser      : SGD + Momentum (0.9) + L2 weight-decay (1e-4)")
    print(f"  Init           : He initialisation")
    print()

    # ── Load data ───────────────────────────────────────────────
    use_real = os.path.exists(DATASET_PATH) and os.path.exists(GLOVE_PATH)

    if use_real:
        print("[INFO] Loading review dataset ...")
        reviews, y = load_review_dataset(DATASET_PATH)

        print("[INFO] Loading GloVe embeddings ...")
        embeddings = load_glove_embeddings(GLOVE_PATH, EMBEDDING_DIM)
        save_embeddings(embeddings)   # save for fast test-mode reload

        print("[INFO] Vectorising reviews ...")
        X = np.array([
            text_to_vector(preprocess_text(r), embeddings, EMBEDDING_DIM)
            for r in reviews
        ], dtype=np.float32)
    else:
        raise FileNotFoundError("reviews.csv and glove.6B.100d.txt must be in the project folder")
    
    # ── Split: 70% train / 15% val / 15% test ───────────────────
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=SEED, stratify=y_tmp)

    print(f"[INFO] Train: {len(y_tr)} | Val: {len(y_val)} | Test: {len(y_te)}\n")

    # ── Build & train ────────────────────────────────────────────
    total_params = EMBEDDING_DIM*128+128 + 128*64+64 + 64*1+1
    print(f"[INFO] Trainable Parameters: {total_params:,}\n")

    model = FeedForwardNet(
        input_dim=EMBEDDING_DIM, hidden1=128, hidden2=64,
        lr=0.01, momentum=0.9, weight_decay=1e-4, seed=SEED)

    model.fit(X_tr, y_tr, X_val, y_val, epochs=EPOCHS, batch_size=BATCH_SIZE)

    # ── Save model ───────────────────────────────────────────────
    save_model(model)

    # ── Evaluate on held-out test set (Spec A requirement) ───────
    test_preds = model.predict(X_te)
    test_acc   = accuracy_score(y_te.astype(int), test_preds)

    print("\n" + "=" * 62)
    print("  HELD-OUT TEST SET RESULTS  (Spec A — Quantitative Validation)")
    print("=" * 62)
    print(f"\n  Final Test Accuracy : {test_acc * 100:.2f}%\n")
    print(classification_report(
        y_te.astype(int), test_preds,
        target_names=["Negative (0)", "Positive (1)"]))

    # ── Sample predictions ───────────────────────────────────────
    if embeddings:
        examples = [
            "This movie was amazing and I really loved it",
            "The product was terrible and I hated it",
            "An average film, nothing special but not awful either",
            "One of the best performances I have ever seen"
        ]
        print("=" * 62)
        print("  SAMPLE PREDICTIONS")
        print("=" * 62)
        for text in examples:
            r = predict_sentiment(text, model, embeddings, EMBEDDING_DIM)
            print(f"  {r['sentiment']}  (p={r['probability']:.4f})  \"{text}\"")

    print("\n[DONE] Training complete. Model saved.")
    return model, embeddings


# ─────────────────────────────────────────────────────────────
# TEST MODE  — what the Prof runs during discussion
# ─────────────────────────────────────────────────────────────

def run_test(text):
    """
    Load the saved model and classify one sentence.
    This is what runs during the doctor's live demo.
    """
    print("=" * 62)
    print("  SENTIMENT TEST  |  Loaded from saved model")
    print("=" * 62)

    model      = load_model(MODEL_SAVE, EMBEDDING_DIM, 128, 64)
    embeddings = load_embeddings(EMBED_SAVE)

    result = predict_sentiment(text, model, embeddings, EMBEDDING_DIM)

    print(f"\n  Input     : \"{result['text']}\"")
    print(f"  Tokens    : {result['tokens']}")
    print(f"  P(pos)    : {result['probability']}")
    print(f"  Sentiment : {result['sentiment']}")
    print()
    return result


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Neural Sentiment Classifier — NLP Course Project")
    parser.add_argument("--mode", choices=["train", "test", "both"],
                        default="both",
                        help="train: train & save | test: load & predict | both: train then test")
    parser.add_argument("--text", type=str,
                        default="This movie was absolutely fantastic",
                        help="Sentence to classify in test mode")
    args = parser.parse_args()

    if args.mode == "train":
        run_train()

    elif args.mode == "test":
        run_test(args.text)

    elif args.mode == "both":
        model, embeddings = run_train()
        print("\n" + "─" * 62)
        print("  LIVE TEST (doctor demo mode)")
        print("─" * 62)
        examples = [
            "This movie was absolutely fantastic",
            "Terrible waste of time I hated every minute"
        ]
        for text in examples:
            r = predict_sentiment(text, model, embeddings, EMBEDDING_DIM)
            print(f"\n  Input  : \"{r['text']}\"")
            print(f"  Result : {r['sentiment']}  (p={r['probability']:.4f})")


if __name__ == "__main__":
    main()
