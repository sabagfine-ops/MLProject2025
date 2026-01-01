# single_layer_nn_gd.py
# Question 1 - Single Layer Neural Network (Logistic Regression) from scratch
# Uses sklearn ONLY for dataset loading / train-test split / standardization.

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# -----------------------------
# 1) Core math utilities
# -----------------------------
def sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Sigmoid activation: R -> (0,1)
    We clip z for numerical stability to avoid overflow in exp.
    """
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def bce_loss(y: np.ndarray, y_hat: np.ndarray, eps: float = 1e-12) -> float:
    """
    Binary cross-entropy (negative log-likelihood of Bernoulli).
    Clip y_hat to avoid log(0).
    """
    y_hat = np.clip(y_hat, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(y_hat) + (1.0 - y) * np.log(1.0 - y_hat)))


def predict_proba(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """
    Forward pass:
      z = Xw + b
      y_hat = sigmoid(z)
    """
    z = X @ w + b
    return sigmoid(z)


def predict_label(X: np.ndarray, w: np.ndarray, b: float, threshold: float = 0.5) -> np.ndarray:
    """
    Convert probabilities to binary labels (0/1) using a threshold.
    """
    proba = predict_proba(X, w, b)
    return (proba >= threshold).astype(int)


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Classification accuracy.
    """
    return float(np.mean(y_true == y_pred))


def gradients(X: np.ndarray, y: np.ndarray, y_hat: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Gradients for BCE + sigmoid logistic regression:
      dw = (1/n) X^T (y_hat - y)
      db = (1/n) sum(y_hat - y)
    """
    n = X.shape[0]
    diff = (y_hat - y)              # shape (n,)
    dw = (X.T @ diff) / n           # shape (d,)
    db = float(np.sum(diff) / n)    # scalar
    return dw, db


# -----------------------------
# 2) Initialization helpers
# -----------------------------
def init_weights(d: int, mode: str, scale: float, rng: np.random.Generator) -> np.ndarray:
    """
    Initialize weights.
    - 'normal': N(0, scale^2)
    - 'uniform': U(-scale, scale)
    """
    if mode == "normal":
        return rng.normal(loc=0.0, scale=scale, size=d)
    elif mode == "uniform":
        return rng.uniform(low=-scale, high=scale, size=d)
    else:
        raise ValueError(f"Unknown init mode: {mode}")


# -----------------------------
# 3) Training loop (Gradient Descent)
# -----------------------------
def train_gd(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    lr: float,
    init_mode: str,
    init_scale: float = 0.01,
    max_epochs: int = 2000,
    tol: float = 1e-7,
    patience: int = 20,
    seed: int = 0
) -> dict:
    """
    Train a single-layer NN (logistic regression) using full-batch gradient descent.

    Early stopping:
    - we track improvement in TRAIN loss
    - if loss improvement < tol for 'patience' consecutive epochs, we stop
    """
    rng = np.random.default_rng(seed)
    n, d = X_train.shape

    w = init_weights(d, init_mode, init_scale, rng)
    b = 0.0

    train_losses = []
    test_losses = []

    no_improve_count = 0
    best_train_loss = np.inf

    for epoch in range(1, max_epochs + 1):
        # Forward on train
        y_hat_train = predict_proba(X_train, w, b)
        loss_train = bce_loss(y_train, y_hat_train)

        # Forward on test (for monitoring only)
        y_hat_test = predict_proba(X_test, w, b)
        loss_test = bce_loss(y_test, y_hat_test)

        train_losses.append(loss_train)
        test_losses.append(loss_test)

        # Early stopping logic (based on train loss)
        if best_train_loss - loss_train > tol:
            best_train_loss = loss_train
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                break

        # Backward (gradients)
        dw, db = gradients(X_train, y_train, y_hat_train)

        # Update
        w = w - lr * dw
        b = b - lr * db

    # Final metrics
    y_pred_train = predict_label(X_train, w, b)
    y_pred_test = predict_label(X_test, w, b)

    return {
        "lr": lr,
        "init_mode": init_mode,
        "init_scale": init_scale,
        "epochs": len(train_losses),
        "w": w,
        "b": b,
        "train_loss_curve": np.array(train_losses),
        "test_loss_curve": np.array(test_losses),
        "train_acc": accuracy(y_train, y_pred_train),
        "test_acc": accuracy(y_test, y_pred_test),
        "final_train_loss": float(train_losses[-1]),
        "final_test_loss": float(test_losses[-1]),
    }


# -----------------------------
# 4) Experiment runner (grid search)
# -----------------------------
def run_experiments():
    # Load dataset
    data = load_breast_cancer()
    X = data.data
    y = data.target  # already 0/1

    # Train-test split (80/20), stratified to keep class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Standardize features (fit on train only!)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Hyperparameters to try
    learning_rates = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    init_modes = ["normal", "uniform"]

    results = []
    exp_id = 0

    for lr in learning_rates:
        for init_mode in init_modes:
            exp_id += 1
            res = train_gd(
                X_train, y_train, X_test, y_test,
                lr=lr,
                init_mode=init_mode,
                init_scale=0.01,
                max_epochs=4000,
                tol=1e-8,
                patience=50,
                seed=exp_id  # change seed per experiment
            )
            results.append(res)
            print(
                f"[{exp_id:02d}] lr={lr:g}, init={init_mode:7s} | "
                f"epochs={res['epochs']:4d} | "
                f"train_loss={res['final_train_loss']:.4f}, test_loss={res['final_test_loss']:.4f} | "
                f"train_acc={res['train_acc']:.4f}, test_acc={res['test_acc']:.4f}"
            )

    # Choose "best" by lowest final test loss (you can also choose by test_acc)
    best = min(results, key=lambda r: r["final_test_loss"])

    print("\n=== BEST CONFIG (by lowest final test loss) ===")
    print(f"lr = {best['lr']}")
    print(f"init_mode = {best['init_mode']}")
    print(f"epochs = {best['epochs']}")
    print(f"final_train_loss = {best['final_train_loss']:.6f}")
    print(f"final_test_loss  = {best['final_test_loss']:.6f}")
    print(f"train_acc = {best['train_acc']:.6f}")
    print(f"test_acc  = {best['test_acc']:.6f}")
    print(f"b = {best['b']:.6f}")
    print(f"w (first 10) = {best['w'][:10]}")

    # Plot loss curves for best run
    plt.figure()
    plt.plot(best["train_loss_curve"], label="Train loss")
    plt.plot(best["test_loss_curve"], label="Test loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.title(f"Best run: lr={best['lr']}, init={best['init_mode']}")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_experiments()
