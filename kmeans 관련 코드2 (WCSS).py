"""kmeans 관련 코드2 (WCSS)"""
import numpy as np
import matplotlib.pyplot as plt


def assign_with_ties(X: np.ndarray, C: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Deterministic nearest-centroid assignment with smallest-index tie-break.
    X: (n, d) data, C: (K, d) centroids
    Returns labels in {0..K-1}
    """
    # Squared distances for each point to each centroid: (n, K)
    # Using broadcasting for efficiency
    d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)  # (n, K)
    min_per_row = d2.min(axis=1, keepdims=True)              # (n, 1)
    # Candidates within eps of the minimum per row
    is_min = d2 - min_per_row <= eps                         # (n, K), booleans
    # Choose smallest-index centroid among ties
    labels = is_min.argmax(axis=1)                           # (n,)
    return labels


def objective_J(X: np.ndarray, C: np.ndarray, labels: np.ndarray) -> float:
    """
    Sum of squared distances to assigned centroids (WCSS).
    """
    # Gather assigned centroids per point
    Ci = C[labels]                               # (n, d)
    diffs = X - Ci                                # (n, d)
    return float((diffs * diffs).sum()/2)           # scalar


def kmeans(X: np.ndarray, C0: np.ndarray, maxit: int = 100):
    """
    Full K-means with deterministic tie-break and fixed seeds C0.
    Returns (C, labels, Jhist)
    - C: final centroids (K, d)
    - labels: (n,) in {0..K-1}
    - Jhist: list of WCSS values per iteration (including t=0)
    """
    C = C0.copy()
    labels = assign_with_ties(X, C)
    Jhist = [objective_J(X, C, labels)]

    for _ in range(maxit):
        K = C.shape[0]
        Cnew = np.zeros_like(C)
        # Update each centroid (keep old position if empty)
        for k in range(K):
            idx = (labels == k)
            if np.any(idx):
                Cnew[k] = X[idx].mean(axis=0)
            else:
                Cnew[k] = C[k]

        labels_new = assign_with_ties(X, Cnew)
        Jhist.append(objective_J(X, Cnew, labels_new))

        if np.array_equal(labels_new, labels):
            return Cnew, labels_new, np.array(Jhist, dtype=float)

        C, labels = Cnew, labels_new

    return C, labels, np.array(Jhist, dtype=float)


def main():
    # --------- Data: 30 points ----------
    X = np.array([
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1],
        [2, 0],
        [0, 2],
        [2, 1],
        [1, 2],
        [2, 2],
        [3, 1],
        [6, 0],
        [7, 0],
        [8, 0],
        [9, 0],
        [10, 0],
        [7, 1],
        [8, 1],
        [9, 1],
        [8, 2],
        [9, 2],
        [3, 6],
        [4, 6],
        [5, 6],
        [3, 7],
        [4, 7],
        [5, 7],
        [3, 8],
        [4, 8],
        [5, 8],
        [6, 7],
    ], dtype=float)

    # --------- Fixed deterministic initial centroids ----------
    C0_k1 = X.mean(axis=0, keepdims=True)
    C0_k2 = np.array([[1, 1], [8, 1]], dtype=float)
    C0_k3 = np.array([[0, 0], [8, 0], [4, 7]], dtype=float)
    C0_k4 = np.array([[0, 0], [8, 0], [4, 7], [2, 2]], dtype=float)
    C0_k5 = np.array([[0, 0], [8, 0], [4, 7], [2, 2], [9, 1]], dtype=float)

    C0_list = [C0_k1, C0_k2, C0_k3, C0_k4, C0_k5]

    a = kmeans(X,C0_k4)
    print(a)

    # ===================== WCSS & elbow: k in {1..5} ======================
    Kvals = np.arange(1, 6)
    J = np.zeros_like(Kvals, dtype=float)
    C_fin = []
    L_fin = []
    J_hist = []

    for idx, k in enumerate(Kvals):
        Ck, Lk, Jk = kmeans(X, C0_list[idx], maxit=100)
        C_fin.append(Ck)
        L_fin.append(Lk)
        J_hist.append(Jk)
        J[idx] = Jk[-1]

    # Print final WCSS and deltas
    print("(C) Final WCSS (J_k):")
    for i, k in enumerate(Kvals):
        if i == 0:
            print(f"  k={k}: J = {J[i]:.4f}")
        else:
            dJ = J[i - 1] - J[i]
            print(f"  k={k}: J = {J[i]:.4f}  (Δ{k-1}->{k} = {dJ:.4f})")

    # Elbow plot
    plt.figure(figsize=(5, 4), facecolor="white")
    plt.plot(Kvals, J, "-o", linewidth=1.5, markersize=6)
    plt.xlabel("k")
    plt.ylabel("WCSS (J_k)")
    plt.title("Elbow Method (k vs WCSS)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()