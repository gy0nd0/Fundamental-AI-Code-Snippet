"""kmeans 관련 코드1"""
# Robust K-means for the 8 points, K=3, init = A1,A4,A7
# Prints clusters/centroids each epoch, plus ONE extra epoch after convergence

import numpy as np

# ----------------------------- Data & params -----------------------------
A = np.array([
    [2.,10.], [2.,5.], [8.,4.], [5.,8.],
    [7.,5.],  [6.,4.], [1.,2.], [4.,9.]
], dtype=float)

LBL = ['A1','A2','A3','A4','A5','A6','A7','A8']  # labels for points
K = 3
initIdx = np.array([0, 3, 6])  # 0-based: A1, A4, A7
C = A[initIdx, :].copy()       # initial centroids

maxIters = 100
tol = 1e-9
prevIdx = None

# ----------------------------- Utilities -----------------------------
def cosine_cdist(X, Y):
    """Pairwise cosine distance between rows of X (Nxd) and Y (Kxd)."""
    # Normalize rows
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    Yn = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    # Cosine similarity
    S = Xn @ Yn.T #샘플끼리 곱해야 하니까 이런식으로 전치했다고 보면 됨
    # Distance = 1 - cosine similarity
    return 1.0 - S


def euclidean_cdist(X, Y):
    """
    Pairwise Euclidean distance between rows of X (Nxd) and Y (Kxd).
    Returns an (N x K) matrix D where D[i, j] = ||X[i] - Y[j]||_2.
    """
    # (N x 1) each row's squared norm
    X2 = np.sum(X**2, axis=1, keepdims=True)

    # (1 x K) each row's squared norm of Y, but broadcast-friendly
    # 힌트: keepdims=True를 쓰고 .T로 모양을 맞추자.
    Y2 = np.sum(Y**2,axis=1,keepdims=True).T  # TODO (1): np.sum(Y**2, axis=1, keepdims=True).T

    # (N x K) Gram matrix X @ Y^T
    G = X @ Y.T   # TODO (2): X @ Y.T

    # (N x K) squared distances using ||x-y||^2 = ||x||^2 + ||y||^2 - 2 x·y
    D2 = X2 + Y2 - 2.0 * G # TODO (3): X2 + Y2 - 2.0 * G

    # 수치 오차로 인한 미세한 음수를 0으로 클리핑
    D2 = np.maximum(D2, 0.0)

    # 최종 유클리디안 거리
    return np.sqrt(D2)

def names_from_idx(idx, k, labels):
    """Return list of names (labels) for members assigned to cluster k (1..K)."""
    return [labels[i] for i in range(len(idx)) if idx[i] == (k-1)]

def strjoin_or_empty(names):
    return '(empty)' if len(names) == 0 else ', '.join(names)

def recompute_centroids(A, idx, Cprev):
    """Mean of members per cluster; keep previous centroid if cluster empty."""
    K = Cprev.shape[0]
    Cnew = Cprev.copy()
    for k in range(K):
        members = (idx == k)
        if np.any(members):
            Cnew[k, :] = A[members, :].mean(axis=0)
        else:
            Cnew[k, :] = Cprev[k, :]  # keep previous if empty
    return Cnew

def print_epoch(ep, idx, oldC, newC, is_post, reason):
    tag = f" (post-convergence: {reason})" if is_post else ""
    print(f"\n===== Epoch {ep}{tag} =====")
    K = newC.shape[0]
    for k in range(1, K+1):
        names = names_from_idx(idx, k, LBL)
        print(f"C{k} members: {strjoin_or_empty(names)}")
    # Uncomment to show old centroids:
    # for k in range(K):
    #     print(f"C{k+1} old centroid: [{oldC[k,0]:.4f} {oldC[k,1]:.4f}]")
    for k in range(K):
        print(f"C{k+1} new centroid: [{newC[k,0]:.4f} {newC[k,1]:.4f}]")

# ----------------------------- Epoch 0 (initial seeds) -----------------------------
D0 = euclidean_cdist(A, C)
idx0 = np.argmin(D0, axis=1)
print("===== Epoch 0 (initial seeds) =====")
for k in range(1, K+1):
    names = [LBL[i] for i in range(len(LBL)) if idx0[i] == (k-1)]
    print(f"C{k} members: {strjoin_or_empty(names)}")
for k in range(K):
    print(f"C{k+1} centroid: [{C[k,0]:.4f} {C[k,1]:.4f}]")

stopEpoch = None
convReason = ""

# ----------------------------- Main loop -----------------------------
for epoch in range(1, maxIters+1):
    # Assignment
    D = euclidean_cdist(A, C)
    idx = np.argmin(D, axis=1)  # 0..K-1

    # Convergence by stable assignments (need prevIdx to compare)
    if prevIdx is not None and np.array_equal(idx, prevIdx):
        stopEpoch = epoch - 1
        convReason = "assign"
        oldC = C.copy()
        C = recompute_centroids(A, idx, C)  # will be identical
        print_epoch(stopEpoch + 1, idx, oldC, C, is_post=True, reason=convReason)
        print(f"Converged by stable assignments at epoch {stopEpoch}.")
        break

    prevIdx = idx.copy()

    # Recompute centroids (keep old if cluster empty)
    oldC = C.copy()
    C = recompute_centroids(A, idx, oldC)

    # Per-epoch report
    print_epoch(epoch, idx, oldC, C, is_post=False, reason="")

    # Secondary convergence by small centroid movement
    dC = np.linalg.norm(C - oldC, ord='fro')
    if dC < tol:
        stopEpoch = epoch
        convReason = "shift"
        # One extra post-convergence epoch (identical)
        Dpost = euclidean_cdist(A, C)
        idx_post = np.argmin(Dpost, axis=1)
        oldCpost = C.copy()
        Cpost = recompute_centroids(A, idx_post, oldCpost)
        print_epoch(stopEpoch + 1, idx_post, oldCpost, Cpost, is_post=True, reason=convReason)
        print(f"Converged by small centroid shift at epoch {stopEpoch} (||ΔC||_F = {dC:.3e}).")
        C = Cpost.copy()
        break

# If not converged within maxIters
if stopEpoch is None and epoch == maxIters:
    print(f"WARNING: Reached maxIters={maxIters} without assignment convergence.")
    stopEpoch = epoch

# ----------------------------- Final report -----------------------------
print("\n===== Final (at stop) =====")
Dfinal = euclidean_cdist(A, C)
idx_final = np.argmin(Dfinal, axis=1)
for k in range(1, K+1):
    names = names_from_idx(idx_final, k, LBL)
    print(f"C{k} members: {strjoin_or_empty(names)}")
for k in range(K):
    print(f"C{k+1} centroid: [{C[k,0]:.4f} {C[k,1]:.4f}]")