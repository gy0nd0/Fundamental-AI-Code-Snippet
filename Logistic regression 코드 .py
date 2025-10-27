"""Logistic regression 코드 모음"""

# # quiz3_python.py
# # Logistic Regression: linear vs polynomial-2 on a ring dataset
# # Plots: training loss vs iteration (linear and non-linear)

import numpy as np
import matplotlib.pyplot as plt

# ------------------------- Settings
tau   =   0.7
eta   =   0.01
iters =   900

# ------------------------- Data
# Columns: x1, x2, y
Train = np.array([[ 0.4683,  0.0000, 0],
 [ 0.3136,  0.2278, 0],
 [ 0.1530,  0.4708, 0],
 [-0.1565,  0.4816, 0],
 [-0.2694,  0.1957, 0],
 [-0.3719,  0.0000, 0],
 [-0.3703, -0.2690, 0],
 [-0.1332, -0.4099, 0],
 [ 0.1387, -0.4270, 0],
 [ 0.3227, -0.2344, 0],
 [ 1.2390,  0.4026, 1],
 [ 0.7622,  1.0490, 1],
 [ 0.0000,  1.2540, 1],
 [-0.7745,  1.0660, 1],
 [-1.2155,  0.3949, 1],
 [-1.1398, -0.3703, 1],
 [-0.7477, -1.0292, 1],
 [-0.0000, -1.1925, 1],
 [ 0.7657, -1.0539, 1],
 [ 1.1860, -0.3853, 1]], dtype=float)

Test = np.array([[ 0.4389,  0.0000, 0],
 [ 0.3310,  0.2405, 0],
 [ 0.1617,  0.4977, 0],
 [-0.1362,  0.4192, 0],
 [-0.3433,  0.2494, 0],
 [-0.4289,  0.0000, 0],
 [-0.3899, -0.2833, 0],
 [-0.1458, -0.4488, 0],
 [ 0.1467, -0.4515, 0],
 [ 0.3850, -0.2797, 0],
 [ 1.3110,  0.4260, 1],
 [ 0.7204,  0.9915, 1],
 [ 0.0000,  1.2193, 1],
 [-0.7060,  0.9718, 1],
 [-1.2240,  0.3977, 1],
 [-1.2532, -0.4072, 1],
 [-0.7307, -1.0057, 1],
 [-0.0000, -1.1996, 1],
 [ 0.7057, -0.9713, 1],
 [ 1.2259, -0.3983, 1]], dtype=float)

Xtr = Train[:, :2]

ytr = Train[:, 2].astype(int)
Xte = Test[:, :2]


yte = Test[:, 2].astype(int)

# ------------------------- Helpers
def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))

def phi_lin(X: np.ndarray) -> np.ndarray:
    # [1, x1, x2]
    return np.column_stack([np.ones((X.shape[0], 1)), X[:, 0], X[:, 1]])

def phi_poly(X: np.ndarray) -> np.ndarray:
    # [1, x1, x2, x1^2, x2^2, x1*x2]
    x1, x2 = X[:, 0], X[:, 1]
    return np.column_stack([np.ones((X.shape[0], 1)), x1, x2, x1**2, x2**2, x1*x2])

def nll_and_grad(Phi: np.ndarray, y: np.ndarray, w: np.ndarray):
    """
    Average negative log-likelihood and its gradient for logistic regression.
    Phi: (N, d), y: (N,), w: (d,)
    """
    z = Phi @ w
    p = sigmoid(z)
    eps = 1e-12
    loss =  -np.sum((y*np.log(p+eps)+(1-y)*np.log(1-p+eps)))/Phi.shape[0]
    grad = (Phi.T @ (p - y)) / Phi.shape[0]
    return loss, grad

"""규제 있는 버전"""
# def nll_and_grad(Phi, y, w, lam=0.0):
#     """
#     Average negative log-likelihood with L2 regularization.
#     Phi: (N, d), y: (N,), w: (d,)
#     lam: regularization strength (lambda)
#     """
#     z = Phi @ w
#     p = sigmoid(z)
#     eps = 1e-12

#     # Average BCE loss (log base e)
#     loss = -np.mean(y*np.log(p + eps) + (1 - y)*np.log(1 - p + eps))

#     # L2 regularization term (excluding bias w[0])
#     loss += (lam / (2 * Phi.shape[0])) * np.sum(w[1:] ** 2)

#     # Gradient of loss
#     grad = (Phi.T @ (p - y)) / Phi.shape[0]
#     grad[1:] += (lam / Phi.shape[0]) * w[1:]  # exclude bias

#     return loss, grad

#L1 regularization
# loss += (lam / Phi.shape[0]) * np.sum(np.abs(w[1:]))
# grad[1:] += (lam / Phi.shape[0]) * np.sign(w[1:])

def train_logreg(Phi: np.ndarray, y: np.ndarray, w0: np.ndarray, eta: float, iters: int):
    w = w0.copy()
    loss_hist = np.zeros(iters, dtype=float)
    for t in range(iters):
        _, g = nll_and_grad(Phi, y, w)
        w -= eta * g
        ell, _ = nll_and_grad(Phi, y, w)  # record after update
        loss_hist[t] = ell
    return w, loss_hist

# tau is set to 0.7 for the questions
def predict_lr(Phi: np.ndarray, w: np.ndarray, tau: float = 0.5):
    p = sigmoid(Phi @ w)
    yhat = (p >= tau).astype(int)
    return yhat, p

def confusion_acc(y_true: np.ndarray, y_pred: np.ndarray):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = float(np.mean(y_true == y_pred))
    return tp, tn, fp, fn, acc

# ------------------------- Q1: One GD step (linear)
w0 = np.array([0.1,0.1,0.1]).T



# ------------------------- Q2: Train/Eval Linear LR
# For each function, understand its behavior and supply appropriate inputs.
Phi_tr_lin = phi_lin(Xtr)

w_lin, loss_lin = train_logreg(Phi_tr_lin,ytr,w0,eta,iters)

yhat_tr_lin, _ = predict_lr(Phi_tr_lin,w_lin,tau)
#tp, tn, fp, fn, acc_tr_lin = confusion_acc(ytr,yhat_tr_lin)

Phi_te_lin = phi_lin(Xte)
yhat_te_lin, _ = predict_lr(Phi_te_lin,w_lin,tau)
#tp2, tn2, fp2, fn2, acc_te_lin = confusion_acc(ytr,yhat_te_lin)

# print(f"Q2) Linear: Train TP={tp} TN={tn} FP={fp} FN={fn} Acc={acc_tr_lin:.2f}")
# print(f"             Test  TP={tp2} TN={tn2} FP={fp2} FN={fn2} Acc={acc_te_lin:.2f}")

# # ------------------------- Q3: Train/Eval Poly-2 LR

Phi_tr_poly = phi_poly(Xtr)
Phi_te_poly = phi_poly(Xte)
w0_poly = np.array([0.1, 0.1, 0.1, 0.0, 0.0, 0.0], dtype=float)
w_poly, loss_poly = train_logreg(Phi_tr_poly,ytr,w0_poly,eta,iters)
yhat_tr_poly, _ = predict_lr(Phi_tr_poly,w_poly,tau)
yhat_te_poly, _ = predict_lr(Phi_te_poly,w_poly,tau)

tp, tn, fp, fn, acc_tr_poly = confusion_acc(ytr,yhat_tr_poly)
tp2, tn2, fp2, fn2, acc_te_poly = confusion_acc(yte,yhat_te_poly)
print(f"Q3) Poly-2: Train TP={tp} TN={tn} FP={fp} FN={fn} Acc={acc_tr_poly:.2f}")
print(f"             Test  TP={tp2} TN={tn2} FP={fp2} FN={fn2} Acc={acc_te_poly:.2f}")

# ------------------------- Loss vs Iteration (two separate figures, like MATLAB)
plt.figure()
plt.plot(np.arange(1, iters + 1), loss_lin, linewidth=1.5)
plt.grid(True)
plt.xlabel('Iteration')
plt.ylabel('Average BCE (train)')
plt.title('Linear LR: Training Loss vs Iteration')

plt.figure()
plt.plot(np.arange(1, iters + 1), loss_poly, linewidth=1.5)
plt.grid(True)
plt.xlabel('Iteration')
plt.ylabel('Average BCE (train)')
plt.title('Non-linear LR: Training Loss vs Iteration')

plt.show()