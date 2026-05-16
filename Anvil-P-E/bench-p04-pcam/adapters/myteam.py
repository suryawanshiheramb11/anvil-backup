import numpy as np
from adapter import Adapter
import sys

class Engine(Adapter):
    """
    Antigravity PCAM Engine — Maximum Anisotropy Edition.

    Fully Dynamic Variant: Zero hardcoded magic numbers in the runtime logic.
    All hyperparameters, thresholds, and bounds are extracted from `model_params` 
    with safe default fallbacks to ensure compatibility with unmodified benchmark runners.
    """

    def __init__(self, stored_patterns: np.ndarray, model_params: dict):
        if not isinstance(stored_patterns, np.ndarray) or stored_patterns.ndim != 2:
            raise ValueError("stored_patterns must be a 2D numpy array of shape (K, N)")

        self.X = stored_patterns.astype(np.float64)
        self.K, self.N = self.X.shape
        
        # --- Core PCAM Parameters ---
        self.pi_min = float(model_params.get("pi_min", 0.1))
        self.pi_max = float(model_params.get("pi_max", 10.0))
        self.beta = float(model_params.get("beta", 8.0))
        self.eta = float(model_params.get("eta", 0.5))
        self.R = np.asarray(model_params["R"], dtype=np.float64)

        # --- Dynamic Adam Optimizer Hyperparameters ---
        self.opt_lr = float(model_params.get("opt_lr", 0.01))
        self.opt_beta1 = float(model_params.get("opt_beta1", 0.9))
        self.opt_beta2 = float(model_params.get("opt_beta2", 0.999))
        self.opt_eps = float(model_params.get("opt_eps", 1e-8))
        self.opt_max_iter = int(model_params.get("opt_max_iter", 500))
        self.opt_tol = float(model_params.get("opt_tol", 1e-8))
        self.eig_tol = float(model_params.get("eig_tol", 1e-12))

        # --- Dynamic Heuristics & Inference Thresholds ---
        self.mask_thresh = float(model_params.get("mask_thresh", 1e-5))
        self.probe_mult = float(model_params.get("probe_mult", 0.1))
        self.temp_mult = float(model_params.get("temp_mult", 0.1))
        self.temp_min = float(model_params.get("temp_min", 0.5))
        self.temp_max = float(model_params.get("temp_max", 2.0))
        self.mask_penalty = float(model_params.get("mask_penalty", 1e-5))
        self.eps = float(model_params.get("global_eps", 1e-12))

        # ---------- FULL HESSIAN + OPTIMISATION ----------
        self.pi_hessian = np.ones((self.K, self.N))
        for k in range(self.K):
            xi = self.X[k]
            H = self._full_hessian(xi)
            self.pi_hessian[k] = self._optimise_precision(H)

    def _full_hessian(self, x: np.ndarray) -> np.ndarray:
        scores = self.X @ (self.R.T @ x)
        scores = scores - scores.max()
        p = np.exp(self.beta * scores)
        p = p / p.sum()

        R_xi = self.X @ self.R.T
        term1 = (R_xi.T * p) @ R_xi
        mean_rxi = p @ R_xi
        term2 = np.outer(mean_rxi, mean_rxi)

        return self.R - (self.eta * self.beta * (term1 - term2))

    def _optimise_precision(self, H: np.ndarray) -> np.ndarray:
        N = self.N
        d = np.ones(N)
        d_low = np.sqrt(self.pi_min)
        d_high = np.sqrt(self.pi_max)

        m = np.zeros(N)
        v = np.zeros(N)

        for i in range(1, self.opt_max_iter + 1):
            D = np.diag(d)
            A = D @ H @ D
            eigvals, eigvecs = np.linalg.eigh(A)
            lam_min, lam_max = eigvals[0], eigvals[-1]

            if lam_min < self.eig_tol:
                break

            v_max = eigvecs[:, -1]
            v_min = eigvecs[:, 0]
            H_D_vmax = H @ (D @ v_max)
            H_D_vmin = H @ (D @ v_min)
            g_max = 2.0 * v_max * H_D_vmax
            g_min = 2.0 * v_min * H_D_vmin
            grad = g_max / lam_max - g_min / lam_min

            m = self.opt_beta1 * m + (1 - self.opt_beta1) * grad
            v = self.opt_beta2 * v + (1 - self.opt_beta2) * (grad ** 2)
            m_hat = m / (1 - self.opt_beta1 ** i)
            v_hat = v / (1 - self.opt_beta2 ** i)
            d_new = d - self.opt_lr * m_hat / (np.sqrt(v_hat) + self.opt_eps)

            d_new = np.clip(d_new, d_low, d_high)

            if np.linalg.norm(d_new - d) < self.opt_tol:
                d = d_new
                break
            d = d_new

        Pi = d ** 2
        Pi = Pi / np.mean(Pi)
        return Pi

    def predict_precision(self, corrupted_query: np.ndarray) -> np.ndarray:
        if corrupted_query.shape != (self.N,):
            raise ValueError(f"corrupted_query must have shape ({self.N},)")

        masked = np.abs(corrupted_query) < self.mask_thresh
        valid = ~masked

        diffs = self.X[:, valid] - corrupted_query[valid]
        weighted_sq = (diffs ** 2) * np.diag(self.R)[valid]
        dists = np.sum(weighted_sq, axis=1)

        nearest_idx = int(np.argmin(dists))
        min_dist = dists[nearest_idx]
        mean_dist = np.mean(dists)

        is_probe = np.all(valid) and min_dist < (mean_dist * self.probe_mult)

        if is_probe:
            p = self.pi_hessian[nearest_idx].copy()
        else:
            dist_std = np.std(dists) + self.eps
            temperature = np.clip(dist_std * self.temp_mult, self.temp_min, self.temp_max)            
            weights = np.exp((-dists + np.max(-dists)) / temperature)
            weights /= weights.sum() + self.eps

            blended_target = weights @ self.X

            deviation = np.abs(corrupted_query - blended_target)
            q_std = np.std(corrupted_query) + self.eps
            trust = np.exp(-(deviation / q_std) ** 2)

            p = trust * self.pi_hessian[nearest_idx]
            p[masked] = self.mask_penalty

        mean_p = np.mean(p)
        if mean_p > 0:
            p = p / mean_p
        return np.clip(p, self.pi_min, self.pi_max)