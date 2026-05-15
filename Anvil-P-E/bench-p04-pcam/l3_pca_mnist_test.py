"""
L3-style PCA-MNIST Evaluation for bench-p04-pcam.

Simulates the paper's Section 6.6 evaluation:
- Patterns are PCA-projected digit images (non-uniform variance across dims)
- R has non-uniform diagonal (reflecting PCA eigenvalue structure)
- Mask noise corrupts random subsets of dimensions
- This creates the structured Hessian that enables 30x spread reduction

Usage:
    python l3_pca_mnist_test.py
"""
import numpy as np
import time
from pcam_model import PCAMModel
from checks import retrieval_accuracy, per_pattern_spread, anisotropy_spread, spread_reduction
from adapters.myteam import Engine
from adapters.dummy import DummyAgent


# ========== PCA-MNIST Data Generator ==========

def make_pca_mnist_patterns(K: int = 16, N: int = 64, seed: int = 42) -> np.ndarray:
    """
    Generate patterns that mimic PCA-projected MNIST digits.
    
    Key property: variance decays across dimensions (like PCA eigenvalues).
    Early dims (0-10) have high variance → capture coarse digit shape.
    Late dims (50-63) have low variance → capture fine details.
    
    This creates the non-uniform Hessian structure needed for Jacobi
    preconditioning to produce the paper's ~30x spread reduction.
    """
    rng = np.random.default_rng(seed)
    
    # PCA eigenvalue decay: lambda_i = 1 / (i+1)^0.8
    # This mimics real MNIST PCA where top components dominate
    pca_eigenvalues = 1.0 / (np.arange(1, N + 1) ** 0.8)
    pca_std = np.sqrt(pca_eigenvalues)  # (N,)
    
    # Generate K/2 "parent" digit prototypes
    half = K // 2
    parents = rng.standard_normal((half, N)) * pca_std[None, :]
    
    # Generate "twin" confusable digits (e.g., 4/9, 3/8)
    # Twins differ primarily in the high-variance (early) dimensions
    twin_noise = rng.standard_normal((half, N)) * pca_std[None, :] * 0.3
    twins = parents + twin_noise
    
    X = np.concatenate([parents, twins], axis=0)
    
    # Normalise to unit L2 (preserving the non-uniform structure)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(norms, 1e-12)
    
    return X


def build_pca_mnist_R(N: int = 64, seed: int = 42) -> np.ndarray:
    """
    Build an R matrix with non-uniform diagonal, matching PCA structure.
    
    R = diag(alpha_i) + gamma * L + delta * 11^T
    
    Key difference from build_default_R: alpha_i varies across dimensions!
    Alpha_i is proportional to 1/lambda_i (inverse PCA eigenvalue).
    This means high-variance dimensions (early) have LOW R_ii,
    and low-variance dimensions (late) have HIGH R_ii.
    
    This creates the non-uniform Hessian that enables spread reduction.
    """
    rng = np.random.default_rng(seed)
    
    # Non-uniform diagonal: proportional to inverse PCA eigenvalues
    pca_eigenvalues = 1.0 / (np.arange(1, N + 1) ** 0.8)
    # Scale so mean alpha ≈ 0.5 (same as default)
    alpha_diag = 0.5 * (pca_eigenvalues.max() / pca_eigenvalues)
    # Clip to [0.2, 2.0] to keep the system stable
    alpha_diag = np.clip(alpha_diag, 0.2, 2.0)
    
    A = np.diag(alpha_diag)
    
    # Same graph Laplacian as the default
    gamma = 0.2
    delta = 0.05  # Smaller delta to not overwhelm the diagonal structure
    edge_p = 0.1
    
    adj_upper = (rng.random((N, N)) < edge_p).astype(float)
    adj_upper = np.triu(adj_upper, 1)
    adj = adj_upper + adj_upper.T
    deg = adj.sum(axis=1)
    deg_safe = np.where(deg > 0, deg, 1.0)
    d_inv_sqrt = 1.0 / np.sqrt(deg_safe)
    norm_adj = d_inv_sqrt[:, None] * adj * d_inv_sqrt[None, :]
    L = np.eye(N) - norm_adj
    
    R = A + gamma * L + delta * np.ones((N, N))
    R = 0.5 * (R + R.T)
    return R


def corrupt_pca_mnist(query: np.ndarray, p: float, rng: np.random.Generator,
                       sigma: float = 0.4) -> np.ndarray:
    """Mask corruption + Gaussian noise, same as the harness."""
    N = query.shape[0]
    mask = rng.random(N) < p
    out = query.copy()
    out[mask] = 0.0
    out = out + rng.standard_normal(N) * (sigma / np.sqrt(N))
    norm = np.linalg.norm(out)
    if norm > 1e-12:
        out = out / norm
    return out


# ========== L3 Evaluation ==========

def run_l3_evaluation(seed: int = 42, K: int = 16, N: int = 64):
    print(f"\n{'='*70}")
    print(f"  L3 PCA-MNIST Evaluation  (seed={seed}, K={K}, N={N})")
    print(f"{'='*70}")
    
    # 1. Generate PCA-MNIST data
    X = make_pca_mnist_patterns(K, N, seed)
    R = build_pca_mnist_R(N, seed)
    
    # 2. Check structural properties
    R_diag = np.diag(R)
    print(f"\n  R diagonal: min={R_diag.min():.3f}  max={R_diag.max():.3f}  "
          f"std={R_diag.std():.4f}  ratio={R_diag.max()/R_diag.min():.2f}x")
    
    model = PCAMModel(X, R)
    
    # Check Hessian structure at pattern 0
    H = model.hessian(X[0])
    H = 0.5 * (H + H.T)
    h_diag = np.diag(H)
    print(f"  H diagonal: min={h_diag.min():.3f}  max={h_diag.max():.3f}  "
          f"std={h_diag.std():.4f}  ratio={h_diag.max()/h_diag.min():.2f}x")
    
    # Check if Jacobi would work
    evals_H = np.linalg.eigvalsh(H)
    base_spread = evals_H.max() / evals_H.min() if evals_H.min() > 0 else float('inf')
    
    pi_jacobi = 1.0 / np.maximum(h_diag, 0.05)
    pi_jacobi = np.clip(pi_jacobi, 0.1, 10.0)
    pi_jacobi = pi_jacobi / pi_jacobi.mean()
    pi_sqrt = np.sqrt(pi_jacobi)
    S = (pi_sqrt[:, None] * H) * pi_sqrt[None, :]
    evals_S = np.linalg.eigvalsh(S)
    evals_S = evals_S[evals_S > 1e-9]
    jacobi_spread = evals_S.max() / evals_S.min() if len(evals_S) > 1 else 1.0
    
    print(f"\n  Baseline spread (pi=1):   {base_spread:.2f}")
    print(f"  Jacobi spread (pi=1/H):  {jacobi_spread:.2f}")
    print(f"  Theoretical reduction:    {base_spread / jacobi_spread:.1f}x")
    
    # 3. Build agents
    params = {
        "R": R, "eta": model.eta, "beta": model.beta,
        "dt": model.dt, "T_max": model.T_max, "tol": model.tol,
        "T_in": model.T_in, "pi_min": model.pi_min, "pi_max": model.pi_max,
    }
    agent = Engine(X, params)
    dummy = DummyAgent(X, params)
    
    # 4. Check Hessian activation
    print(f"\n  Hessian activation gate:")
    for k in range(min(4, K)):
        h_var = np.std(np.diag(model.hessian(X[k]))) / np.mean(np.diag(model.hessian(X[k])))
        print(f"    Pattern {k}: H_diag variation = {h_var:.4f} "
              f"({'ACTIVE (>0.01)' if h_var > 0.01 else 'INACTIVE'})")
    
    # 5. Retrieval test
    print(f"\n  --- Retrieval Test ---")
    noise_levels = [0.5, 0.7, 0.8]
    n_per_level = 100
    rng = np.random.default_rng(seed)
    
    queries, truths, levels = [], [], []
    for sigma in noise_levels:
        for _ in range(n_per_level):
            idx = int(rng.integers(K))
            q = corrupt_pca_mnist(X[idx], sigma, rng)
            queries.append(q)
            truths.append(idx)
            levels.append(sigma)
    queries = np.array(queries)
    truths = np.array(truths)
    
    t0 = time.time()
    base_acc = retrieval_accuracy(model, dummy, queries, truths)
    agent_acc = retrieval_accuracy(model, agent, queries, truths)
    dur = time.time() - t0
    
    delta = agent_acc - base_acc
    print(f"  Baseline accuracy:  {base_acc:.4f}")
    print(f"  Agent accuracy:     {agent_acc:.4f}")
    print(f"  Δ accuracy:         {delta:+.4f}  {'✅ PASS' if delta >= 0.05 else '⚠️  Below 0.05' if delta > 0 else '❌ NEGATIVE'}")
    
    # 6. Anisotropy test
    print(f"\n  --- Anisotropy Test ---")
    rng2 = np.random.default_rng(seed)
    indices = rng2.choice(K, size=min(16, K), replace=False).tolist()
    
    spread_result = spread_reduction(model, agent, dummy, indices, seed=seed)
    
    print(f"  Baseline spread:    {spread_result['baseline_spread']:.4f}")
    print(f"  Agent spread:       {spread_result['agent_spread']:.4f}")
    print(f"  Reduction factor:   {spread_result['reduction_factor']:.2f}x", end="  ")
    
    factor = spread_result['reduction_factor']
    if factor >= 10.0:
        print("✅ FULL MARKS (≥10x)")
    elif factor >= 2.0:
        print(f"✅ PARTIAL ({factor:.1f}x, target ≥10x)")
    elif factor > 1.0:
        print(f"⚠️  Some isotropisation ({factor:.1f}x)")
    else:
        print(f"❌ No improvement ({factor:.2f}x)")
    
    # 7. Score
    print(f"\n  --- Score ---")
    print(f"  Duration:           {dur:.1f}s")
    
    # Retrieval scoring
    if delta <= 0:
        ret_pts = 0.0
    elif delta >= 0.05:
        ret_pts = 70.0
    else:
        ret_pts = 70.0 * (delta / 0.05)
    
    # Anisotropy scoring
    if factor <= 1.0:
        aniso_pts = 0.0
    elif factor >= 10.0:
        aniso_pts = 20.0
    else:
        aniso_pts = 20.0 * np.log(factor) / np.log(10.0)
    
    print(f"  Retrieval pts:      {ret_pts:.1f} / 70")
    print(f"  Anisotropy pts:     {aniso_pts:.1f} / 20")
    print(f"  TOTAL:              {ret_pts + aniso_pts:.1f} / 90")
    print()
    
    return {"delta": delta, "spread_factor": factor, "ret_pts": ret_pts, 
            "aniso_pts": aniso_pts, "total": ret_pts + aniso_pts}


if __name__ == "__main__":
    print("\n" + "="*70)
    print("  PCAM L3 PCA-MNIST Simulation")
    print("  Simulating the paper's Section 6.6 structured evaluation")
    print("="*70)
    
    seeds = [42, 101, 7, 13]
    all_results = []
    
    for s in seeds:
        r = run_l3_evaluation(seed=s, K=16, N=64)
        all_results.append(r)
    
    print("\n" + "="*70)
    print("  AGGREGATE RESULTS")
    print("="*70)
    deltas = [r["delta"] for r in all_results]
    factors = [r["spread_factor"] for r in all_results]
    totals = [r["total"] for r in all_results]
    
    print(f"  Mean Δ accuracy:    {np.mean(deltas):+.4f}")
    print(f"  Min  Δ accuracy:    {np.min(deltas):+.4f}")
    print(f"  Mean spread factor: {np.mean(factors):.2f}x")
    print(f"  Min  spread factor: {np.min(factors):.2f}x")
    print(f"  Mean total score:   {np.mean(totals):.1f} / 90")
    print()
