import numpy as np
import time

# Import from the hackathon's native data and model files
from data import make_patterns
from pcam_model import build_default_R
from adapters.myteam import Engine

def run_mock_test_k200():
    K = 200
    N = 64
    seed = 42
    np.random.seed(seed)

    print(f"--- Running Fast Mock Test for K={K}, N={N} ---")

    # 1. Generate synthetic patterns and structural matrix via harness tools
    print("Generating patterns and R matrix...")
    X = make_patterns(K, N, seed)
    R = build_default_R(N, seed=seed)

    # Standard harness parameters
    model_params = {
        "R": R,
        "beta": 8.0,
        "eta": 0.5,
        "pi_min": 0.1,
        "pi_max": 10.0
    }

    # 2. Initialize your Agent
    print("Initializing Engine...")
    agent = Engine(X, model_params)

    # 3. Create a Heavily Corrupted Query (Simulating 'The Eclipse' mask)
    target_idx = 0
    true_pattern = X[target_idx].copy()
    
    # Corrupt exactly 40% of the dimensions with heavy noise
    corrupted_query = true_pattern.copy()
    num_corrupted = int(N * 0.4)
    mask_indices = np.random.choice(N, size=num_corrupted, replace=False)
    clean_indices = np.setdiff1d(np.arange(N), mask_indices)
    
    # Inject heavy noise into the masked indices
    corrupted_query[mask_indices] += np.random.randn(num_corrupted) * 2.5
    
    # Re-normalize to keep it within expected energy bounds
    corrupted_query /= np.linalg.norm(corrupted_query)

    # 4. Predict Precision
    print("\nPredicting precision vector...")
    t0 = time.time()
    precision = agent.predict_precision(corrupted_query)
    t1 = time.time()

    # 5. Evaluate the agent's logic
    print("\n=== Agent Diagnostics ===")
    print(f"Execution Time: {(t1 - t0) * 1000:.2f} ms")
    print(f"Precision Mean: {np.mean(precision):.3f} (Trace should be kept stable)")
    print(f"Precision Min : {np.min(precision):.3f} (Clamped >= {model_params['pi_min']})")
    print(f"Precision Max : {np.max(precision):.3f} (Clamped <= {model_params['pi_max']})")
    
    # 6. The Core Verification
    # A good agent should output LOW precision for corrupted dims and HIGH for clean dims
    corrupted_precision_mean = np.mean(precision[mask_indices])
    clean_precision_mean = np.mean(precision[clean_indices])
    
    print("\n=== Noise Isolation Check ===")
    print(f"Mean precision on CORRUPTED dims : {corrupted_precision_mean:.3f}")
    print(f"Mean precision on CLEAN dims     : {clean_precision_mean:.3f}")
    
    if clean_precision_mean > (corrupted_precision_mean * 1.5):
        print("✅ SUCCESS: Agent successfully identified and heavily penalized the noise!")
    elif clean_precision_mean > corrupted_precision_mean:
        print("⚠️ WARNING: Agent identified noise, but separation is weak.")
    else:
        print("❌ FAIL: Agent is trusting noisy dimensions more than clean ones. Math is inverted.")

if __name__ == "__main__":
    run_mock_test_k200()