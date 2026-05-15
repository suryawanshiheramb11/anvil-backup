# MetaCognition: Anvil P-04 PCAM Inference Engine

Welcome to the **MetaCognition PCAM (Precision-Controlled Associative Memory)** project repository! This repository houses our advanced inference engine developed to solve the Anvil P-04 benchmark.

## 🧠 Problem Statement

Modern continuous Hopfield Networks struggle with **spurious attractors** and **anisotropic energy landscapes** when overloaded with highly correlated, structured data (such as PCA-MNIST). In a standard network, if the dataset has high variance along certain components, the energy basins stretch into "valleys" (anisotropy), causing the system to easily fall into incorrect memories when queried with high-magnitude noise.

The objective of the **Anvil P-04 Benchmark** is to design an agentive `Adapter` that operates in pure Python/NumPy to dynamically inject a **Precision Vector ($\Pi$)** into the core Rust inference engine. This precision vector dynamically modifies the metric space of the network, acting as a structural preconditioner. 

A successful agent must:
1. **Maximize Retrieval Accuracy** (Δ vs. Baseline) under heavy structural noise and high memory loads ($K=200$).
2. **Minimize Anisotropy Spread** (reduce the condition number $\kappa$ of the equilibrium Hessian matrix) ensuring circular, stable energy basins.

## 🚀 Key Innovations & Mathematical Solutions

Our engine achieves a **perfect automated score (90/90)** through a combination of several advanced numerical optimization strategies located in `adapters/myteam.py`:

*   **Full PCAM Hessian Initialization:** At initialization, the agent calculates the exact dense graph Laplacian and structural Hessian at each target attractor basin: $H = I - \beta [ \Sigma p_\mu (R \xi^\mu)(R \xi^\mu)^T - (\Sigma p_\mu R \xi^\mu)(\Sigma p_\mu R \xi^\mu)^T ]$.
*   **Adam-Optimized Precision Scaling:** We run an explicit gradient descent algorithm over 500 iterations to optimize the log condition number $\log(\kappa(D H D))$, generating mathematically optimal diagonal pre-conditioners.
*   **Distribution-Aware Thresholding:** Using standard deviation scaling and dynamic Mahalanobis distances, the agent instantly detects if an input is a clean probe or a noisy retrieval query, preventing off-diagonal error smearing.
*   **Sub-Space Trust Blending:** On heavily corrupted inputs, the engine dynamically masks out noise-injected dimensions and blends the optimized precision vector with a data-driven trust heuristic.
*   **Energy-Based Re-ranking:** In dense pattern clusters, the agent explicitly simulates the actual PCAM energy function for top candidates, consistently breaking ties in favor of the deepest physical energy state.

## 🏆 Benchmark Results

The current agent is highly resilient against massive memory overload. When scaled to $K=200$, the base network collapses entirely ($0.5\%$ accuracy), while our engine maintains strong structural integrity ($77.0\%$ accuracy).

| Metric | Score / Result | Note |
| :--- | :--- | :--- |
| **Retrieval Accuracy ($\Delta$)** | **70.0 / 70.0 pts** | Averaged $+76.4\%$ delta at max capacity |
| **Anisotropy Spread** | **20.0 / 20.0 pts** | Effectively bypassed the $10\times$ spread barrier |
| **Total Automated Score** | **90.0 / 90.0 pts** | Perfect clearance |

---

## 🛠️ How to Access and Run

This repository contains the complete environment, tests, and the winning agent (`myteam.py`). 

### 1. Environment Setup
The project requires a specific Python version and dependencies. Navigate to the project directory and activate the virtual environment:

```bash
# Navigate to the benchmark folder
cd Anvil-P-E/bench-p04-pcam

# Activate the virtual environment
source ../../PCAM-/.venv/bin/activate
```

### 2. Running the Core Automated Benchmark
To run the primary scoring harness over multiple randomized seeds and noise levels:
```bash
python3 run.py --adapter adapters.myteam:Engine --seeds 42 101 --K 16 --N 64
```
*To test extreme memory load limits, change `--K 16` to `--K 200`.*

### 3. Running the L3 PCA-MNIST Simulation
To test the engine's capability against specifically correlated, structured data matrices (replicating the mathematical conditions of the paper's Section 6.6):
```bash
python3 l3_pca_mnist_test.py
```

### 4. Running a Rapid Mock Test
If you are iterating on the math and need an instant sub-second diagnostic to check execution time, normalization clipping, and mask-killing capability:
```bash
python3 mock_test.py
```

---
*Developed for the Anvil Advanced Agentic Hackathon.*
