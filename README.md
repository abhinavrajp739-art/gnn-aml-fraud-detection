\# GNN Anti-Money Laundering (AML) Fraud Detection



Benchmarking \*\*Graph Neural Networks (GraphSAGE)\*\* against a tabular \*\*MLP\*\* baseline for detecting coordinated money-laundering rings in transaction graphs, trained with PyTorch Geometric on CUDA.



\## Why Graphs?

Traditional node-level classifiers (MLP) only inspect an account's own features and miss relational structure. By aggregating neighborhood representations across transaction edges, \*\*GraphSAGE\*\* captures multi-hop laundering patterns (e.g., 5-node smurfing/layering rings) even in noisy, imbalanced graphs.



\## Baseline Results (Synthetic AML Graph — 4,000 nodes, 16,197 edges, 5% fraud)



| Model | Uses Graph Edges? | Test PR-AUC | Test ROC-AUC | Test F1 |

| :--- | :---: | :---: | :---: | :---: |

| \*\*MLP\*\* | No | 0.1191 | 0.6725 | 0.1399 |

| \*\*GraphSAGE\*\* | Yes | \*\*0.1264\*\* | \*\*0.7064\*\* | \*\*0.2034\*\* |



> Trained on an NVIDIA GeForce RTX 4050 Laptop GPU (CUDA) with PyTorch 2.16.0 and PyTorch Geometric.



\## Project Structure

\- `src/train\_graphsage.py` — Synthetic AML graph generator + MLP vs GraphSAGE training

\- `.gitignore` — Excludes `.venv/`, cache files, and data artifacts

\- `README.md` — Project overview and benchmark results



\## Quickstart

1\. Create and activate a virtual environment: `python -m venv .venv` then `.venv\\Scripts\\activate`

2\. Install dependencies: `pip install torch torch\_geometric scikit-learn numpy`

3\. Run training: `python src/train\_graphsage.py`



\## Roadmap

\- \[x] CUDA-accelerated GraphSAGE vs MLP baseline

\- \[ ] Add Precision-Recall and ROC curve visualizations (`assets/`)

\- \[ ] Compare against \*\*GAT\*\* (Graph Attention Network)

\- \[ ] Scale to the \*\*Elliptic Bitcoin AML\*\* dataset

\-

