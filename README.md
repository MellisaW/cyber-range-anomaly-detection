# Hybrid Autoencoder + Isolation Forest Anomaly Detection

Simulated cyber range testbed for network traffic anomaly detection.
See /docs for the full proposal (Chapters 1-3) and diagrams.

## Layout
- testbed/     — attacker, victim, and network configs for the cyber range
- capture/     — traffic capture configs and raw capture output
- features/    — scripts converting captured traffic into flow-level features
- models/      — autoencoder and Isolation Forest implementations
- fusion/      — consensus (AND-rule) decision logic
- evaluation/  — detection rate / FPR / precision / recall / benchmarking scripts
- data/        — raw and processed testbed traffic, plus the UNSW-NB15 benchmark
- dashboard/   — results interface (optional Flask app / mockup)
- notebooks/   — exploration and prototyping notebooks (Colab-compatible)
- docs/        — proposal chapters, diagrams, references
