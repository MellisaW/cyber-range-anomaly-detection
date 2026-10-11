# Cyber Range Anomaly Detection Dashboard

A read-only Flask dashboard presenting the project's detection results and
evaluation metrics. It reads existing CSV and JSON outputs; it does not
retrain models or modify evaluation results.

## Requirements

- Python 3
- Flask
- pandas

## Run locally

From the project root, activate the project's virtual environment:

source .venv/bin/activate


Install the dashboard dependencies if needed:
python -m pip install Flask pandas


Start the dashboard:
python dashboard/app.py

Open the following address in a browser on the same machine:
http://127.0.0.1:5000
Stop the server with Ctrl+C.

Dashboard sections
- Phase 4: Isolation Forest, Autoencoder, and hybrid AND/OR evaluation metrics.
- Phase 6: SSH authentication and mixed-service scenario summaries.
- Phase 7: The observed controlled SSH remote-access scenario.
- Phase 8: UNSW-NB15 benchmark metrics and attack-category results.

Data sources
The dashboard reads existing project outputs from data/processed/, including
the Phase 4 detector results, Phase 6 consolidated scenario summary, Phase 7
SSH prediction results, and Phase 8 UNSW-NB15 benchmark metrics.
The UNSW-NB15 benchmark uses a separate feature space and separately trained
Isolation Forest. Its results should not be interpreted as a direct comparison
against the project's frozen Autoencoder, Isolation Forest, or hybrid models.

Limitations
Results depend on the available evaluation files and the scenarios tested.
The dashboard is intended for local project demonstration and reporting, not
as a production network-monitoring or real-time alerting system.

