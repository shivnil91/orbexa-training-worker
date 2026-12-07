# Orbexa training worker

Polls the Orbexa app for training jobs and runs them on Baseten. Secrets (ORBEXA_WORKER_KEY, BASETEN_API_KEY) come from environment variables set in the host, never from this repo.

Run: python worker.py
