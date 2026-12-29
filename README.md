# Experiment 7 — Render deployment

This Flask app trains a logistic regression model on the built-in scikit-learn breast cancer dataset and shows the test results. Scaling is fitted on training data through a pipeline. Results are cached per process.

## Deploy

1. Upload the contents of this folder to the root of a GitHub repository.
2. In Render, select New > Web Service and connect the repository.
3. Choose Python 3. Set Build Command to `pip install -r requirements.txt` and Start Command to `gunicorn app:app --bind 0.0.0.0:$PORT`.
4. Deploy and open the provided URL.

## Run locally

Create a virtual environment, install requirements, then run `python app.py`. Open http://localhost:10000.

The model is for educational use only.
