from functools import lru_cache

from flask import Flask, render_template_string
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Experiment 7</title>
<style>
body {font-family: system-ui, sans-serif; background:#f3f6fa; color:#182539; margin:0}
main {max-width:850px; margin:40px auto; padding:24px}
section {background:white; border-radius:12px; padding:22px; margin:16px 0}
h1,h2 {margin-top:0} .score {font-size:2.2rem; color:#126a61; font-weight:700}
pre {overflow:auto; line-height:1.6} table {border-collapse:collapse}
th,td {padding:10px 18px; border:1px solid #d8e0eb; text-align:center}
</style>
</head>
<body><main>
<h1>Experiment 7</h1>
<p>Logistic regression on the Wisconsin breast cancer dataset</p>
<section><h2>Accuracy</h2><div class="score">{{ accuracy }}</div>
<p>Training samples: {{ train_count }} · Test samples: {{ test_count }}</p></section>
<section><h2>Confusion matrix</h2>
<p>Rows are actual labels. Columns are predicted labels.</p>
<table><tr><th></th><th>Malignant</th><th>Benign</th></tr>
{% for row in matrix %}<tr><th>{{ labels[loop.index0] }}</th>
{% for value in row %}<td>{{ value }}</td>{% endfor %}</tr>{% endfor %}</table></section>
<section><h2>Classification report</h2><pre>{{ report }}</pre></section>
<p>Educational experiment only. Not intended for clinical diagnosis.</p>
</main></body></html>
"""

@lru_cache(maxsize=1)
def run_experiment():
    data = load_breast_cancer()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    return {
        "accuracy": f"{accuracy_score(y_test, predictions):.2%}",
        "matrix": confusion_matrix(y_test, predictions).tolist(),
        "labels": list(data.target_names),
        "report": classification_report(y_test, predictions, target_names=data.target_names),
        "train_count": len(y_train),
        "test_count": len(y_test),
    }

@app.get("/")
def index():
    return render_template_string(PAGE, **run_experiment())

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
