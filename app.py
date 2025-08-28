from flask import Flask, render_template, request, redirect, url_for
import pandas as pd

app = Flask(__name__)
app.secret_key = 'secret'  # Required for session if needed

# Load datasets
jee_df = pd.read_csv("static/kaggle_pivot_raw.csv")
jee_df["District"] = jee_df["college_name"].apply(lambda x: x.split(",")[-1].strip() if isinstance(x, str) else "Unknown")

gate_df = pd.read_csv("static/gate2024.csv")

# Home Page
@app.route("/")
def home():
    return render_template("home.html")

# About Page
@app.route("/about")
def about():
    return render_template("about.html")

# JEE / CET Prediction Page
@app.route("/jee", methods=["GET", "POST"])
def jee_form():
    exam_types = jee_df["score_type"].unique()
    seat_types = jee_df["seat_type"].unique()
    districts = sorted(jee_df["District"].dropna().unique())

    return render_template("index.html", exam_types=exam_types, seat_types=seat_types, districts=districts)

# JEE / CET Prediction Result
@app.route("/predict", methods=["POST"])
def predict():
    exam_type = request.form.get("exam_type")
    seat_type = request.form.get("seat_type")
    district = request.form.get("district")
    percentage = float(request.form.get("percentage"))

    filtered = jee_df[
        (jee_df["score_type"] == exam_type) &
        (jee_df["seat_type"] == seat_type) &
        (jee_df["District"] == district) &
        (jee_df["mean"] <= percentage)
    ]

    results = filtered[["college_name", "District", "branch", "seat_type", "mean"]].sort_values(by="mean", ascending=False)
    return render_template("results.html", colleges=results.to_dict(orient="records"))

# GATE Predictor Form Page
@app.route("/gate", methods=["GET", "POST"])
def gate_predict():
    branches = gate_df["Test Paper"].tolist()
    if request.method == "POST":
        selected_branch = request.form.get("branch")
        category = request.form.get("category")
        marks = float(request.form.get("marks"))

        return redirect(url_for("gate_result", branch=selected_branch, category=category, marks=marks))

    return render_template("gate.html", branches=branches)

# GATE Result Display Page
@app.route("/gate_result")
def gate_result():
    branch = request.args.get("branch")
    category = request.args.get("category")
    marks = float(request.args.get("marks"))

    row = gate_df[gate_df["Test Paper"] == branch].iloc[0]

    if category == "GEN":
        cutoff = row["Cut-off (GEN)"]
    elif category == "OBC":
        cutoff = row["Cut-off (OBC-NCL/EWS)"]
    elif category == "SC":
        cutoff = row["Cut-off (SC/ST/PwD)"]
    else:
        cutoff = 100

    eligible = marks >= cutoff

    result = {
        "branch": branch,
        "category": category,
        "marks": marks,
        "cutoff": cutoff,
        "eligible": eligible
    }

    return render_template("gate_result.html", result=result)

# Run the app
if __name__ == "__main__":
    app.run(debug=True)
