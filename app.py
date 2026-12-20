
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("/content/career_recommendation/career_recommendation_model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    recommendations = []

    if request.method == "POST":
        student = pd.DataFrame([{
            "Age": int(request.form["age"]),
            "Highest_qualification": request.form["qualification"],
            "Stream": request.form["stream"],
            "Current_Academic_Level": request.form["academic_level"],
            "Grade_CGPA_Percentage": float(request.form["grade"]),
            "Technical_Skills": request.form["skills"],
            "Fields_of_Interest": request.form["interests"],
            "Skills_Interests": request.form["skills"] + " " + request.form["interests"]
        }])

        probabilities = model.predict_proba(student)[0]
        careers = model.classes_

        top_indices = probabilities.argsort()[-3:][::-1]

        for i in top_indices:
            recommendations.append({
                "career": careers[i],
                "probability": round(probabilities[i] * 100, 2)
            })

    return render_template("index.html", recommendations=recommendations)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
