from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load models
priority_model = pickle.load(open("model/priority_model.pkl", "rb"))
vectorizer = pickle.load(open("model/tfidf_vectorizer.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():

    # Initialize variables (important)
    summary = None
    chart_data = None
    high_emails = []
    categories = {}

    if request.method == "POST":

        file = request.files.get("file")

        if file:

            content = file.read().decode("utf-8")
            emails = content.splitlines()

            emails = [e.strip() for e in emails if e.strip()]

            if len(emails) > 0:

                vectors = vectorizer.transform(emails)

                priority_pred = priority_model.predict(vectors)
                total = len(priority_pred)
                high = list(priority_pred).count("High")
                medium = list(priority_pred).count("Medium")
                low = list(priority_pred).count("Low")

                summary = {
                    "total": total,
                    "high": high,
                    "medium": medium,
                    "low": low
                }

                chart_data = [high, medium, low]

                # High priority email list
                for email, pred in zip(emails, priority_pred):
                    if pred == "High":
                        high_emails.append(email)

            

    return render_template(
        "index.html",
        summary=summary,
        chart_data=chart_data,
        high_emails=high_emails,
        categories=categories
    )

if __name__ == "__main__":
    app.run(debug=True)