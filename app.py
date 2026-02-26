from flask import Flask, render_template, request
import joblib
import os
import sqlite3

app = Flask(__name__)

label_map = {
    "Hate": "❌ Hate Speech (identity_hate / threat)",
    "Offensive": "⚠️ Offensive Content (toxic, obscene, insult)",
    "Non-Hate": "✅ Safe Content (Non-Toxic)"
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

model = joblib.load(os.path.join(MODEL_DIR, "hate_speech_model.pkl"))
vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))

print("✅ Model and vectorizer loaded successfully")

DB_PATH = os.path.join(BASE_DIR, "comments.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS comments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            comment TEXT,
            flagged INTEGER DEFAULT 0
        )
    """)
    conn.commit()
    conn.close()

init_db()

def save_comment(username, comment, flagged=0):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO comments (username, comment, flagged) VALUES (?, ?, ?)",
        (username, comment, flagged)
    )
    conn.commit()
    conn.close()

def get_comments():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT username, comment, flagged FROM comments ORDER BY id DESC"
    ).fetchall()
    conn.close()
    return rows

@app.route("/")
def home():
    return render_template("index.html", comments=get_comments())

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("comment", "").strip()
    username = "demo_user"

    if not text:
        return render_template("index.html",
                               prediction="⚠️ Please enter some text",
                               comments=get_comments())

    text_vector = vectorizer.transform([text])
    raw_result = model.predict(text_vector)[0]
    prediction = label_map.get(raw_result, "Unknown")

    # Save all comments — flagged=0 for safe, flagged=1 for hate/offensive
    if raw_result == "Non-Hate":
        save_comment(username, text, flagged=0)
    else:
        save_comment(username, text, flagged=1)

    return render_template("index.html",
                           prediction=prediction,
                           input_text=text,
                           comments=get_comments())

if __name__ == "__main__":
    app.run(debug=True, port=5001)