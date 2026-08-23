import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import os
print(os.getcwd())
print(os.path.exists("data/emails.csv"))

# Load data
df = pd.read_csv(r"C:\Users\ajayk\OneDrive\Attachments\Desktop\Email_Priority_Classification\data\emails.csv")


X = df["email_text"]
y = df["priority"]

# TF-IDF
vectorizer = TfidfVectorizer(stop_words="english")
X_tfidf = vectorizer.fit_transform(X)

# Model
model = MultinomialNB()
model.fit(X_tfidf, y)

# Save model & vectorizer
pickle.dump(model, open("model/priority_model.pkl", "wb"))
pickle.dump(vectorizer, open("model/tfidf_vectorizer.pkl", "wb"))

print("Model trained and saved successfully")
