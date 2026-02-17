import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


print("Loading dataset...")
df = pd.read_csv("civic_complaints_dataset.csv")


df.dropna(inplace=True)


print("Training model...")

model = make_pipeline(TfidfVectorizer(), MultinomialNB())


model.fit(df['text'], df['category'])


print("Saving model to complaint_model.pkl...")
with open("complaint_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model training completed successfully!")
