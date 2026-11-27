from pathlib import Path
import json 
import pickle 
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


BASE_DIR= Path(__file__).resolve().parent
DATA_PATH= BASE_DIR / "Data" / "reviews.csv"
MODEL_DIR= BASE_DIR / "Models"
MODEL_DIR.mkdir(exist_ok=True)

#1 Load the data
df= pd.read_csv(DATA_PATH)
#Data Cleaning
df= df.dropna(subset=["review", "sentiment"])
df["review"]= df["review"].astype(str)
df["sentiment"]=df["sentiment"].astype(str).str.lower().str.strip()

#Separate input X and target y
X= df["review"]
y= df["sentiment"]

#Split the data into training and testing sets
X_train, X_test, y_train, y_test= train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

#Build NLP+ ML Pipeline
model= Pipeline([ 
    ("vectorizer", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1,2),
        max_features=5000),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42)))
])

#Train the model
model.fit(X_train, y_train)
predictions= model.predict(X_test)
accuracy= accuracy_score(y_test, predictions)

print("Dataset rows:", len(df))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Test accuracy:", f"{accuracy:.2f}")
print("\nClassification Report:\n")
print(classification_report(y_test, predictions, zero_division=0))
print("confusion matrix:\n", confusion_matrix(y_test, predictions, labels=sorted(y.unique())))

#Retrain on all available data for stramlit application
model.fit(X, y)
with open(MODEL_DIR / "sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)
    
metrics= {
    "accuracy": round(float(accuracy), 4),
    "total_records": int(len(df)),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test))
}