# make_dummy_model.py
import joblib
from sklearn.dummy import DummyClassifier

# Dummy model create
clf = DummyClassifier(strategy="most_frequent")
clf.fit([[50]*7, [60]*7], [0, 1])  # trivial training data

# App ke liye expected structure
model_dict = {
    "model": clf,
    "feature_names": ["Math", "Physics", "Chemistry", "Biology", "English", "Computer", "Commerce"],
    "classes": ["Engineering", "Medical", "Computer Science", "Commerce", "Arts"],
    "accuracy": 0.5
}

# File save
joblib.dump(model_dict, "career_model_complete.pkl", "trained_career_model.pkl")
print("✅ Wrote career_model_complete.pkl (dummy model in correct format)")
