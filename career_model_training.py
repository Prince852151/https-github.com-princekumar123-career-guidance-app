# career_model_training.py
import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

print("🚀 Starting Career Model Training...")

# -------------------------------
# 1. Enhanced Demo Dataset
# -------------------------------
# More comprehensive dataset with realistic patterns
np.random.seed(42)

# Generate synthetic data for better training
n_students = 200

data = {
    "Math": np.random.normal(75, 15, n_students).clip(0, 100),
    "Physics": np.random.normal(70, 18, n_students).clip(0, 100),
    "Chemistry": np.random.normal(72, 16, n_students).clip(0, 100),
    "Biology": np.random.normal(68, 20, n_students).clip(0, 100),
    "English": np.random.normal(65, 12, n_students).clip(0, 100),
    "Computer": np.random.normal(70, 25, n_students).clip(0, 100),
    "Commerce": np.random.normal(60, 18, n_students).clip(0, 100)
}

# Create career labels based on subject strengths
career_labels = []
for i in range(n_students):
    math_score = data["Math"][i]
    physics_score = data["Physics"][i]
    chemistry_score = data["Chemistry"][i]
    biology_score = data["Biology"][i]
    computer_score = data["Computer"][i]
    commerce_score = data["Commerce"][i]
    
    # PCM average for Engineering
    pcm_avg = (math_score + physics_score + chemistry_score) / 3
    
    # PCB average for Medical
    pcb_avg = (physics_score + chemistry_score + biology_score) / 3
    
    # Computer + Math for IT
    it_avg = (computer_score + math_score) / 2
    
    # Determine career based on highest aptitude
    if pcm_avg >= 75 and math_score >= 70:
        if computer_score >= 80:
            career_labels.append("Computer Science")
        else:
            career_labels.append("Engineering")
    elif pcb_avg >= 70 and biology_score >= 75:
        career_labels.append("Medical")
    elif it_avg >= 75 and computer_score >= 70:
        career_labels.append("Computer Science")
    elif commerce_score >= 65:
        career_labels.append("Commerce")
    else:
        career_labels.append("Arts")

data["CareerStream"] = career_labels

# Convert to DataFrame
df = pd.DataFrame(data)

# Add some manual high-quality samples
manual_samples = [
    [95, 92, 88, 45, 70, 90, 50, "Computer Science"],
    [90, 88, 85, 40, 75, 85, 55, "Engineering"],
    [70, 85, 82, 95, 65, 60, 45, "Medical"],
    [60, 50, 55, 90, 70, 50, 85, "Commerce"],
    [45, 40, 50, 60, 85, 45, 80, "Arts"],
    [88, 90, 87, 42, 78, 92, 58, "Engineering"],
    [65, 75, 78, 88, 72, 55, 70, "Medical"],
    [85, 70, 75, 50, 80, 95, 65, "Computer Science"]
]

manual_df = pd.DataFrame(manual_samples, columns=df.columns)
df = pd.concat([df, manual_df], ignore_index=True)

print(f"📊 Dataset created with {len(df)} samples")
print(f"📈 Career distribution:")
print(df['CareerStream'].value_counts())

# -------------------------------
# 2. Features (X) and Target (y)
# -------------------------------
feature_columns = ["Math", "Physics", "Chemistry", "Biology", "English", "Computer", "Commerce"]
X = df[feature_columns]
y = df["CareerStream"]

print(f"✅ Features: {feature_columns}")
print(f"✅ Classes: {list(y.unique())}")

# -------------------------------
# 3. Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"📚 Training samples: {len(X_train)}")
print(f"🧪 Testing samples: {len(X_test)}")

# -------------------------------
# 4. Model Training
# -------------------------------
print("🤖 Training Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    class_weight='balanced'
)
model.fit(X_train, y_train)

# -------------------------------
# 5. Model Evaluation
# -------------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"🎯 Model Accuracy: {accuracy:.3f}")
print("\n📋 Detailed Classification Report:")
print(classification_report(y_test, y_pred))

# Feature importance
print("\n🔍 Feature Importance:")
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

for _, row in feature_importance.iterrows():
    print(f"  {row['feature']}: {row['importance']:.3f}")

# -------------------------------
# 6. Save Model
# -------------------------------
try:
    joblib.dump(model, "trained_career_model.pkl")
    print("\n✅ Model saved as 'trained_career_model.pkl'")
    
    # Also save feature names for consistency
    model_info = {
        'model': model,
        'feature_names': feature_columns,
        'classes': list(model.classes_),
        'accuracy': accuracy
    }
    
    joblib.dump(model_info, "career_model_complete.pkl")
    print("✅ Complete model info saved as 'career_model_complete.pkl'")
    
except Exception as e:
    print(f"❌ Error saving model: {e}")

# -------------------------------
# 7. Test Sample Predictions
# -------------------------------
print("\n🧪 Testing sample predictions:")

test_cases = [
    [90, 88, 85, 40, 75, 85, 55],  # Should predict Engineering
    [70, 82, 80, 92, 68, 60, 50],  # Should predict Medical
    [85, 75, 70, 45, 80, 95, 60],  # Should predict Computer Science
    [55, 45, 50, 60, 70, 40, 85]   # Should predict Commerce/Arts
]

test_labels = ["Strong PCM", "Strong PCB", "Strong CS", "Balanced/Commerce"]

for i, (case, label) in enumerate(zip(test_cases, test_labels)):
    prediction = model.predict([case])[0]
    probabilities = model.predict_proba([case])[0]
    max_prob = max(probabilities)
    print(f"  Test {i+1} ({label}): {prediction} (confidence: {max_prob:.2f})")

print("\n🎉 Model training completed successfully!")
print("📁 Files created:")
print("  - trained_career_model.pkl (basic model)")
print("  - career_model_complete.pkl (complete info)")