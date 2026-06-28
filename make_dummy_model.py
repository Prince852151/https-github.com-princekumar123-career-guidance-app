#!/usr/bin/env python3
"""
make_dummy_model.py

Create a dummy career-stream model compatible with:
 - streamlit_app.py
 - career_model_training.py
 - check_model.py / debug_joblib.py

It generates synthetic student marks, trains a small RandomForest pipeline,
evaluates it, and saves a joblib file containing a model-info dict:

{
  'model': sklearn.Pipeline,
  'components': {'imputer': SimpleImputer, 'scaler': StandardScaler, 'classifier': RandomForestClassifier},
  'feature_names': ['Math','Physics','Chemistry','Biology','English','Computer','Commerce'],
  'classes': [...],
  'accuracy': 0.87
}

Usage:
    python make_dummy_model.py --synthetic-n 1000 --out trained_career_model.pkl --backup career_model_complete.pkl
"""

import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
import os
import warnings

warnings.filterwarnings("ignore")
DEFAULT_FEATURE_NAMES = ['Math', 'Physics', 'Chemistry', 'Biology', 'English', 'Computer', 'Commerce']

def generate_synthetic_data(n=1000, seed=42):
    rng = np.random.RandomState(seed)
    rows = []
    labels = []
    for _ in range(n):
        math = rng.normal(65, 18)
        physics = rng.normal(60, 20)
        chemistry = rng.normal(60, 20)
        biology = rng.normal(58, 22)
        english = rng.normal(62, 15)
        computer = rng.normal(55, 25)
        commerce = rng.normal(55, 20)

        feats = [math, physics, chemistry, biology, english, computer, commerce]
        feats = [float(np.clip(f, 0, 100)) for f in feats]
        math, physics, chemistry, biology, english, computer, commerce = feats

        pcm = np.mean([math, physics, chemistry])
        pcb = np.mean([physics, chemistry, biology])
        mcs = np.mean([math, computer])
        comm = commerce

        if mcs >= 75:
            label = 'Computer Science'
        elif pcm >= 75:
            label = 'Engineering'
        elif pcb >= 75:
            label = 'Medical'
        elif comm >= 70:
            label = 'Commerce'
        elif english >= 70:
            label = 'Arts'
        else:
            scores = {'Engineering': pcm, 'Medical': pcb, 'Computer Science': mcs, 'Commerce': comm, 'Arts': english}
            label = max(scores.items(), key=lambda x: x[1])[0]

        rows.append({
            'Math': math, 'Physics': physics, 'Chemistry': chemistry,
            'Biology': biology, 'English': english, 'Computer': computer, 'Commerce': commerce
        })
        labels.append(label)
    df = pd.DataFrame(rows, columns=DEFAULT_FEATURE_NAMES)
    df['Career'] = labels
    return df

def build_and_save_model(df, label_col='Career', out='trained_career_model.pkl', backup='career_model_complete.pkl', test_size=0.2, cv=5, seed=42):
    X = df[DEFAULT_FEATURE_NAMES].copy()
    y = df[label_col].astype(str).copy()

    # Prepare pipeline components
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)

    # Create sklearn Pipeline
    pipeline = Pipeline([
        ('imputer', imputer),
        ('scaler', scaler),
        ('clf', clf)
    ])

    # Label encode target
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=test_size, random_state=seed, stratify=y_enc if len(set(y_enc)) > 1 else None)

    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    try:
        class_report = classification_report(y_test, y_pred, target_names=list(le.classes_), zero_division=0)
    except Exception:
        class_report = "Unavailable"

    cv_scores = cross_val_score(pipeline, X, y_enc, cv=min(cv, max(2, len(y_enc)//5)), scoring='accuracy')
    cv_mean = float(np.mean(cv_scores))

    # Build model-info dict compatible with streamlit_app.py
    model_info = {
        'model': pipeline,  # sklearn Pipeline
        'components': {
            'imputer': pipeline.named_steps.get('imputer'),
            'scaler': pipeline.named_steps.get('scaler'),
            'classifier': pipeline.named_steps.get('clf')
        },
        'feature_names': DEFAULT_FEATURE_NAMES,
        'classes': list(le.classes_),
        'accuracy': acc,
        'cv_mean_accuracy': cv_mean
    }

    # Save both primary and backup
    joblib.dump(model_info, out)
    joblib.dump(model_info, backup)

    return {
        'out': out,
        'backup': backup,
        'test_accuracy': acc,
        'cv_scores': cv_scores.tolist(),
        'classification_report': class_report,
        'n_samples': len(df)
    }

def main():
    parser = argparse.ArgumentParser(description="Create & save a dummy career-stream model (joblib).")
    parser.add_argument('--synthetic-n', type=int, default=1000, help='Number of synthetic samples to generate')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--out', type=str, default='trained_career_model.pkl', help='Primary output joblib filename')
    parser.add_argument('--backup', type=str, default='career_model_complete.pkl', help='Backup output joblib filename')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test split fraction for evaluation')
    parser.add_argument('--cv', type=int, default=5, help='Cross-validation folds')
    args = parser.parse_args()

    print("Generating synthetic data (n=%d, seed=%d)..." % (args.synthetic_n, args.seed))
    df = generate_synthetic_data(n=args.synthetic_n, seed=args.seed)
    print("Training model and saving to:", args.out, "and", args.backup)
    info = build_and_save_model(df, label_col='Career', out=args.out, backup=args.backup, test_size=args.test_size, cv=args.cv, seed=args.seed)

    print("Done.")
    print("Samples:", info['n_samples'])
    print("Test accuracy:", info['test_accuracy'])
    print("CV mean accuracy:", np.mean(info['cv_scores']))
    print("Classification Report:\n", info['classification_report'])
    print("Saved model files:", info['out'], info['backup'])

if __name__ == '__main__':
    main()
