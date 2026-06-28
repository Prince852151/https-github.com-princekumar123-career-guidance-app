#!/usr/bin/env python3
"""
check_model.py

Validate and smoke-test saved career-stream model files (joblib).
Compatible with model dicts saved by career_model_training.py and
with plain sklearn Pipelines / estimators.

Usage:
    python check_model.py --model trained_career_model.pkl
    python check_model.py --model career_model_complete.pkl --test-csv sample_students.csv --out model_report.json

Author: Generated for Prince Kumar (updated)
"""

import argparse
import joblib
import os
import sys
import json
import traceback
from typing import Any, Dict, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Default feature names expected by the Streamlit app
DEFAULT_FEATURE_NAMES = ['Math', 'Physics', 'Chemistry', 'Biology', 'English', 'Computer', 'Commerce']

COMMON_SUBJECTS = [
    'math', 'mathematics', 'physics', 'chemistry', 'biology', 'bio',
    'accounts', 'accountancy', 'business', 'business studies', 'economics', 'eco',
    'english', 'computer', 'computer science', 'cs', 'informatics',
    'science', 'social', 'social science', 'hindi', 'history', 'geography', 'commerce'
]


def normalize_col_name(name: str) -> str:
    return str(name).strip().lower().replace(' ', '').replace('_', '')


def detect_subjects(columns):
    col_map = {}
    normalized_cols = {normalize_col_name(c): c for c in columns}
    for norm_col, orig_col in normalized_cols.items():
        for subj in COMMON_SUBJECTS:
            norm_subj = normalize_col_name(subj)
            if norm_subj in norm_col or norm_col in norm_subj:
                if subj not in col_map:
                    col_map[subj] = orig_col
                break
    return col_map


def load_joblib_model(path: str) -> Any:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


def is_sklearn_estimator(obj) -> bool:
    return isinstance(obj, BaseEstimator) or isinstance(obj, Pipeline)


def extract_pipeline_components(model_obj: Any) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
    """
    Attempt to retrieve imputer, scaler, classifier from model_obj.
    Accepts:
     - dict with keys 'imputer','scaler','classifier'
     - sklearn Pipeline object (search for SimpleImputer, StandardScaler, estimator)
     - plain classifier (returned as classifier, others None)
    Returns tuple (imputer, scaler, classifier) or (None,None,None) if not found.
    """
    imputer = None
    scaler = None
    classifier = None

    # If model_obj is a dict of components
    if isinstance(model_obj, dict):
        imputer = model_obj.get('imputer') or model_obj.get('imputer_') or model_obj.get('impute')
        scaler = model_obj.get('scaler') or model_obj.get('scaler_') or model_obj.get('scale')
        classifier = model_obj.get('classifier') or model_obj.get('estimator') or model_obj.get('model')
        # If classifier itself is a dict (e.g. top-level dict had 'model' which is dict), unwrap
        if isinstance(classifier, dict):
            # some training save styles store pipeline dict under 'model' then actual classifier under 'classifier'
            classifier = classifier.get('classifier') or classifier.get('estimator') or classifier.get('model') or classifier
    # If sklearn Pipeline, parse steps
    if isinstance(model_obj, Pipeline):
        for name, step in model_obj.steps:
            # detect by type name
            cls_name = step.__class__.__name__.lower()
            if 'imput' in cls_name or isinstance(step, SimpleImputer):
                imputer = step
            elif 'scal' in cls_name or isinstance(step, StandardScaler):
                scaler = step
            else:
                # treat last non-transformer as classifier candidate
                classifier = step
    # If it's an estimator directly
    if is_sklearn_estimator(model_obj) and not isinstance(model_obj, Pipeline):
        classifier = model_obj

    return imputer, scaler, classifier


def make_prediction_with_components(imputer, scaler, classifier, X: pd.DataFrame):
    """
    Do transform/predict using the components. Returns (preds, probs_or_none)
    """
    X_proc = X.copy()
    try:
        if imputer is not None:
            X_proc = pd.DataFrame(imputer.transform(X_proc), columns=X_proc.columns)
    except Exception:
        # If fit() not called (unlikely), skip and try later - caller will catch
        pass
    try:
        if scaler is not None:
            X_proc = pd.DataFrame(scaler.transform(X_proc), columns=X_proc.columns)
    except Exception:
        pass

    # classifier predict
    preds = None
    probs = None
    if classifier is None:
        raise ValueError("No classifier available to make predictions.")
    if hasattr(classifier, 'predict'):
        preds = classifier.predict(X_proc.values if hasattr(classifier, 'n_features_in_') and classifier.n_features_in_ == X_proc.shape[1] else X_proc)
    else:
        raise ValueError("Classifier has no predict() method.")
    if hasattr(classifier, 'predict_proba'):
        try:
            probs = classifier.predict_proba(X_proc)
        except Exception:
            probs = None
    return preds, probs


def infer_feature_input_from_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    col_map = detect_subjects(df.columns)
    # Build feature frame in DEFAULT_FEATURE_NAMES order
    rows = []
    for _, row in df.iterrows():
        r = {}
        # try synonyms
        r['Math'] = first_valid_numeric_from_row(row, col_map, ['math', 'mathematics'])
        r['Physics'] = first_valid_numeric_from_row(row, col_map, ['physics'])
        r['Chemistry'] = first_valid_numeric_from_row(row, col_map, ['chemistry'])
        r['Biology'] = first_valid_numeric_from_row(row, col_map, ['biology', 'bio'])
        r['English'] = first_valid_numeric_from_row(row, col_map, ['english', 'eng'])
        r['Computer'] = first_valid_numeric_from_row(row, col_map, ['computer', 'computer science', 'cs'])
        r['Commerce'] = first_valid_numeric_from_row(row, col_map, ['accounts', 'accountancy', 'business', 'economics', 'commerce'])
        rows.append(r)
    X = pd.DataFrame(rows, columns=DEFAULT_FEATURE_NAMES)
    return X, df


def first_valid_numeric_from_row(row, col_map, keys):
    for key in keys:
        col = col_map.get(key)
        if col is not None and col in row:
            val = row.get(col)
            try:
                if pd.isna(val):
                    continue
                return float(val)
            except Exception:
                continue
    return np.nan


def build_synthetic_sample(n=3) -> pd.DataFrame:
    rng = np.random.RandomState(123)
    data = []
    for _ in range(n):
        row = {
            'Math': float(np.clip(rng.normal(65, 15), 0, 100)),
            'Physics': float(np.clip(rng.normal(60, 18), 0, 100)),
            'Chemistry': float(np.clip(rng.normal(60, 18), 0, 100)),
            'Biology': float(np.clip(rng.normal(58, 20), 0, 100)),
            'English': float(np.clip(rng.normal(62, 12), 0, 100)),
            'Computer': float(np.clip(rng.normal(55, 20), 0, 100)),
            'Commerce': float(np.clip(rng.normal(55, 18), 0, 100))
        }
        data.append(row)
    return pd.DataFrame(data, columns=DEFAULT_FEATURE_NAMES)


def safe_json_dumps(obj):
    try:
        return json.dumps(obj, indent=2, default=str)
    except Exception:
        return str(obj)


def summarize_model(obj: Any) -> Dict:
    summary = {'type': type(obj).__name__}
    if isinstance(obj, dict):
        keys = list(obj.keys())
        summary['keys'] = keys
        # try to list feature_names/classes if present
        if 'feature_names' in obj:
            summary['feature_names'] = obj.get('feature_names')
        if 'classes' in obj:
            summary['classes'] = obj.get('classes')
        if 'accuracy' in obj:
            summary['accuracy'] = obj.get('accuracy')
        # introspect nested 'model'
        if 'model' in obj:
            summary['model_inner_type'] = type(obj['model']).__name__
    elif isinstance(obj, Pipeline):
        summary['pipeline_steps'] = [s[0] for s in obj.steps]
    elif is_sklearn_estimator(obj):
        summary['estimator'] = type(obj).__name__
    return summary


def validate_model_file(path: str) -> Dict:
    report = {
        'model_path': path,
        'ok': False,
        'errors': [],
        'warnings': [],
        'summary': None,
        'smoke_test': None
    }
    try:
        loaded = load_joblib_model(path)
    except Exception as e:
        report['errors'].append(f"Failed to load joblib: {e}")
        return report

    report['summary'] = summarize_model(loaded)

    # Determine where core components live
    # Common layouts:
    # 1) model_info = { 'model': pipeline_dict_or_pipeline, 'feature_names': [...], 'classes': [...], 'accuracy': ... }
    # 2) pipeline object directly (sklearn Pipeline)
    # 3) model dict with 'imputer','scaler','classifier' etc
    model_container = None
    feature_names = None
    classes = None
    accuracy = None

    if isinstance(loaded, dict):
        # case 1
        model_container = loaded.get('model') or loaded.get('pipeline') or loaded.get('estimator') or loaded
        feature_names = loaded.get('feature_names') or loaded.get('features') or None
        classes = loaded.get('classes') or loaded.get('labels') or None
        accuracy = loaded.get('accuracy') or loaded.get('acc') or None
    else:
        # load directly
        model_container = loaded

    # Try to extract components
    imputer, scaler, classifier = extract_pipeline_components(model_container)

    # If model_container is a dict but contains pipeline (nested), try to unwrap
    if classifier is None and isinstance(model_container, dict):
        # maybe model_container itself has keys like 'classifier' at top
        classifier = model_container.get('classifier') or model_container.get('estimator') or None
        if classifier and isinstance(classifier, dict):
            # maybe deeper structure
            imputer = classifier.get('imputer') or imputer
            scaler = classifier.get('scaler') or scaler
            classifier = classifier.get('classifier') or classifier.get('estimator') or classifier

    # Validate feature_names
    if feature_names is None:
        report['warnings'].append("Model missing 'feature_names' field. Expected feature list like DEFAULT_FEATURE_NAMES.")
    else:
        # ensure it's list-like
        if not isinstance(feature_names, (list, tuple)):
            report['warnings'].append("'feature_names' is present but not a list/tuple.")
        else:
            missing = [f for f in DEFAULT_FEATURE_NAMES if f not in feature_names]
            if missing:
                report['warnings'].append(f"Model's feature_names missing expected features: {missing}")

    # Check classifier presence
    if classifier is None:
        report['errors'].append("No classifier detected in model object (no sklearn estimator, no 'classifier' key).")
        # Still attempt to proceed if model_container itself is an estimator
        if is_sklearn_estimator(model_container):
            classifier = model_container

    # Smoke test predictions on small synthetic sample
    smoke = {'ok': False, 'predictions': None, 'probs': None, 'error': None}
    try:
        X_sample = build_synthetic_sample(3)
        # If model expects specific feature order, reorder if possible
        if feature_names and isinstance(feature_names, (list, tuple)):
            # attempt to match columns
            cols_present = [c for c in feature_names if c in X_sample.columns]
            if cols_present and len(cols_present) == len(DEFAULT_FEATURE_NAMES):
                X_sample = X_sample[feature_names]
        # Do prediction
        preds = None
        probs = None
        # If model_container is Pipeline or estimator
        if isinstance(model_container, Pipeline) or is_sklearn_estimator(model_container):
            try:
                preds = model_container.predict(X_sample)
            except Exception:
                # try numpy values
                preds = model_container.predict(X_sample.values)
            if hasattr(model_container, 'predict_proba'):
                try:
                    probs = model_container.predict_proba(X_sample)
                except Exception:
                    probs = None
        else:
            # use components
            preds, probs = make_prediction_with_components(imputer, scaler, classifier, X_sample)
        smoke['ok'] = True
        smoke['predictions'] = preds.tolist() if hasattr(preds, 'tolist') else list(preds)
        if probs is not None:
            try:
                smoke['probs'] = (np.round(np.array(probs).tolist(), 4))
            except Exception:
                smoke['probs'] = str(probs)
    except Exception as e:
        smoke['error'] = f"Smoke test failed: {e}\n{traceback.format_exc()}"

    report['smoke_test'] = smoke

    # Optional: If user supplied a test CSV, we will do real predictions in other function
    report['ok'] = (len(report['errors']) == 0)
    return report


def run_test_csv(model_path: str, csv_path: str, out_json: Optional[str] = None) -> Dict:
    """
    Load the model and run predictions over rows in csv_path (best-effort).
    Returns a report dict describing results, and optionally writes predictions to CSV/JSON.
    """
    result = {'model_path': model_path, 'csv_path': csv_path, 'rows': 0, 'predictions_written': None, 'errors': []}
    try:
        model_loaded = load_joblib_model(model_path)
    except Exception as e:
        result['errors'].append(f"Failed to load model: {e}")
        return result

    # unwrap
    model_container = model_loaded.get('model') if isinstance(model_loaded, dict) and 'model' in model_loaded else model_loaded
    feature_names = model_loaded.get('feature_names') if isinstance(model_loaded, dict) else None

    # prepare X from csv
    try:
        X_inferred, orig_df = infer_feature_input_from_csv(csv_path)
        result['rows'] = len(orig_df)
    except Exception as e:
        result['errors'].append(f"Failed to read/test CSV: {e}")
        return result

    # reorder columns to model's feature_names when possible
    if feature_names and isinstance(feature_names, (list, tuple)):
        missing = [f for f in feature_names if f not in X_inferred.columns]
        if not missing:
            X = X_inferred[feature_names]
        else:
            # try keep default order
            X = X_inferred[DEFAULT_FEATURE_NAMES]
    else:
        X = X_inferred

    # get components
    imputer, scaler, classifier = extract_pipeline_components(model_container)
    preds = None
    probs = None
    try:
        if isinstance(model_container, Pipeline) or is_sklearn_estimator(model_container):
            preds = model_container.predict(X)
            if hasattr(model_container, 'predict_proba'):
                try:
                    probs = model_container.predict_proba(X)
                except Exception:
                    probs = None
        else:
            preds, probs = make_prediction_with_components(imputer, scaler, classifier, X)
    except Exception as e:
        result['errors'].append(f"Prediction failed: {e}\n{traceback.format_exc()}")
        return result

    # attach predictions to orig_df
    orig_df = orig_df.reset_index(drop=True)
    orig_df['Model_Prediction'] = preds
    if probs is not None:
        # attach top-prob or full probs as JSON
        try:
            probs_arr = np.array(probs)
            if probs_arr.ndim == 2 and probs_arr.shape[1] <= 10:
                # add top probability and top class index
                top_idx = probs_arr.argmax(axis=1)
                top_prob = probs_arr.max(axis=1)
                orig_df['Model_Top_Prob'] = top_prob
            else:
                orig_df['Model_Probs'] = probs_arr.tolist()
        except Exception:
            orig_df['Model_Probs'] = str(probs)

    # Save predictions if out_json requested or to CSV next to input
    try:
        base_out = None
        if out_json:
            base_out = out_json
            with open(base_out, 'w', encoding='utf8') as f:
                json.dump({'predictions': orig_df.to_dict(orient='records')}, f, indent=2, default=str)
            result['predictions_written'] = base_out
        else:
            csv_out = os.path.splitext(csv_path)[0] + '.with_predictions.csv'
            orig_df.to_csv(csv_out, index=False)
            result['predictions_written'] = csv_out
    except Exception as e:
        result['errors'].append(f"Failed to write predictions: {e}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Check and smoke-test career-stream model saved by joblib")
    parser.add_argument('--model', type=str, default='trained_career_model.pkl', help='Path to joblib model file')
    parser.add_argument('--test-csv', type=str, default=None, help='Optional CSV file with student rows to run predictions on')
    parser.add_argument('--out', type=str, default=None, help='Optional JSON report output path')
    args = parser.parse_args()

    model_path = args.model
    report = validate_model_file(model_path)

    print("\n==== Model Validation Summary ====")
    print(f"Model path: {report.get('model_path')}")
    print("Load/structure summary:")
    print(safe_json_dumps(report.get('summary')))

    if report.get('warnings'):
        print("\nWarnings:")
        for w in report['warnings']:
            print(" -", w)

    if report.get('errors'):
        print("\nErrors:")
        for e in report['errors']:
            print(" -", e)
    else:
        print("\nNo structural errors detected.")

    print("\nSmoke test:")
    smoke = report.get('smoke_test')
    if smoke:
        if smoke.get('ok'):
            print(" - Smoke predictions:", smoke.get('predictions'))
            if smoke.get('probs') is not None:
                print(" - Smoke probs (approx):", smoke.get('probs'))
            else:
                print(" - No predict_proba available or failed.")
        else:
            print(" - Smoke test failed:", smoke.get('error'))

    # If user supplied a CSV, run a fuller test
    csv_report = None
    if args.test_csv:
        print(f"\nRunning predictions on CSV: {args.test_csv} ...")
        csv_report = run_test_csv(model_path, args.test_csv, out_json=args.out)
        if csv_report.get('errors'):
            print("CSV test errors:")
            for e in csv_report['errors']:
                print(" -", e)
        else:
            print(f"CSV test completed. Rows processed: {csv_report.get('rows')}")
            print("Predictions written to:", csv_report.get('predictions_written'))

    # Optionally write JSON report with everything
    if args.out:
        final_report = {'validation': report, 'csv_test': csv_report}
        try:
            with open(args.out, 'w', encoding='utf8') as f:
                json.dump(final_report, f, indent=2, default=str)
            print(f"\nFull JSON report written to: {args.out}")
        except Exception as e:
            print(f"\nFailed to write JSON report: {e}")

    # Exit code
    if report.get('errors'):
        print("\nResult: model validation FAILED (see errors above).\n")
        sys.exit(2)
    else:
        print("\nResult: model validation PASSED (basic checks).")
        sys.exit(0)


if __name__ == '__main__':
    main()
