#!/usr/bin/env python3
"""
debug_joblib.py

Developer utility to inspect, validate and smoke-test joblib model files used
with the Career Stream Analyzer (streamlit_app.py / career_model_training.py).

Handles model files saved as:
 - dict with keys: 'model' (pipeline or dict), 'feature_names', 'classes', 'accuracy'
 - sklearn Pipeline object
 - plain sklearn estimator object
 - dict-of-components: {'imputer':..., 'scaler':..., 'classifier':...}

Outputs a human-readable summary and can run smoke tests / CSV predictions.

Author: Generated for Prince Kumar (adapted)
"""

import argparse
import joblib
import os
import json
import traceback
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError

# Default feature order expected by the Streamlit app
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


def safe_load(path: str) -> Any:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    try:
        obj = joblib.load(path)
        return obj
    except Exception as e:
        raise RuntimeError(f"Failed to load joblib file: {e}")


def is_sklearn_estimator(obj) -> bool:
    try:
        return isinstance(obj, BaseEstimator) or isinstance(obj, Pipeline)
    except Exception:
        return False


def summarize(obj: Any, depth=0) -> Dict:
    """
    Return a small summary dict describing object type and key info (non-exhaustive).
    """
    s = {'type': type(obj).__name__}
    if isinstance(obj, dict):
        s['keys'] = list(obj.keys())
        if 'feature_names' in obj:
            s['feature_names'] = obj.get('feature_names')
        if 'classes' in obj:
            s['classes'] = obj.get('classes')
        if 'accuracy' in obj:
            s['accuracy'] = obj.get('accuracy')
        # nested model summary
        if 'model' in obj:
            try:
                s['model_inner'] = summarize(obj['model'], depth + 1)
            except Exception:
                s['model_inner'] = str(type(obj['model']).__name__)
    elif isinstance(obj, Pipeline):
        s['steps'] = [name for name, _ in obj.steps]
    elif is_sklearn_estimator(obj):
        s['estimator'] = type(obj).__name__
    return s


def extract_components(container: Any) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
    """
    Try to extract (imputer, scaler, classifier) from container.
    Container may be:
     - dict with keys 'imputer', 'scaler', 'classifier' (or variants),
     - dict that contains 'model' which itself may be a Pipeline or dict,
     - sklearn Pipeline,
     - sklearn estimator directly.
    Returns tuple (imputer, scaler, classifier) where any item can be None.
    """
    imputer = None
    scaler = None
    classifier = None

    # if container is dict, try common names
    if isinstance(container, dict):
        # common keys
        for k in ['imputer', 'impute', 'imputer_']:
            if k in container and imputer is None:
                imputer = container[k]
        for k in ['scaler', 'scale', 'scaler_']:
            if k in container and scaler is None:
                scaler = container[k]
        for k in ['classifier', 'estimator', 'model', 'pipe']:
            if k in container and classifier is None:
                classifier = container[k]
        # sometimes container['model'] is itself a dict of components
        if classifier and isinstance(classifier, dict):
            # try deeper extraction
            deeper = classifier
            for k in ['imputer', 'scaler', 'classifier', 'estimator', 'model']:
                if k in deeper:
                    val = deeper[k]
                    if isinstance(val, (Pipeline, BaseEstimator)):
                        classifier = val
                        break
            # try to fill imputer/scaler from deeper dict
            for k in ['imputer', 'scaler']:
                if k in deeper and locals().get(k) is None:
                    if k == 'imputer':
                        imputer = deeper[k]
                    else:
                        scaler = deeper[k]

    # if container is Pipeline, inspect steps
    if isinstance(container, Pipeline):
        for name, step in container.steps:
            clsname = type(step).__name__.lower()
            if 'imput' in clsname or isinstance(step, SimpleImputer):
                imputer = step
            elif 'scal' in clsname or isinstance(step, StandardScaler):
                scaler = step
            else:
                classifier = step

    # If container is a sklearn estimator (not Pipeline)
    if is_sklearn_estimator(container) and not isinstance(container, Pipeline):
        classifier = container

    return imputer, scaler, classifier


def try_predict(container: Any, X: pd.DataFrame) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    """
    Try to run predict/predict_proba using container.
    Container can be pipeline/estimator/dict-of-components.
    Returns preds, probs (or None), error_message (or None).
    """
    imputer, scaler, classifier = extract_components(container)
    try:
        # If container is Pipeline or estimator, try direct predict
        if isinstance(container, Pipeline) or is_sklearn_estimator(container):
            try:
                preds = container.predict(X)
            except NotFittedError as e:
                return None, None, f"Model not fitted: {e}"
            except Exception:
                # try with numpy values
                preds = container.predict(X.values)
            probs = None
            if hasattr(container, 'predict_proba'):
                try:
                    probs = container.predict_proba(X)
                except Exception:
                    probs = None
            return np.asarray(preds), (np.asarray(probs) if probs is not None else None), None
        # otherwise use extracted components
        if classifier is None:
            return None, None, "No classifier found in container."
        X_proc = X.copy()
        if imputer is not None:
            try:
                X_proc = pd.DataFrame(imputer.transform(X_proc), columns=X_proc.columns)
            except Exception:
                # maybe not fitted - try using values anyway
                pass
        if scaler is not None:
            try:
                X_proc = pd.DataFrame(scaler.transform(X_proc), columns=X_proc.columns)
            except Exception:
                pass
        preds = classifier.predict(X_proc)
        probs = None
        if hasattr(classifier, 'predict_proba'):
            try:
                probs = classifier.predict_proba(X_proc)
            except Exception:
                probs = None
        return np.asarray(preds), (np.asarray(probs) if probs is not None else None), None
    except Exception as e:
        return None, None, f"Prediction failed: {e}\n{traceback.format_exc()}"


def build_synthetic_X(n=3) -> pd.DataFrame:
    rng = np.random.RandomState(123)
    rows = []
    for _ in range(n):
        rows.append({
            'Math': float(np.clip(rng.normal(65, 15), 0, 100)),
            'Physics': float(np.clip(rng.normal(60, 18), 0, 100)),
            'Chemistry': float(np.clip(rng.normal(60, 18), 0, 100)),
            'Biology': float(np.clip(rng.normal(58, 20), 0, 100)),
            'English': float(np.clip(rng.normal(62, 12), 0, 100)),
            'Computer': float(np.clip(rng.normal(55, 20), 0, 100)),
            'Commerce': float(np.clip(rng.normal(55, 18), 0, 100))
        })
    return pd.DataFrame(rows, columns=DEFAULT_FEATURE_NAMES)


def infer_X_from_file(path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read CSV/XLSX and try to infer feature columns (map synonyms).
    Returns (X_dataframe_in_DEFAULT_ORDER, original_df)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    lower = path.lower()
    if lower.endswith('.csv'):
        df = pd.read_csv(path)
    elif lower.endswith('.xlsx') or lower.endswith('.xls'):
        df = pd.read_excel(path, engine='openpyxl')
    else:
        raise ValueError("Unsupported file format. Use CSV or XLSX.")
    col_map = detect_subjects(df.columns)
    rows = []
    for _, row in df.iterrows():
        r = {}
        # try synonyms for each default feature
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
    for k in keys:
        col = col_map.get(k)
        if col and col in row:
            v = row.get(col)
            try:
                if pd.isna(v):
                    continue
                return float(v)
            except Exception:
                continue
    return np.nan


def try_export_pipeline(loaded: Any, out_path: str) -> Tuple[bool, str]:
    """
    If loaded contains imputer/scaler/classifier objects which are sklearn estimators,
    try to assemble a sklearn Pipeline and save via joblib.
    Returns (success, message).
    """
    # find dict-level model container if present
    container = None
    if isinstance(loaded, dict):
        container = loaded.get('model') or loaded
    else:
        container = loaded

    imputer, scaler, classifier = extract_components(container)

    # require classifier
    if classifier is None:
        return False, "No classifier found to build pipeline."

    # check types
    from sklearn.base import TransformerMixin
    components = []
    if imputer is not None and isinstance(imputer, TransformerMixin):
        components.append(('imputer', imputer))
    if scaler is not None and isinstance(scaler, TransformerMixin):
        components.append(('scaler', scaler))
    components.append(('estimator', classifier))

    # attempt to build pipeline
    try:
        pipeline = Pipeline(components)
        joblib.dump(pipeline, out_path)
        return True, f"Pipeline exported and saved to: {out_path}"
    except Exception as e:
        return False, f"Failed to construct/save pipeline: {e}\n{traceback.format_exc()}"


def pretty_print(obj):
    try:
        print(json.dumps(obj, indent=2, default=str))
    except Exception:
        print(obj)


def main():
    parser = argparse.ArgumentParser(description="Debug and inspect joblib model files for Career Stream Analyzer")
    parser.add_argument('--model', '-m', required=True, help='Path to joblib model file to inspect')
    parser.add_argument('--smoke', action='store_true', help='Run smoke test predictions on synthetic data')
    parser.add_argument('--test-file', '-t', help='CSV/XLSX file containing student rows to run predictions on')
    parser.add_argument('--out', '-o', help='Where to write CSV/JSON predictions for --test-file (default: <test-file>.with_predictions.csv)')
    parser.add_argument('--export-pipeline', help='Attempt to reconstruct and export sklearn Pipeline to this path (joblib)')
    parser.add_argument('--interactive', action='store_true', help='Drop into interactive shell after loading objects (gives `loaded`, `container`, `components`)')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    args = parser.parse_args()

    try:
        loaded = safe_load(args.model)
    except Exception as e:
        print(f"ERROR: could not load model: {e}")
        sys.exit(2)

    print("\n=== Model summary ===")
    summary = summarize(loaded)
    pretty_print(summary)
    if args.verbose:
        print("\nFull loaded object type:", type(loaded).__name__)
        if isinstance(loaded, dict):
            print("Top-level keys:", list(loaded.keys()))

    # find model container and metadata
    model_container = None
    feature_names = None
    classes = None
    accuracy = None
    if isinstance(loaded, dict):
        model_container = loaded.get('model') or loaded.get('pipeline') or loaded.get('estimator') or loaded
        feature_names = loaded.get('feature_names') or loaded.get('features') or None
        classes = loaded.get('classes') or loaded.get('labels') or None
        accuracy = loaded.get('accuracy') or loaded.get('acc') or None
    else:
        model_container = loaded

    print("\nModel container type:", type(model_container).__name__)
    if feature_names is not None:
        print("Feature names (model):", feature_names)
    else:
        print("Feature names: NOT present in model (will use defaults/infer).")
    if classes is not None:
        print("Classes (model):", classes)
    if accuracy is not None:
        print("Reported accuracy:", accuracy)

    # extract components
    imputer, scaler, classifier = extract_components(model_container)
    print("\nExtracted components:")
    print(" - Imputer:", type(imputer).__name__ if imputer is not None else None)
    print(" - Scaler:", type(scaler).__name__ if scaler is not None else None)
    print(" - Classifier:", type(classifier).__name__ if classifier is not None else None)

    # Smoke test
    if args.smoke:
        print("\n=== Running smoke test on synthetic samples ===")
        X = build_synthetic_X(4)
        # try to reorder columns to model's feature_names if possible
        if feature_names and isinstance(feature_names, (list, tuple)):
            missing = [f for f in feature_names if f not in X.columns]
            if not missing:
                X = X[feature_names]
        preds, probs, err = try_predict(model_container, X)
        if err:
            print("Smoke test ERROR:", err)
        else:
            print("Sample inputs (first 3 rows):")
            print(X.head(3).to_string(index=False))
            print("Predictions:", preds.tolist() if preds is not None else None)
            if probs is not None:
                try:
                    print("Top probabilities (first 3 rows):")
                    # show top probability per row
                    pa = np.array(probs)
                    top_prob = pa.max(axis=1)
                    print(np.round(top_prob[:3], 4).tolist())
                except Exception:
                    print("Probabilities (raw):", probs)

    # Test-file prediction
    if args.test_file:
        print(f"\n=== Running predictions on file: {args.test_file} ===")
        try:
            X_inferred, orig_df = infer_X_from_file(args.test_file)
            # reorder columns to feature_names if available
            if feature_names and isinstance(feature_names, (list, tuple)):
                missing = [f for f in feature_names if f not in X_inferred.columns]
                if not missing:
                    X_inferred = X_inferred[feature_names]
            preds, probs, err = try_predict(model_container, X_inferred)
            if err:
                print("Prediction error:", err)
            else:
                orig_df = orig_df.reset_index(drop=True)
                orig_df['Model_Prediction'] = preds
                if probs is not None:
                    try:
                        probs_arr = np.array(probs)
                        top_prob = probs_arr.max(axis=1)
                        orig_df['Model_Top_Prob'] = top_prob
                    except Exception:
                        orig_df['Model_Probs'] = list(map(lambda r: list(map(float, r)) if hasattr(r, '__iter__') else r, probs))
                # write out
                out_path = args.out
                if not out_path:
                    base, ext = os.path.splitext(args.test_file)
                    out_path = base + '.with_predictions.csv'
                orig_df.to_csv(out_path, index=False)
                print("Predictions written to:", out_path)
        except Exception as e:
            print("Failed to run file predictions:", e)
            print(traceback.format_exc())

    # Try export pipeline
    if args.export_pipeline:
        print("\n=== Attempting to export pipeline ===")
        ok, msg = try_export_pipeline(loaded, args.export_pipeline)
        if ok:
            print("SUCCESS:", msg)
        else:
            print("FAILED:", msg)

    # Interactive shell
    if args.interactive:
        local_vars = {
            'loaded': loaded,
            'model_container': model_container,
            'imputer': imputer,
            'scaler': scaler,
            'classifier': classifier,
            'extract_components': extract_components,
            'try_predict': try_predict,
            'build_synthetic_X': build_synthetic_X,
            'infer_X_from_file': infer_X_from_file,
            'DEFAULT_FEATURE_NAMES': DEFAULT_FEATURE_NAMES
        }
        print("\nEntering interactive shell. `loaded`, `model_container`, `classifier`, `imputer`, `scaler` are available.")
        print("Type `exit()` or Ctrl-D to quit interactive shell and finish.")
        try:
            # Use python's built-in interactive console
            import code
            code.interact(local=local_vars)
        except Exception as e:
            print("Interactive shell failed:", e)

    print("\nDone. If you need additional debug prints or a custom check, tell me what to add.")

if __name__ == '__main__':
    main()
