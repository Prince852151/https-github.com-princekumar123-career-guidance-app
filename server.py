#!/usr/bin/env python3
"""
server.py

Flask server wrapper for Career Stream Analyzer models.

Endpoints:
  GET  /health             -> JSON status, model metadata
  POST /predict            -> JSON predict (single or list)
  POST /predict_file       -> file upload (CSV/XLSX) -> returns CSV with predictions
  GET  /download_model     -> download the model joblib file (if allowed)
  POST /retrain            -> protected retrain endpoint (requires RETRAIN_SECRET env var)

Notes:
 - Expects a joblib model file (default: trained_career_model.pkl)
 - Model file may be either:
     a) dict containing keys: 'model' (sklearn Pipeline or dict), 'feature_names', 'classes', 'accuracy'
     b) sklearn Pipeline
     c) plain sklearn estimator
 - Prediction input keys are tolerant (math, mathematics, physics, chem, biology, english, computer, commerce, etc.)
"""

import os
import io
import time
import json
import traceback
from typing import Any, Dict, List, Tuple, Optional

from flask import Flask, request, jsonify, send_file, abort
from werkzeug.utils import secure_filename

import joblib
import numpy as np
import pandas as pd

# Optional: enable CORS if this should be used from browser apps
try:
    from flask_cors import CORS
    CORS_AVAILABLE = True
except Exception:
    CORS_AVAILABLE = False

# sklearn types (for isinstance checks)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator

# ----------------------------
# Configuration (via env)
# ----------------------------
MODEL_PATH = os.environ.get("MODEL_PATH", "trained_career_model.pkl")
ALLOW_MODEL_DOWNLOAD = os.environ.get("ALLOW_MODEL_DOWNLOAD", "false").lower() in ("1", "true", "yes")
RETRAIN_SECRET = os.environ.get("RETRAIN_SECRET", "")  # set to enable retrain
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

# Default features expected (Streamlit app order)
DEFAULT_FEATURE_NAMES = ['Math', 'Physics', 'Chemistry', 'Biology', 'English', 'Computer', 'Commerce']

# Synonyms mapping for input JSON keys
INPUT_SYNONYMS = {
    'math': ['math', 'mathematics', 'maths'],
    'physics': ['physics', 'phy'],
    'chemistry': ['chemistry', 'chem'],
    'biology': ['biology', 'bio'],
    'english': ['english', 'eng'],
    'computer': ['computer', 'comp', 'cs', 'computer science'],
    'commerce': ['commerce', 'accounts', 'accountancy', 'business', 'business studies', 'economics', 'eco']
}

# ---------------------------------
# Flask app + utilities
# ---------------------------------
app = Flask(__name__)
if CORS_AVAILABLE:
    CORS(app)

_model_container: Optional[Any] = None
_model_info: Dict[str, Any] = {}
_model_loaded_at: Optional[float] = None


def normalize_key(k: str) -> str:
    return str(k).strip().lower().replace(' ', '').replace('_', '')


def detect_input_columns(columns: List[str]) -> Dict[str, str]:
    """
    Map canonical feature keys to actual column names in a DataFrame or JSON dict keys.
    Returns a dict: canonical_key -> column/key name found.
    """
    col_map = {}
    normalized = {normalize_key(c): c for c in columns}
    for canon, syns in INPUT_SYNONYMS.items():
        for s in syns:
            ns = normalize_key(s)
            # find a column whose normalized name contains the synonym OR vice versa
            for ncol, orig in normalized.items():
                if ns in ncol or ncol in ns:
                    col_map[canon] = orig
                    break
            if canon in col_map:
                break
    return col_map


def load_joblib_model(path: str) -> Tuple[Any, Dict]:
    """
    Load joblib file and return (model_container, metadata_dict).
    Metadata dict may contain feature_names, classes, accuracy if available.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    loaded = joblib.load(path)
    meta = {}
    model_container = loaded
    # if saved as dict-of-info (as our training scripts do)
    if isinstance(loaded, dict):
        # prefer the nested 'model' if present
        model_container = loaded.get('model') or loaded.get('pipeline') or loaded.get('estimator') or loaded
        meta['feature_names'] = loaded.get('feature_names') or loaded.get('features') or None
        meta['classes'] = loaded.get('classes') or loaded.get('labels') or None
        meta['accuracy'] = loaded.get('accuracy') or loaded.get('acc') or None
    else:
        meta['feature_names'] = None
        meta['classes'] = None
        meta['accuracy'] = None
    return model_container, meta


def extract_components(container: Any) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
    """
    Attempt to extract imputer, scaler, classifier from a Pipeline, plain estimator, or dict-of-components.
    Returns (imputer, scaler, classifier)
    """
    imputer = None
    scaler = None
    classifier = None

    # dict-style container: try common keys
    if isinstance(container, dict):
        # top-level keys
        imputer = container.get('imputer') or container.get('imputer_') or container.get('impute')
        scaler = container.get('scaler') or container.get('scaler_') or container.get('scale')
        classifier = container.get('classifier') or container.get('estimator') or container.get('model')
        # nested model
        nested = container.get('model')
        if nested and nested is not container:
            # if nested is pipeline or estimator, we'll handle below
            if isinstance(nested, Pipeline) or isinstance(nested, BaseEstimator):
                classifier = nested
    # Pipeline instance
    if isinstance(container, Pipeline):
        for name, step in container.steps:
            step_name = step.__class__.__name__.lower()
            if 'imput' in step_name or isinstance(step, SimpleImputer):
                imputer = step
            elif 'scal' in step_name or isinstance(step, StandardScaler):
                scaler = step
            else:
                # treat non-transformer as classifier candidate (the last such step)
                classifier = step
    # plain estimator
    if isinstance(container, BaseEstimator) and classifier is None:
        classifier = container

    return imputer, scaler, classifier


def model_predict(container: Any, X: pd.DataFrame) -> Tuple[List[Any], Optional[List[List[float]]]]:
    """
    Predict using the model container. Returns (preds_list, probs_list_or_None)
    """
    if isinstance(container, Pipeline) or isinstance(container, BaseEstimator):
        # direct predict
        try:
            preds = container.predict(X)
        except Exception:
            preds = container.predict(X.values)
        probs = None
        if hasattr(container, 'predict_proba'):
            try:
                probs = container.predict_proba(X)
            except Exception:
                probs = None
        return preds.tolist(), (probs.tolist() if probs is not None else None)
    else:
        # try components
        imputer, scaler, classifier = extract_components(container)
        X_proc = X.copy()
        if imputer is not None:
            try:
                X_proc = pd.DataFrame(imputer.transform(X_proc), columns=X_proc.columns)
            except Exception:
                # imputer might not be fitted or require array input
                X_proc = pd.DataFrame(imputer.transform(X_proc.values), columns=X_proc.columns)
        if scaler is not None:
            try:
                X_proc = pd.DataFrame(scaler.transform(X_proc), columns=X_proc.columns)
            except Exception:
                X_proc = pd.DataFrame(scaler.transform(X_proc.values), columns=X_proc.columns)
        if classifier is None:
            raise RuntimeError("No classifier available in model container.")
        preds = classifier.predict(X_proc)
        probs = None
        if hasattr(classifier, 'predict_proba'):
            try:
                probs = classifier.predict_proba(X_proc)
            except Exception:
                probs = None
        return preds.tolist(), (probs.tolist() if probs is not None else None)


def build_feature_frame_from_json(payload: List[Dict]) -> pd.DataFrame:
    """
    Convert input JSON (list of dicts) into DataFrame with DEFAULT_FEATURE_NAMES order.
    Missing values will be np.nan.
    """
    rows = []
    # find keys present in first dict to attempt mapping
    if not payload:
        return pd.DataFrame(columns=DEFAULT_FEATURE_NAMES)
    keys = list({k for d in payload for k in d.keys()})
    col_map = detect_input_columns(keys)
    for d in payload:
        row = {}
        for feature in DEFAULT_FEATURE_NAMES:
            # try mapped key
            mapped_key = col_map.get(feature.lower())
            val = None
            if mapped_key is not None and mapped_key in d:
                val = d.get(mapped_key)
            else:
                # also try direct canonical keys
                # check synonyms
                found = None
                for syn in INPUT_SYNONYMS.get(feature.lower(), []):
                    if syn in d:
                        found = d[syn]
                        break
                val = found if found is not None else d.get(feature)
            if val is None:
                row[feature] = np.nan
            else:
                try:
                    row[feature] = float(val)
                except Exception:
                    # try to strip percent sign
                    try:
                        row[feature] = float(str(val).strip().rstrip('%'))
                    except Exception:
                        row[feature] = np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=DEFAULT_FEATURE_NAMES)


def build_feature_frame_from_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map a DataFrame's columns into DEFAULT_FEATURE_NAMES order, using synonyms detection.
    """
    col_map = detect_input_columns(df.columns.tolist())
    rows = []
    for _, r in df.iterrows():
        row = {}
        for feature in DEFAULT_FEATURE_NAMES:
            mk = col_map.get(feature.lower())
            if mk and mk in df.columns:
                try:
                    row[feature] = float(r[mk])
                except Exception:
                    row[feature] = np.nan
            else:
                # fallback: check if direct column exists
                if feature in df.columns:
                    try:
                        row[feature] = float(r[feature])
                    except Exception:
                        row[feature] = np.nan
                else:
                    row[feature] = np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=DEFAULT_FEATURE_NAMES)


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ----------------------------
# Load model at startup
# ----------------------------
def load_model_on_start():
    global _model_container, _model_info, _model_loaded_at
    try:
        model_container, meta = load_joblib_model(MODEL_PATH)
        _model_container = model_container
        _model_info = meta or {}
        _model_loaded_at = time.time()
    except Exception as e:
        _model_container = None
        _model_info = {'load_error': str(e)}
        _model_loaded_at = None


# load at import
load_model_on_start()

# ----------------------------
# Flask endpoints
# ----------------------------
@app.route("/health", methods=["GET"])
def health():
    """
    Return model health and metadata.
    """
    ok = _model_container is not None
    response = {
        'ok': ok,
        'model_path': MODEL_PATH,
        'model_loaded_at': _model_loaded_at,
        'meta': _model_info
    }
    if not ok:
        response['error'] = _model_info.get('load_error', 'Model not loaded')
    return jsonify(response), (200 if ok else 503)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict endpoint.
    Accepts JSON body either:
     - single dict with marks e.g. {"math": 85, "physics": 78, ...}
     - list of such dicts for batch
    Returns JSON: list of {input:..., prediction:..., confidence:...}
    """
    if _model_container is None:
        return jsonify({'error': 'Model not loaded on server', 'model_path': MODEL_PATH}), 503

    try:
        payload = request.get_json(force=True)
    except Exception:
        return jsonify({'error': 'Invalid JSON body'}), 400

    if payload is None:
        return jsonify({'error': 'Empty body'}), 400

    # normalize to list
    items = payload if isinstance(payload, list) else [payload]
    X = build_feature_frame_from_json(items)

    # If model meta provides feature_names, try to reorder
    fnames = _model_info.get('feature_names')
    if fnames and all(f in X.columns for f in fnames):
        Xr = X[fnames]
    else:
        Xr = X

    # If model expects specific features length and we don't have them filled, fill NaNs with 50
    # (safer than erroring out)
    Xr = Xr.fillna(50.0)

    try:
        preds, probs = model_predict(_model_container, Xr)
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}', 'trace': traceback.format_exc()}), 500

    results = []
    for i, inp in enumerate(items):
        r = {'input': inp, 'prediction': preds[i] if i < len(preds) else None}
        if probs is not None and i < len(probs):
            # attempt to give top probability
            try:
                prob_row = probs[i]
                top_idx = int(np.argmax(prob_row))
                top_prob = float(np.max(prob_row))
                r['confidence'] = top_prob
                # if model_info classes present, include predicted class probabilities mapping
                classes = _model_info.get('classes')
                if classes and len(classes) == len(prob_row):
                    r['probabilities'] = {str(classes[j]): float(prob_row[j]) for j in range(len(classes))}
                else:
                    r['probabilities'] = [float(x) for x in prob_row]
            except Exception:
                r['probabilities'] = probs[i]
        results.append(r)

    return jsonify({'results': results}), 200


@app.route("/predict_file", methods=["POST"])
def predict_file():
    """
    Upload a CSV/XLSX file with student rows and return a CSV with appended predictions.
    Accepts form-data file field named 'file'.
    """
    if _model_container is None:
        return jsonify({'error': 'Model not loaded on server'}), 503

    if 'file' not in request.files:
        return jsonify({'error': "Missing 'file' field (multipart/form-data)"}), 400

    file = request.files['file']
    filename = secure_filename(file.filename)
    if filename == '':
        return jsonify({'error': 'Empty filename'}), 400
    if not allowed_file(filename):
        return jsonify({'error': f'Unsupported file extension: {filename}'}), 400

    try:
        ext = filename.rsplit('.', 1)[1].lower()
        if ext == 'csv':
            df = pd.read_csv(file)
        else:
            # xlsx/xls
            df = pd.read_excel(file, engine='openpyxl')
    except Exception as e:
        return jsonify({'error': f'Failed to read file: {e}', 'trace': traceback.format_exc()}), 400

    X = build_feature_frame_from_df(df)
    # reorder if meta present
    fnames = _model_info.get('feature_names')
    if fnames and all(f in X.columns for f in fnames):
        Xr = X[fnames]
    else:
        Xr = X

    Xr = Xr.fillna(50.0)

    try:
        preds, probs = model_predict(_model_container, Xr)
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {e}', 'trace': traceback.format_exc()}), 500

    out_df = df.copy().reset_index(drop=True)
    out_df['Model_Prediction'] = preds
    if probs is not None:
        try:
            proba_arr = np.array(probs)
            # attach top prob and optionally top class
            out_df['Model_Top_Prob'] = proba_arr.max(axis=1)
        except Exception:
            out_df['Model_Probs'] = [json.dumps(list(map(float, p))) if p is not None else None for p in probs]

    # return CSV as attachment (in-memory)
    buf = io.BytesIO()
    out_df.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(buf, mimetype='text/csv', as_attachment=True, download_name=f'predictions_{int(time.time())}.csv')


@app.route("/download_model", methods=["GET"])
def download_model():
    """
    Download the raw model file. Controlled by ALLOW_MODEL_DOWNLOAD.
    """
    if not ALLOW_MODEL_DOWNLOAD:
        return jsonify({'error': 'Model download not allowed by server configuration.'}), 403
    if not os.path.exists(MODEL_PATH):
        return jsonify({'error': 'Model file not found.'}), 404
    return send_file(MODEL_PATH, as_attachment=True, download_name=os.path.basename(MODEL_PATH))


@app.route("/retrain", methods=["POST"])
def retrain():
    """
    Optional retrain endpoint. Requires RETRAIN_SECRET env var to be set and matched in header 'X-Retrain-Secret'.
    Accepts a labeled CSV/XLSX file in 'file' field and optional JSON params:
      - label_col (default 'Career')
      - test_size (float 0-1)
    WARNING: This will run training on the server and overwrite the model files if successful.
    """
    # secret check
    if not RETRAIN_SECRET:
        return jsonify({'error': 'Retrain endpoint disabled on this server.'}), 403
    header_secret = request.headers.get('X-Retrain-Secret', '')
    if header_secret != RETRAIN_SECRET:
        return jsonify({'error': 'Invalid retrain secret.'}), 403

    if 'file' not in request.files:
        return jsonify({'error': "Missing 'file' field (multipart/form-data)"}), 400
    file = request.files['file']
    filename = secure_filename(file.filename)
    if filename == '':
        return jsonify({'error': 'Empty filename'}), 400
    if not allowed_file(filename):
        return jsonify({'error': f'Unsupported file extension: {filename}'}), 400

    label_col = request.form.get('label_col', 'Career')
    try:
        ext = filename.rsplit('.', 1)[1].lower()
        if ext == 'csv':
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file, engine='openpyxl')
    except Exception as e:
        return jsonify({'error': f'Failed to read file: {e}'}), 400

    # simple training procedure (same as make_dummy_model/train script)
    try:
        # build X, y using the same mapping logic as training script expects
        # attempt to detect features in uploaded df (we only keep default features)
        col_map = detect_input_columns(df.columns.tolist())
        rows = []
        y = []
        for _, r in df.iterrows():
            row = []
            for feature in DEFAULT_FEATURE_NAMES:
                mapped = col_map.get(feature.lower())
                if mapped and mapped in df.columns:
                    try:
                        val = float(r[mapped])
                    except Exception:
                        val = np.nan
                else:
                    val = np.nan
                row.append(val)
            rows.append(row)
            # label
            if label_col in r:
                y.append(str(r[label_col]))
            else:
                y.append(None)
        X = pd.DataFrame(rows, columns=DEFAULT_FEATURE_NAMES)
        y_series = pd.Series(y)
        # drop rows without label
        mask = y_series.notna()
        if mask.sum() < 5:
            return jsonify({'error': f'Not enough labeled rows for training ({mask.sum()} found).'}), 400
        X = X[mask].copy()
        y_series = y_series[mask].copy()

        # do training using sklearn (simple pipeline)
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.model_selection import train_test_split

        imputer = SimpleImputer(strategy='median')
        scaler = StandardScaler()
        clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        pipeline = Pipeline([('imputer', imputer), ('scaler', scaler), ('clf', clf)])

        le = LabelEncoder()
        y_enc = le.fit_transform(y_series)

        X_imputed = X.fillna(X.median()).astype(float)
        X_train, X_test, y_train, y_test = train_test_split(X_imputed, y_enc, test_size=0.2, random_state=42, stratify=y_enc if len(set(y_enc))>1 else None)

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        from sklearn.metrics import accuracy_score
        acc = float(accuracy_score(y_test, y_pred))

        # build model-info dict and save (overwrite)
        model_info = {
            'model': pipeline,
            'components': {
                'imputer': pipeline.named_steps.get('imputer'),
                'scaler': pipeline.named_steps.get('scaler'),
                'classifier': pipeline.named_steps.get('clf')
            },
            'feature_names': DEFAULT_FEATURE_NAMES,
            'classes': list(le.classes_),
            'accuracy': acc
        }
        # save
        joblib.dump(model_info, MODEL_PATH)
        # also write backup
        backup = os.environ.get('MODEL_BACKUP_PATH', 'career_model_complete.pkl')
        joblib.dump(model_info, backup)

        # reload server model
        load_model_on_start()

        return jsonify({'ok': True, 'accuracy': acc, 'classes': list(le.classes_), 'saved_to': MODEL_PATH, 'backup': backup}), 200
    except Exception as e:
        return jsonify({'error': f'Retrain failed: {e}', 'trace': traceback.format_exc()}), 500


# Basic root
@app.route("/", methods=["GET"])
def index():
    return jsonify({
        'service': 'Career Stream Analyzer - Model Server',
        'version': '1.0',
        'endpoints': ['/health', '/predict', '/predict_file', '/download_model (if enabled)', '/retrain (if enabled)']
    })


# Run with "flask run" or via gunicorn
if __name__ == "__main__":
    # debug-friendly run
    host = os.environ.get("FLASK_HOST", "0.0.0.0")
    port = int(os.environ.get("FLASK_PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    app.run(host=host, port=port, debug=debug)
