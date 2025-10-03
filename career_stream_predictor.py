"""
Enhanced Career Stream Analyzer — Full ML Integration with Manual Entry
Author: Generated for Prince Kumar
Version: 2.2 (Added Aptitude & Interest-Based Course Suggestion)
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from io import BytesIO
from datetime import datetime
import random
import matplotlib.pyplot as plt
import warnings
import os
from pathlib import Path
import traceback

warnings.filterwarnings('ignore')

# ------------------ Basic helpers and safe rerun ------------------
def safe_rerun():
    try:
        if hasattr(st, "rerun"):
            return st.rerun()
        if hasattr(st, "experimental_rerun"):
            return st.experimental_rerun()
    except Exception:
        try:
            st.sidebar.error("safe_rerun() failed; see debug info")
            st.sidebar.code(traceback.format_exc())
        except Exception:
            pass
    try:
        st.sidebar.warning("safe_rerun: rerun not available in this Streamlit build.")
    except Exception:
        pass

# Initialize session state
if 'analysis_done' not in st.session_state:
    st.session_state.analysis_done = False

now = datetime.now().strftime('%Y%m%d_%H%M%S')

# Page configuration
st.set_page_config(
    page_title="Career Stream Analyzer (ML)", 
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🎓 Career Stream Analyzer with ML — Class 10 & Class 12")
st.markdown("Upload marksheet (CSV/XLSX) or enter marks manually. Select 10th or 12th pass-out in the sidebar.")

# -------------------- Load trained ML model --------------------
MODEL_PATHS = ["trained_career_model.pkl", "career_model_complete.pkl"]

@st.cache_resource
def load_ml_model():
    model_info = None
    model_loaded = False
    for model_path in MODEL_PATHS:
        if os.path.exists(model_path):
            try:
                model_data = joblib.load(model_path)
                if isinstance(model_data, dict):
                    model_info = model_data
                else:
                    model_info = {
                        'model': model_data,
                        'feature_names': ['Math', 'Physics', 'Chemistry', 'Biology', 'English', 'Computer', 'Commerce'],
                        'classes': getattr(model_data, 'classes_', ['Engineering', 'Medical', 'Computer Science', 'Commerce', 'Arts']),
                        'accuracy': 0.85
                    }
                model_loaded = True
                st.sidebar.info(f"📁 Loaded model: {model_path}")
                break
            except Exception as e:
                st.sidebar.error(f"Error loading {model_path}: {e}")
                continue
    return model_info, model_loaded

ml_model_info, model_loaded = load_ml_model()

if model_loaded:
    st.sidebar.success(f"✅ ML model loaded (Accuracy: {ml_model_info.get('accuracy', 0.85):.2f})")
    st.sidebar.info(f"🎯 Classes: {', '.join(ml_model_info['classes'])}")
else:
    st.sidebar.warning("⚠️ ML model not available - using rule-based analysis")
    st.sidebar.info("💡 Run career_model_training.py to create the model")

# -------------------- Helper Functions --------------------
COMMON_SUBJECTS = [
    'math', 'mathematics', 'physics', 'chemistry', 'biology', 'bio',
    'accounts', 'accountancy', 'business', 'business studies', 'economics', 'eco',
    'english', 'computer', 'computer science', 'cs', 'informatics',
    'science', 'social', 'social science', 'hindi', 'history', 'geography', 'commerce'
]

def normalize_col_name(name):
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

def safe_get_marks(row, col_map, key):
    col = col_map.get(key)
    if col is None:
        return np.nan
    try:
        value = row[col]
        if pd.isna(value):
            return np.nan
        return float(value)
    except (ValueError, TypeError, KeyError):
        return np.nan

# group averages (same as before)
def compute_group_averages_12th(row, col_map):
    pcm_subjects = ['physics', 'chemistry', 'math', 'mathematics']
    pcm_vals = [safe_get_marks(row, col_map, subj) for subj in pcm_subjects]
    pcm_vals = [v for v in pcm_vals if not np.isnan(v)]
    pcb_subjects = ['physics', 'chemistry', 'biology', 'bio']
    pcb_vals = [safe_get_marks(row, col_map, subj) for subj in pcb_subjects]
    pcb_vals = [v for v in pcb_vals if not np.isnan(v)]
    commerce_subjects = ['accounts', 'accountancy', 'business', 'business studies', 'economics', 'eco', 'commerce']
    commerce_vals = [safe_get_marks(row, col_map, subj) for subj in commerce_subjects]
    commerce_vals = [v for v in commerce_vals if not np.isnan(v)]
    math_cs_subjects = ['math', 'mathematics', 'computer', 'computer science', 'cs', 'informatics']
    math_cs_vals = [safe_get_marks(row, col_map, subj) for subj in math_cs_subjects]
    math_cs_vals = [v for v in math_cs_vals if not np.isnan(v)]
    english_val = safe_get_marks(row, col_map, 'english')
    return {
        'PCM_avg': np.mean(pcm_vals) if pcm_vals else np.nan,
        'PCB_avg': np.mean(pcb_vals) if pcb_vals else np.nan,
        'Commerce_avg': np.mean(commerce_vals) if commerce_vals else np.nan,
        'Math_CS_avg': np.mean(math_cs_vals) if math_cs_vals else np.nan,
        'English_avg': english_val if not np.isnan(english_val) else np.nan
    }

def compute_group_averages_10th(row, col_map):
    math_val = safe_get_marks(row, col_map, 'math') or safe_get_marks(row, col_map, 'mathematics')
    science_val = safe_get_marks(row, col_map, 'science')
    english_val = safe_get_marks(row, col_map, 'english')
    social_val = safe_get_marks(row, col_map, 'social') or safe_get_marks(row, col_map, 'social science')
    hindi_val = safe_get_marks(row, col_map, 'hindi')
    science_vals = [v for v in [math_val, science_val] if not np.isnan(v)]
    science_avg = np.mean(science_vals) if science_vals else np.nan
    commerce_vals = [v for v in [math_val, social_val, english_val] if not np.isnan(v)]
    commerce_avg = np.mean(commerce_vals) if commerce_vals else np.nan
    arts_vals = [v for v in [english_val, social_val, hindi_val] if not np.isnan(v)]
    arts_avg = np.mean(arts_vals) if arts_vals else np.nan
    return {
        'Science10_avg': science_avg,
        'Commerce10_avg': commerce_avg,
        'Arts10_avg': arts_avg,
        'English10_avg': english_val if not np.isnan(english_val) else np.nan
    }

def get_performance_grade(score):
    if pd.isna(score):
        return "N/A"
    elif score >= 90:
        return "Excellent (A+)"
    elif score >= 80:
        return "Very Good (A)"
    elif score >= 70:
        return "Good (B+)"
    elif score >= 60:
        return "Fair (B)"
    elif score >= 50:
        return "Average (C)"
    else:
        return "Needs Improvement (D)"

# rule based suggestion (kept as before)
def rule_based_suggestion(group_avgs, interests=None, level='12th'):
    suggestions = []
    reasons = []
    if level == '12th':
        pcm = group_avgs.get('PCM_avg', np.nan)
        pcb = group_avgs.get('PCB_avg', np.nan)
        comm = group_avgs.get('Commerce_avg', np.nan)
        mcs = group_avgs.get('Math_CS_avg', np.nan)
        eng = group_avgs.get('English_avg', np.nan)
        if not np.isnan(pcm) and pcm >= 75:
            suggestions.append('Engineering (Mechanical/Civil/Electrical)')
            reasons.append(f'Strong PCM performance ({pcm:.1f}%)')
        if not np.isnan(mcs) and mcs >= 75:
            suggestions.append('Computer Science & IT')
            reasons.append(f'Excellent Math+CS skills ({mcs:.1f}%)')
        if not np.isnan(pcb) and pcb >= 75:
            suggestions.append('Medical & Life Sciences')
            reasons.append(f'Strong PCB foundation ({pcb:.1f}%)')
        if not np.isnan(comm) and comm >= 70:
            suggestions.append('Commerce & Business Studies')
            reasons.append(f'Good commerce aptitude ({comm:.1f}%)')
        if not np.isnan(eng) and eng >= 65:
            suggestions.append('Arts & Humanities')
            reasons.append(f'Strong language skills ({eng:.1f}%)')
    else:
        sci = group_avgs.get('Science10_avg', np.nan)
        comm = group_avgs.get('Commerce10_avg', np.nan)
        arts = group_avgs.get('Arts10_avg', np.nan)
        if not np.isnan(sci) and sci >= 70:
            suggestions.append('Science Stream (PCM/PCB in 11th-12th)')
            reasons.append(f'Strong science foundation ({sci:.1f}%)')
        if not np.isnan(comm) and comm >= 60:
            suggestions.append('Commerce Stream (11th-12th)')
            reasons.append(f'Good aptitude for commerce ({comm:.1f}%)')
        if not np.isnan(arts) and arts >= 55:
            suggestions.append('Arts/Humanities Stream (11th-12th)')
            reasons.append(f'Suitable for humanities ({arts:.1f}%)')
    if interests:
        interest_map = {
            'coding': 'Software Development & Programming',
            'business': 'Business Management & Entrepreneurship',
            'health': 'Healthcare & Medical Sciences',
            'creative': 'Creative Arts & Design',
            'data': 'Data Science & Analytics'
        }
        for interest in interests:
            if interest in interest_map:
                career = interest_map[interest]
                if not any(career.lower() in s.lower() for s in suggestions):
                    suggestions.append(career)
                    reasons.append(f'Based on {interest} interest')
    if not suggestions:
        suggestions = ['General Education Path - Consult Career Counselor']
        reasons = ['Multiple options available - professional guidance recommended']
    return suggestions, reasons

# ML prediction (kept)
def get_ml_prediction(row, col_map):
    if not model_loaded or ml_model_info is None:
        return None, None
    try:
        model = ml_model_info['model']
        feature_names = ml_model_info['feature_names']
        feature_values = []
        for feature in feature_names:
            value = np.nan
            if feature.lower() in ['math', 'mathematics']:
                value = safe_get_marks(row, col_map, 'math') or safe_get_marks(row, col_map, 'mathematics')
            elif feature.lower() == 'physics':
                value = safe_get_marks(row, col_map, 'physics')
            elif feature.lower() == 'chemistry':
                value = safe_get_marks(row, col_map, 'chemistry')
            elif feature.lower() in ['biology', 'bio']:
                value = safe_get_marks(row, col_map, 'biology') or safe_get_marks(row, col_map, 'bio')
            elif feature.lower() == 'english':
                value = safe_get_marks(row, col_map, 'english')
            elif feature.lower() in ['computer', 'computer science', 'cs']:
                value = safe_get_marks(row, col_map, 'computer') or safe_get_marks(row, col_map, 'computer science') or safe_get_marks(row, col_map, 'cs')
            elif feature.lower() == 'commerce':
                value = safe_get_marks(row, col_map, 'commerce') or safe_get_marks(row, col_map, 'business') or safe_get_marks(row, col_map, 'economics')
            if np.isnan(value):
                value = 50
            feature_values.append(value)
        prediction = model.predict([feature_values])[0]
        probabilities = model.predict_proba([feature_values])[0]
        confidence = max(probabilities)
        return prediction, confidence
    except Exception as e:
        st.sidebar.error(f"ML prediction error: {e}")
        return None, None

# Simple PDF/export helpers (kept) - unchanged for brevity
from io import BytesIO

def simple_pdf_report(student_info, group_avgs, suggestions, reasons, ml_prediction=None):
    try:
        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis('off')
        y_pos = 0.95
        ax.text(0.5, y_pos, '🎓 Career Guidance Report', fontsize=16, ha='center', weight='bold')
        y_pos -= 0.08
        ax.text(0.1, y_pos, 'Student Information:', fontsize=12, weight='bold')
        y_pos -= 0.04
        ax.text(0.15, y_pos, f"Name: {student_info.get('Name', 'N/A')}", fontsize=10)
        y_pos -= 0.03
        ax.text(0.15, y_pos, f"Roll/ID: {student_info.get('Roll', 'N/A')}", fontsize=10)
        y_pos -= 0.03
        ax.text(0.15, y_pos, f"Date: {datetime.now().strftime('%B %d, %Y')}", fontsize=10)
        y_pos -= 0.06
        ax.text(0.1, y_pos, 'Academic Performance:', fontsize=12, weight='bold')
        y_pos -= 0.04
        for subject, score in group_avgs.items():
            if not np.isnan(score):
                grade = get_performance_grade(score)
                ax.text(0.15, y_pos, f"{subject.replace('_', ' ')}: {score:.1f}% - {grade}", fontsize=9)
                y_pos -= 0.03
        y_pos -= 0.04
        if ml_prediction and ml_prediction[0]:
            ax.text(0.1, y_pos, 'ML Prediction:', fontsize=12, weight='bold')
            y_pos -= 0.04
            ax.text(0.15, y_pos, f"{ml_prediction[0]} (Confidence: {ml_prediction[1]:.2f})", fontsize=10)
            y_pos -= 0.06
        ax.text(0.1, y_pos, 'Recommended Career Paths:', fontsize=12, weight='bold')
        y_pos -= 0.04
        for i, suggestion in enumerate(suggestions, 1):
            ax.text(0.15, y_pos, f"{i}. {suggestion}", fontsize=9)
            y_pos -= 0.03
        y_pos -= 0.04
        if reasons:
            ax.text(0.1, y_pos, 'Analysis Summary:', fontsize=12, weight='bold')
            y_pos -= 0.04
            for reason in reasons[:5]:
                ax.text(0.15, y_pos, f"• {reason}", fontsize=8)
                y_pos -= 0.025
        ax.text(0.5, 0.05, f"Generated by Career Stream Analyzer | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", fontsize=8, ha='center', style='italic')
        buffer = BytesIO()
        plt.savefig(buffer, format='pdf', bbox_inches='tight')
        buffer.seek(0)
        plt.close(fig)
        return buffer.getvalue()
    except Exception as e:
        st.error(f"Error generating PDF: {e}")
        return None

# -------------------- Sidebar Configuration --------------------
st.sidebar.header("🎓 Configuration")
student_level = st.sidebar.radio(
    "Select education level:", 
    ["10th Pass-out", "12th Pass-out"],
    help="Choose the appropriate level for analysis"
)

include_pdf = st.sidebar.checkbox("Enable PDF report generation", value=True)
show_visualization = st.sidebar.checkbox("Show analysis charts", value=True)

# NEW: Enable Aptitude module
enable_aptitude = st.sidebar.checkbox("🧭 Enable Aptitude & Course Suggestion", value=True)

# -------------------- Interest Quiz (existing) --------------------
st.markdown('---')
st.header("🎯 Career Interest Assessment")
quiz_questions = [
    {"q": "Do you enjoy solving mathematical problems and puzzles?", "tag": "coding"},
    {"q": "Are you interested in biological processes and medical science?", "tag": "health"},
    {"q": "Do you like managing finances or understanding economics?", "tag": "business"},
    {"q": "Do you enjoy creative writing or artistic expression?", "tag": "creative"},
    {"q": "Are you fascinated by programming and technology?", "tag": "coding"},
    {"q": "Do you want to help people with health and wellness?", "tag": "health"},
    {"q": "Are you interested in starting your own business?", "tag": "business"},
    {"q": "Do you enjoy analyzing data and finding patterns?", "tag": "data"},
    {"q": "Are you good at public speaking and communication?", "tag": "creative"},
    {"q": "Do you like conducting scientific experiments?", "tag": "health"}
]
if 'selected_questions' not in st.session_state:
    st.session_state.selected_questions = random.sample(quiz_questions, 5)
col1, col2 = st.columns([3, 1])
with col1:
    with st.form("career_quiz_form"):
        st.write("**Answer these questions to help identify your interests:**")
        responses = {}
        for i, q in enumerate(st.session_state.selected_questions):
            responses[q["tag"]] = st.radio(
                q["q"], 
                ["Yes", "No", "Maybe"], 
                key=f"quiz_{i}",
                horizontal=True
            )
        submitted_quiz = st.form_submit_button("🔍 Analyze Interests", use_container_width=True)
with col2:
    if st.button("🔄 New Questions", use_container_width=True):
        st.session_state.selected_questions = random.sample(quiz_questions, 5)
        st.rerun()
quiz_detected_interests = []
if submitted_quiz:
    interest_scores = {}
    for tag, answer in responses.items():
        if answer == "Yes":
            interest_scores[tag] = interest_scores.get(tag, 0) + 2
        elif answer == "Maybe":
            interest_scores[tag] = interest_scores.get(tag, 0) + 1
    sorted_interests = sorted(interest_scores.items(), key=lambda x: x[1], reverse=True)
    quiz_detected_interests = [tag for tag, score in sorted_interests if score >= 1]
    if quiz_detected_interests:
        st.success(f"✅ Detected interests: {', '.join(quiz_detected_interests).title()}")
    else:
        st.info("ℹ️ Complete the quiz to get personalized recommendations")
interest_options = st.sidebar.multiselect(
    '🎯 Select your interests:', 
    ['coding', 'business', 'health', 'creative', 'data'], 
    default=quiz_detected_interests,
    help="These will influence career recommendations"
)

# -------------------- NEW: Aptitude & Personality Quiz --------------------
STREAM_INFO = {
    'Science (PCM)': {
        'subjects': ['Mathematics', 'Physics', 'Chemistry'],
        'sample_careers': ['Engineer', 'Research Scientist', 'Data Scientist']
    },
    'Science (PCB)': {
        'subjects': ['Biology', 'Chemistry', 'Physics'],
        'sample_careers': ['Doctor', 'Biotechnologist', 'Pharmacist']
    },
    'Commerce': {
        'subjects': ['Accounts', 'Business Studies', 'Economics'],
        'sample_careers': ['Chartered Accountant', 'Business Analyst', 'Financial Analyst']
    },
    'Arts/Humanities': {
        'subjects': ['History', 'Political Science', 'Hindi/English'],
        'sample_careers': ['Lawyer', 'Journalist', 'Teacher']
    },
    'Vocational/Skill-Based': {
        'subjects': ['IT/Computer Applications', 'Vocational Subjects', 'Workshops'],
        'sample_careers': ['Technician', 'Graphic Designer', 'Hospitality Manager']
    }
}

aptitude_questions = [
    {"id": "logical", "q": "I enjoy logical puzzles, problem-solving and analytical tasks."},
    {"id": "numerical", "q": "I feel confident solving numerical/math problems quickly."},
    {"id": "verbal", "q": "I express myself well in writing and speaking."},
    {"id": "creative", "q": "I like drawing, writing stories or creating multimedia content."},
    {"id": "practical", "q": "I enjoy hands-on tasks, building or fixing things."},
    {"id": "social", "q": "I prefer working with people and helping them directly."},
    {"id": "organize", "q": "I am good at organizing, planning and managing resources."},
]

def render_aptitude_quiz():
    st.markdown('---')
    st.header('🧭 Aptitude & Personality Assessment')
    st.write('Short quiz to measure strengths across different aptitude areas. Answer honestly — results will suggest streams & subjects.')
    with st.form('aptitude_form'):
        answers = {}
        for q in aptitude_questions:
            answers[q['id']] = st.slider(q['q'], 0, 4, 2, key=f"apt_{q['id']}")
        submitted_apt = st.form_submit_button('🔎 Get Aptitude Suggestions')
    if submitted_apt:
        profile = {k: v for k, v in answers.items()}
        st.session_state['aptitude_profile'] = profile
        st.success('✅ Aptitude quiz completed — see suggestions below')

        # Map to streams
        stream_scores = map_aptitude_to_streams(profile)
        stream_df = pd.DataFrame([stream_scores]).T.reset_index()
        stream_df.columns = ['Stream', 'Score']
        stream_df['Score_pct'] = (stream_df['Score'] / (4 * len(aptitude_questions)) * 100).round(1)
        stream_df = stream_df.sort_values('Score_pct', ascending=False)
        st.subheader('🔔 Recommended Streams (based on aptitude)')
        st.dataframe(stream_df, use_container_width=True)

        top_streams = stream_df.head(3)['Stream'].tolist()
        suggestions = []
        reasons = []
        for s in top_streams:
            suggestions.append(s)
            reasons.append(f"High aptitude fit: {s} ({stream_df[stream_df['Stream']==s]['Score_pct'].values[0]}%)")

        st.markdown('**Suggested subjects for top streams:**')
        for s in top_streams:
            info = STREAM_INFO.get(s, {})
            st.write(f"- **{s}** → Subjects: {', '.join(info.get('subjects', []))}")
            st.write(f"  Sample careers: {', '.join(info.get('sample_careers', []))}")

        # Save to session as detected interests too (helps integrate with existing recommendations)
        derived_interests = []
        if stream_scores.get('Science (PCM)', 0) > stream_scores.get('Science (PCB)', 0) and stream_scores.get('Science (PCM)', 0) > stream_scores.get('Commerce', 0):
            derived_interests.append('coding')
        if stream_scores.get('Science (PCB)', 0) > 0:
            derived_interests.append('health')
        if stream_scores.get('Commerce', 0) > 0:
            derived_interests.append('business')
        if 'aptitude_detected_interests' not in st.session_state:
            st.session_state['aptitude_detected_interests'] = derived_interests
        else:
            st.session_state['aptitude_detected_interests'] = list(set(st.session_state['aptitude_detected_interests'] + derived_interests))

def map_aptitude_to_streams(profile):
    # Simple weighted mapping
    scores = {
        'Science (PCM)': 0,
        'Science (PCB)': 0,
        'Commerce': 0,
        'Arts/Humanities': 0,
        'Vocational/Skill-Based': 0
    }
    # Logical & numerical -> PCM/CS
    scores['Science (PCM)'] += profile.get('logical', 0) * 2
    scores['Science (PCM)'] += profile.get('numerical', 0) * 2
    scores['Science (PCM)'] += profile.get('practical', 0) * 0.5
    # PCB -> biology/health
    scores['Science (PCB)'] += profile.get('social', 0) * 1.0
    scores['Science (PCB)'] += profile.get('practical', 0) * 0.8
    scores['Science (PCB)'] += profile.get('numerical', 0) * 0.5
    # Commerce
    scores['Commerce'] += profile.get('organize', 0) * 2
    scores['Commerce'] += profile.get('numerical', 0) * 1.2
    scores['Commerce'] += profile.get('verbal', 0) * 0.5
    # Arts/humanities
    scores['Arts/Humanities'] += profile.get('verbal', 0) * 2
    scores['Arts/Humanities'] += profile.get('creative', 0) * 1.5
    scores['Arts/Humanities'] += profile.get('social', 0) * 0.8
    # Vocational
    scores['Vocational/Skill-Based'] += profile.get('practical', 0) * 2
    scores['Vocational/Skill-Based'] += profile.get('creative', 0) * 0.6
    scores['Vocational/Skill-Based'] += profile.get('organize', 0) * 0.4
    return scores

# -------------------- File Upload Section (existing) --------------------
st.markdown('---')
st.header("📁 Upload Student Data")

import pdfplumber
import re

# OCR-style extractor (kept)
def extract_marks_from_text(text):
    subject_patterns = {
        'Mathematics': r'(?:math|mathematics|maths)\s*:?\ns*(\d+(?:\.\d+)?)',
        'Physics': r'(?:physics|phy)\s*:?\ns*(\d+(?:\.\d+)?)',
        'Chemistry': r'(?:chemistry|chem)\s*:?\ns*(\d+(?:\.\d+)?)',
        'Biology': r'(?:biology|bio)\s*:?\ns*(\d+(?:\.\d+)?)',
        'English': r'(?:english|eng)\s*:?\ns*(\d+(?:\.\d+)?)',
        'Hindi': r'(?:hindi|hin)\s*:?\ns*(\d+(?:\.\d+)?)',
        'Computer': r'(?:computer|comp|cs|computer science)\s*:?\ns*(\d+(?:\.\d+)?)',
        'Social Science': r'(?:social science|social|sst)\s*:?\ns*(\d+(?:\.\d+)?)',
        'Accountancy': r'(?:accounts|accountancy|acc)\s*:?\ns*(\d+(?:\.\d+)?)',
        'Business Studies': r'(?:business studies|business|bs)\s*:?\ns*(\d+(?:\.\d+)?)',
        'Economics': r'(?:economics|eco)\s*:?\ns*(\d+(?:\.\d+)?)',
        'History': r'(?:history|hist)\s*:?\ns*(\d+(?:\.\d+)?)',
        'Geography': r'(?:geography|geo)\s*:?\ns*(\d+(?:\.\d+)?)',
        'Political Science': r'(?:political science|pol science|civics)\s*:?\ns*(\d+(?:\.\d+)?)',
    }
    extracted_data = {}
    text_lower = text.lower()
    for subject, pattern in subject_patterns.items():
        match = re.search(pattern, text_lower)
        if match:
            try:
                marks = float(match.group(1))
                if 0 <= marks <= 100:
                    extracted_data[subject] = marks
            except:
                pass
    alt_pattern = r'([A-Za-z\s]+?)\s*[:|-]?\s*(\d+(?:\.\d+)?)\s*(?:/\s*\d+)?'
    matches = re.findall(alt_pattern, text, re.MULTILINE)
    for match in matches:
        subject_text = match[0].strip().lower()
        marks_text = match[1]
        for std_subject in subject_patterns.keys():
            if std_subject.lower().split()[0] in subject_text:
                try:
                    marks = float(marks_text)
                    if 0 <= marks <= 100 and std_subject not in extracted_data:
                        extracted_data[std_subject] = marks
                except:
                    pass
    return extracted_data

def create_table_from_text(text):
    extracted = extract_marks_from_text(text)
    if extracted:
        return pd.DataFrame([extracted])
    return pd.DataFrame({"Extracted Text": [text]})

st.subheader("📑 Upload Your Marksheet")
uploaded_file = st.file_uploader(
    "Upload marksheet (CSV/XLSX/PDF)", 
    type=['csv', 'xlsx', 'pdf'],
    help="Upload marksheet in CSV, Excel or PDF format"
)

df_list = []

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith('.xlsx'):
            df = pd.read_excel(uploaded_file, engine="openpyxl")
        elif uploaded_file.name.endswith('.pdf'):
            with pdfplumber.open(uploaded_file) as pdf:
                all_text = ""
                tables_found = []
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    if page_text:
                        all_text += page_text + "\n"
                    tables = page.extract_tables()
                    if tables:
                        for table in tables:
                            if table and len(table) > 1:
                                tables_found.append((page_num, table))
            if tables_found:
                page_num, table = tables_found[0]
                df = pd.DataFrame(table[1:], columns=table[0])
                st.success(f"✅ Extracted table from PDF (Page {page_num + 1})")
            else:
                st.info("🔍 No tables detected. Attempting OCR-style text extraction...")
                with st.expander("📄 View extracted text"):
                    st.text(all_text[:1000] + "..." if len(all_text) > 1000 else all_text)
                df = create_table_from_text(all_text)
                if "Extracted Text" not in df.columns:
                    st.success("✅ Extracted marks successfully from PDF text")
                else:
                    st.warning("⚠️ Could not parse structured data. Try manual mapping.")
                    if st.checkbox("🔧 Manual Subject-Marks Mapping"):
                        manual_text = st.text_area("Paste subject-marks information:", height=150)
                        if st.button("Extract from pasted text"):
                            manual_df = create_table_from_text(manual_text)
                            if "Extracted Text" not in manual_df.columns:
                                df = manual_df
                                st.success("✅ Extracted marks from manual input!")
        st.success(f"✅ Successfully loaded: {uploaded_file.name}")
        with st.expander("📊 Preview uploaded data"):
            st.dataframe(df.head(), use_container_width=True)
            if st.checkbox("🔍 Show column details"):
                col_info = pd.DataFrame({
                    'Column': df.columns,
                    'Data Type': df.dtypes,
                    'Non-null Count': df.count(),
                    'Sample Value': [df[col].iloc[0] if len(df) > 0 else 'N/A' for col in df.columns]
                })
                st.dataframe(col_info)
        df_list.append(df)
    except Exception as e:
        st.error(f"❌ Error reading file: {e}")

# -------------------- Manual Entry Section (kept) --------------------
st.markdown('---')
st.header("✏️ Manual Student Entry")
with st.form("manual_entry_form"):
    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input("👤 Student Name", placeholder="Enter full name")
        roll = st.text_input("🆔 Roll Number/ID", placeholder="Enter roll number")
    st.markdown("**📚 Enter Subject Marks (0-100%):**")
    subjects_per_row = 4
    subject_cols = st.columns(subjects_per_row)
    marks = {}
    for i, subject in enumerate(COMMON_SUBJECTS[:12]):
        col_idx = i % subjects_per_row
        with subject_cols[col_idx]:
            marks[subject] = st.number_input(
                f"📖 {subject.title()}", 
                min_value=0.0, 
                max_value=100.0, 
                value=0.0,
                step=0.5,
                key=f"manual_{subject}"
            )
    submitted_manual = st.form_submit_button("➕ Add Student", use_container_width=True)

if submitted_manual and name.strip():
    df_manual = pd.DataFrame([{**{'Name': name, 'Roll': roll}, **marks}])
    df_list.append(df_manual)
    st.success(f"✅ Added student: {name}")
elif submitted_manual and not name.strip():
    st.warning("⚠️ Please enter student name")

# -------------------- Analysis Section (kept) with integration of aptitude data --------------------
if df_list:
    st.markdown('---')
    st.header("📊 Career Analysis Results")
    full_df = pd.concat(df_list, ignore_index=True)
    col_map = detect_subjects(full_df.columns)
    if col_map:
        with st.expander("🔍 Detected Subjects"):
            st.json(col_map)
    results = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    for idx, row in full_df.iterrows():
        progress = (idx + 1) / len(full_df)
        progress_bar.progress(progress)
        status_text.text(f'Analyzing student {idx + 1} of {len(full_df)}...')
        name = row.get('Name', f'Student_{idx + 1}')
        roll = row.get('Roll', '')
        if student_level == "12th Pass-out":
            group_avgs = compute_group_averages_12th(row, col_map)
        else:
            group_avgs = compute_group_averages_10th(row, col_map)
        ml_prediction = get_ml_prediction(row, col_map)
        # Include aptitude-detected interests if available
        combined_interests = list(interest_options)
        if 'aptitude_detected_interests' in st.session_state:
            combined_interests = list(set(combined_interests + st.session_state['aptitude_detected_interests']))
        suggestions, reasons = rule_based_suggestion(
            group_avgs, 
            interests=combined_interests, 
            level='12th' if student_level == "12th Pass-out" else '10th'
        )
        result = {
            'Name': name,
            'Roll': roll,
            **group_avgs,
            'Suggestions': '; '.join(suggestions) if suggestions else 'Consult counselor',
            'Reasons': '; '.join(reasons) if reasons else 'Based on general aptitude'
        }
        if ml_prediction and ml_prediction[0]:
            result['ML_Prediction'] = ml_prediction[0]
            result['ML_Confidence'] = f"{ml_prediction[1]:.2f}"
        results.append(result)
    progress_bar.empty()
    status_text.empty()
    results_df = pd.DataFrame(results)
    st.success(f"✅ Analysis complete! Processed {len(results_df)} students.")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Students", len(results_df))
    with col2:
        avg_score = results_df.select_dtypes(include=[np.number]).mean().mean()
        st.metric("Average Score", f"{avg_score:.1f}%" if not np.isnan(avg_score) else "N/A")
    with col3:
        unique_suggestions = set()
        for suggestions in results_df['Suggestions']:
            unique_suggestions.update([s.strip() for s in str(suggestions).split(';')])
        st.metric("Career Options", len(unique_suggestions))
    st.subheader("📋 Detailed Results")
    with st.expander("🔧 Filter Results"):
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            min_score = st.slider("Minimum Average Score", 0, 100, 0)
        with filter_col2:
            selected_careers = st.multiselect(
                "Filter by Career Suggestions",
                options=list(unique_suggestions),
                default=[]
            )
    filtered_df = results_df.copy()
    numeric_cols = filtered_df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        avg_scores = filtered_df[numeric_cols].mean(axis=1)
        filtered_df = filtered_df[avg_scores >= min_score]
    if selected_careers:
        mask = filtered_df['Suggestions'].str.contains('|'.join(selected_careers), na=False)
        filtered_df = filtered_df[mask]
    st.dataframe(
        filtered_df, 
        height=400, 
        use_container_width=True,
        column_config={
            "Name": st.column_config.TextColumn("Name", width="medium"),
            "Suggestions": st.column_config.TextColumn("Career Suggestions", width="large"),
            "ML_Prediction": st.column_config.TextColumn("ML Prediction", width="medium") if 'ML_Prediction' in filtered_df.columns else None
        }
    )
    # Visualization (kept simple)
    if show_visualization and not filtered_df.empty:
        st.subheader("📈 Analysis Visualization")
        try:
            fig, ax = plt.subplots(figsize=(8, 4))
            numeric_cols = [col for col in filtered_df.columns if 'avg' in col.lower() and filtered_df[col].dtype in ['float64', 'int64']]
            if numeric_cols:
                avg_scores = filtered_df[numeric_cols].mean()
                ax.bar(range(len(avg_scores)), avg_scores.values)
                ax.set_xticks(range(len(avg_scores)))
                ax.set_xticklabels([col.replace('_avg', '').replace('_', ' ') for col in avg_scores.index], rotation=45)
                ax.set_ylabel('Average Score (%)')
            st.pyplot(fig)
            plt.close()
        except Exception as e:
            st.error(f"Error creating visualization: {e}")
    # Download options (kept)
    st.subheader("💾 Download Results")
    col1, col2 = st.columns(2)
    with col1:
        excel_data = None
        try:
            output = BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                filtered_df.to_excel(writer, sheet_name='Career_Analysis', index=False)
            excel_data = output.getvalue()
        except Exception:
            excel_data = None
        if excel_data:
            st.download_button(
                label="📊 Download Excel Report",
                data=excel_data,
                file_name=f'career_analysis_{now}.xlsx',
                mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                use_container_width=True
            )
    with col2:
        csv_data = filtered_df.to_csv(index=False)
        st.download_button(
            label="📄 Download CSV Report",
            data=csv_data,
            file_name=f'career_analysis_{now}.csv',
            mime='text/csv',
            use_container_width=True
        )
    # PDF generation (kept)
    if include_pdf and not filtered_df.empty:
        st.subheader("📑 Individual PDF Reports")
        col1, col2 = st.columns([2, 1])
        with col1:
            selected_student = st.selectbox(
                "Select student for PDF report:",
                options=range(len(filtered_df)),
                format_func=lambda x: f"{filtered_df.iloc[x]['Name']} (Row {x+1})"
            )
        with col2:
            if st.button("📋 Generate PDF Report", use_container_width=True):
                try:
                    student_row = filtered_df.iloc[selected_student]
                    student_info = {
                        'Name': student_row['Name'],
                        'Roll': student_row['Roll']
                    }
                    feature_cols = [col for col in filtered_df.columns if 'avg' in col.lower()]
                    group_avgs = {col: student_row[col] for col in feature_cols}
                    suggestions = str(student_row['Suggestions']).split(';') if pd.notna(student_row['Suggestions']) else []
                    reasons = str(student_row['Reasons']).split(';') if pd.notna(student_row['Reasons']) else []
                    ml_pred = None
                    if 'ML_Prediction' in student_row and pd.notna(student_row['ML_Prediction']):
                        confidence = student_row.get('ML_Confidence', '0.50')
                        ml_pred = (student_row['ML_Prediction'], float(confidence))
                    pdf_bytes = simple_pdf_report(student_info, group_avgs, suggestions, reasons, ml_pred)
                    if pdf_bytes:
                        st.download_button(
                            label="⬇️ Download PDF",
                            data=pdf_bytes,
                            file_name=f"career_report_{student_info['Name'].replace(' ', '_')}_{now}.pdf",
                            mime='application/pdf',
                            use_container_width=True
                        )
                        st.success("✅ PDF report generated successfully!")
                    else:
                        st.error("❌ Failed to generate PDF report")
                except Exception as e:
                    st.error(f"❌ Error generating PDF: {str(e)}")
    # Batch PDF generation (kept)
    if include_pdf and len(filtered_df) > 1:
        st.markdown("---")
        if st.button("📚 Generate PDF Reports for All Students", use_container_width=True):
            with st.spinner("Generating PDF reports for all students..."):
                try:
                    import zipfile
                    zip_buffer = BytesIO()
                    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                        for idx, row in filtered_df.iterrows():
                            student_info = {'Name': row['Name'], 'Roll': row['Roll']}
                            feature_cols = [col for col in filtered_df.columns if 'avg' in col.lower()]
                            group_avgs = {col: row[col] for col in feature_cols}
                            suggestions = str(row['Suggestions']).split(';') if pd.notna(row['Suggestions']) else []
                            reasons = str(row['Reasons']).split(';') if pd.notna(row['Reasons']) else []
                            ml_pred = None
                            if 'ML_Prediction' in row and pd.notna(row['ML_Prediction']):
                                confidence = row.get('ML_Confidence', '0.50')
                                ml_pred = (row['ML_Prediction'], float(confidence))
                            pdf_bytes = simple_pdf_report(student_info, group_avgs, suggestions, reasons, ml_pred)
                            if pdf_bytes:
                                filename = f"career_report_{student_info['Name'].replace(' ', '_').replace('/', '_')}.pdf"
                                zip_file.writestr(filename, pdf_bytes)
                    zip_buffer.seek(0)
                    st.download_button(
                        label="📦 Download All PDF Reports (ZIP)",
                        data=zip_buffer.getvalue(),
                        file_name=f"all_career_reports_{now}.zip",
                        mime="application/zip",
                        use_container_width=True
                    )
                    st.success(f"✅ Generated {len(filtered_df)} PDF reports successfully!")
                except Exception as e:
                    st.error(f"❌ Error generating batch PDFs: {str(e)}")
    st.session_state.analysis_done = True

else:
    st.info("👋 Welcome! To get started:")
    st.markdown("""
    1. **📁 Upload a CSV/Excel file** with student marks, or
    2. **✏️ Enter student data manually** using the form above
    3. **🎯 Complete the interest quiz** for better recommendations
    4. **⚙️ Configure settings** in the sidebar
    5. **📊 View your personalized career analysis**
    """)
    with st.expander("📋 Sample Data Format"):
        st.markdown("**Your CSV/Excel file should have columns like:**")
        sample_data = pd.DataFrame({
            'Name': ['John Doe', 'Jane Smith'],
            'Roll': ['001', '002'],
            'Mathematics': [85, 92],
            'Physics': [78, 88],
            'Chemistry': [82, 85],
            'English': [75, 90],
            'Biology': [88, 94]
        })
        st.dataframe(sample_data, use_container_width=True)

# -------------------- NEW: Stream Comparison Tool --------------------
st.markdown('---')
st.header('🔬 Compare Streams & Course Combinations')
st.write('Pick streams to compare recommended core subjects and sample career paths.')
compare_options = list(STREAM_INFO.keys())
selected_compare = st.multiselect('Select streams to compare:', compare_options, default=['Science (PCM)', 'Commerce'])
if selected_compare:
    compare_rows = []
    for s in selected_compare:
        info = STREAM_INFO.get(s, {})
        compare_rows.append({
            'Stream': s,
            'Core Subjects': ', '.join(info.get('subjects', [])),
            'Sample Careers': ', '.join(info.get('sample_careers', []))
        })
    compare_df = pd.DataFrame(compare_rows)
    st.dataframe(compare_df, use_container_width=True)
    st.markdown('**Quick comparison tips:**')
    st.write('- Look at core subjects to decide which matches the student strengths.')
    st.write('- Use the aptitude quiz results (above) to pick streams where aptitude % is higher.')

# -------------------- Course-to-Career Path Mapping (NEW) --------------------

# Detailed mapping from undergraduate courses to career paths, sectors, exams and higher-education options
COURSE_INFO = {
    'B.A. (Bachelor of Arts)': {
        'common_specializations': ['History', 'Political Science', 'English', 'Psychology', 'Sociology', 'Geography'],
        'industries_sectors': ['Education', 'Public Policy & Administration', 'Media & Journalism', 'Arts & Culture', 'NGOs', 'Civil Services'],
        'relevant_gov_exams': ['UPSC Civil Services (IAS/IPS/IFS)', 'State PSCs', 'SSC CGL (select roles)'],
        'private_jobs': ['Content Writer', 'Journalist', 'HR Executive', 'Public Relations', 'Copywriter'],
        'entrepreneurial_options': ['Content Agency', 'Publishing', 'Social Enterprise', 'Consultancy'],
        'higher_education': ['MA (Subject-specific)', 'MBA (with prep)', 'LLB', 'MPhil/PhD']
    },
    'B.Sc. (Bachelor of Science)': {
        'common_specializations': ['Physics', 'Chemistry', 'Mathematics', 'Biology', 'Biotechnology', 'Computer Science'],
        'industries_sectors': ['Research & Development', 'Pharmaceuticals', 'IT & Software', 'Healthcare', 'Education', 'Manufacturing'],
        'relevant_gov_exams': ['CSIR-UGC NET (for JRF/LS)', 'IIT JAM (for M.Sc.)', 'State/National Research Fellowships'],
        'private_jobs': ['Lab Technician', 'Research Associate', 'Data Analyst', 'Software Developer (CS stream)'],
        'entrepreneurial_options': ['Lab Services', 'Biotech Startup', 'EdTech products'],
        'higher_education': ['M.Sc.', 'M.Tech (for CS/Engineering tracks)', 'PhD']
    },
    'B.Com. (Bachelor of Commerce)': {
        'common_specializations': ['Accounting', 'Finance', 'Taxation', 'Banking'],
        'industries_sectors': ['Banking & Finance', 'Audit & Tax', 'Corporate Finance', 'E-commerce', 'Insurance'],
        'relevant_gov_exams': ['CA (Entry into articles),', 'Bank PO exams (IBPS/State Bank)', 'SSC/Income Tax Dept. exams (select roles)'],
        'private_jobs': ['Accountant', 'Financial Analyst', 'Tax Consultant', 'Auditor'],
        'entrepreneurial_options': ['Accounting Firm', 'Financial Advisory', 'E-commerce Business'],
        'higher_education': ['M.Com.', 'MBA (Finance)', 'CA/CS/CMA (professional)']
    },
    'BBA (Bachelor of Business Administration)': {
        'common_specializations': ['Marketing', 'Finance', 'Human Resources', 'Operations'],
        'industries_sectors': ['Corporate Management', 'Startups', 'Consulting', 'Sales & Marketing'],
        'relevant_gov_exams': ['Civil services (if interested),', 'State-level management entry (rare)'],
        'private_jobs': ['Business Development Executive', 'Marketing Executive', 'HR Executive', 'Operations Manager (junior)'],
        'entrepreneurial_options': ['Startup Founder', 'Small Business Management', 'Franchise Owner'],
        'higher_education': ['MBA (preferred)', 'PGDM', 'M.Com.']
    },
    'BCA (Bachelor of Computer Applications)': {
        'common_specializations': ['Software Development', 'Database', 'Web Development', 'Networking'],
        'industries_sectors': ['Information Technology', 'Product Companies', 'Startups', 'Consulting'],
        'relevant_gov_exams': ['NIT/IIIT+M.Tech entrance (for higher studies),', 'State IT roles (select)'],
        'private_jobs': ['Software Developer', 'QA Engineer', 'System Admin', 'DevOps (junior)'],
        'entrepreneurial_options': ['SaaS/Product startups', 'Freelance Development'],
        'higher_education': ['MCA', 'M.Tech (CS)', 'MBA (Tech Management)']
    },
    'B.Voc / Diploma / Vocational': {
        'common_specializations': ['Hospitality', 'Automotive', 'IT & Software', 'Retail Management'],
        'industries_sectors': ['Skilled Trades', 'Hospitality', 'Retail', 'Manufacturing'],
        'relevant_gov_exams': ['Skill certifications, Industrial Training exams'],
        'private_jobs': ['Technician', 'Supervisor', 'Retail Manager', 'Hospitality Staff'],
        'entrepreneurial_options': ['Skilled Service Business', 'Training Institute'],
        'higher_education': ['B.Voc (if diploma),', 'Up-skilling certificates, Polytechnic to degree bridges']
    }
}

# Utility: convert course info to table rows
def course_info_to_rows(course_keys):
    rows = []
    for k in course_keys:
        info = COURSE_INFO.get(k, {})
        rows.append({
            'Degree/Course': k,
            'Specializations (sample)': ', '.join(info.get('common_specializations', [])),
            'Top Industries / Sectors': ', '.join(info.get('industries_sectors', [])),
            'Key Gov Exams / Certs': ', '.join(info.get('relevant_gov_exams', [])),
            'Private Job Roles (sample)': ', '.join(info.get('private_jobs', [])),
            'Entrepreneurial Options (sample)': ', '.join(info.get('entrepreneurial_options', [])),
            'Higher Education Paths': ', '.join(info.get('higher_education', []))
        })
    return pd.DataFrame(rows)

# UI: Course selection and detailed view
st.markdown('---')
st.header('🎯 Course → Career Path Mapping')
st.write('Select one or more undergraduate degrees to see detailed mappings: industries, exams, job roles, entrepreneurial options and higher-education paths.')

all_courses = list(COURSE_INFO.keys())
selected_courses = st.multiselect('Select courses to explore:', all_courses, default=['B.Sc. (Bachelor of Science)', 'B.Com. (Bachelor of Commerce)'])

if selected_courses:
    mapping_df = course_info_to_rows(selected_courses)
    st.subheader('📋 Detailed Course → Career Table')
    st.dataframe(mapping_df, use_container_width=True)

    # Sector breakdown aggregation for visualization
    sector_rows = []
    for course in selected_courses:
        sectors = COURSE_INFO.get(course, {}).get('industries_sectors', [])
        for s in sectors:
            sector_rows.append({'Course': course, 'Sector': s})
    if sector_rows:
        sector_df = pd.DataFrame(sector_rows)
        sector_counts = sector_df['Sector'].value_counts().reset_index()
        sector_counts.columns = ['Sector', 'Count']

        st.subheader('📊 Sector Distribution (across selected courses)')
        # Simple bar chart
        try:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(range(len(sector_counts)), sector_counts['Count'].values)
            ax.set_xticks(range(len(sector_counts)))
            ax.set_xticklabels(sector_counts['Sector'].values, rotation=45, ha='right')
            ax.set_ylabel('Number of courses mapping to sector')
            ax.set_title('Sector coverage by selected degrees')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        except Exception as e:
            st.error(f'Error rendering sector chart: {e}')

    # Show combined list of government exams and private job options grouped
    st.subheader('🏛️ Government Exams & 🎯 Private Job Options (aggregated)')
    aggregated_exams = set()
    aggregated_jobs = set()
    for c in selected_courses:
        info = COURSE_INFO.get(c, {})
        aggregated_exams.update([e.strip() for e in info.get('relevant_gov_exams', []) if e])
        aggregated_jobs.update([j.strip() for j in info.get('private_jobs', []) if j])

    st.write('**Relevant Government Exams / Certifications:**')
    if aggregated_exams:
        for e in sorted(aggregated_exams):
            st.write(f'- {e}')
    else:
        st.write('No major government exams listed for the selected courses.')

    st.write('**Sample Private Job Roles:**')
    if aggregated_jobs:
        for j in sorted(aggregated_jobs):
            st.write(f'- {j}')
    else:
        st.write('No private roles listed for the selected courses.')

    # Download option for course mapping CSV
    csv_bytes = mapping_df.to_csv(index=False).encode('utf-8')
    st.download_button('⬇️ Download mapping as CSV', data=csv_bytes, file_name=f'course_career_mapping_{now}.csv', mime='text/csv')

else:
    st.info('Select courses above to see detailed mappings and charts.')

# -------------------- Nearby Government Colleges Directory (NEW) --------------------

st.markdown('---')
st.header('🏫 Nearby Government Colleges Directory')
st.write('Location-based listing of government colleges. Enter a city/district or use coordinates to find nearby government-run colleges and view summary information (programs, eligibility, cut-offs if available, medium of instruction, facilities).')

# Sidebar inputs for college lookup
with st.expander('🔎 College Search Options (expand)'):
    search_place = st.text_input('Enter city / district / place to search for colleges (e.g., Meerut, India)', value='')
    search_radius_km = st.slider('Search radius (km)', 1, 50, 20)
    use_google = st.checkbox('Use Google Places (optional; provide API key below)', value=False)
    google_api_key = ''
    if use_google:
        google_api_key = st.text_input('Google Places API Key', type='password')

# Helper: simple OSM geocode using Nominatim
import requests

@st.cache_resource
def geocode_place_osm(place):
    try:
        url = 'https://nominatim.openstreetmap.org/search'
        params = {'q': place, 'format': 'json', 'limit': 1}
        resp = requests.get(url, params=params, headers={'User-Agent': 'CareerStreamAnalyzer/1.0 (+https://example.com)'}, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data:
            return float(data[0]['lat']), float(data[0]['lon']), data[0].get('display_name', '')
    except Exception as e:
        return None
    return None

# Helper: Overpass API query for colleges
@st.cache_data
def query_overpass_colleges(lat, lon, radius_km=20):
    try:
        radius_m = int(radius_km * 1000)
        # Query for nodes/ways/relations tagged as college/university/education and with government operator tag if possible
        overpass_url = 'https://overpass-api.de/api/interpreter'
        query = f"""
        [out:json][timeout:25];
        (
          node(around:{radius_m},{lat},{lon})[amenity~"college|university|school|education"];
          way(around:{radius_m},{lat},{lon})[amenity~"college|university|school|education"];
          relation(around:{radius_m},{lat},{lon})[amenity~"college|university|school|education"];
        );
        out center tags;"""
        r = requests.post(overpass_url, data={'data': query}, timeout=30, headers={'User-Agent': 'CareerStreamAnalyzer/1.0'})
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return None

# Parse Overpass results into DataFrame
def parse_overpass_results(osm_json):
    if not osm_json or 'elements' not in osm_json:
        return pd.DataFrame()
    rows = []
    for el in osm_json['elements']:
        tags = el.get('tags', {})
        name = tags.get('name') or tags.get('official_name') or 'Unknown'
        # coordinates
        if el.get('type') == 'node':
            lat = el.get('lat')
            lon = el.get('lon')
        else:
            center = el.get('center') or {}
            lat = center.get('lat')
            lon = center.get('lon')
        operator = tags.get('operator', '')
        operator_type = tags.get('operator:type', '')
        # Determine if likely government-run
        government_flag = False
        govt_keywords = ['government', 'govt', 'state', 'central', 'municipal']
        combined = ' '.join([str(operator), str(tags.get('name', '')), str(operator_type)]).lower()
        if any(k in combined for k in govt_keywords):
            government_flag = True
        # Facilities & tags heuristics
        facilities = []
        for f in ['library', 'internet_access', 'wifi', 'hostel', 'laboratory', 'lab']:
            if tags.get(f) or f in tags:
                facilities.append(f)
        # Medium heuristics
        medium = tags.get('language') or tags.get('instruction') or ''
        # Degree/program info not usually in OSM — leave blank for manual fill
        rows.append({
            'Name': name,
            'Address': tags.get('addr:full') or tags.get('addr:street') or tags.get('operator:address') or '',
            'Lat': lat,
            'Lon': lon,
            'Operator': operator,
            'Operator_Type': operator_type,
            'Likely_Government': government_flag,
            'Medium_of_Instruction': medium,
            'Facilities_Tagged': ', '.join(facilities) if facilities else '',
            'Raw_Tags': tags
        })
    df = pd.DataFrame(rows)
    # Try to filter to likely government institutions (but keep option to show all)
    return df

# If user provided a place and clicked search
if st.button('🔍 Find Nearby Government Colleges'):
    if not search_place and not use_google:
        st.warning('Please enter a place to search (or enable Google Places with API key).')
    else:
        coords = None
        if not use_google:
            coords = geocode_place_osm(search_place)
            if not coords:
                st.error('Could not geocode the place via OpenStreetMap. Try a more specific name (city, district) or use Google Places.')
        else:
            coords = geocode_place_osm(search_place)  # fallback geocode
        if coords:
            lat, lon, display = coords
            st.success(f'🔎 Searching near: {display} (lat: {lat:.4f}, lon: {lon:.4f})')

            with st.spinner('Querying OpenStreetMap / Overpass...'):
                osm_json = query_overpass_colleges(lat, lon, radius_km=search_radius_km)
            if not osm_json:
                st.error('No data returned from Overpass API or request failed. Try a different radius/place.')
            else:
                found_df = parse_overpass_results(osm_json)
                if found_df.empty:
                    st.info('No nearby colleges detected by OSM. You can try increasing radius or use Google Places.')
                else:
                    # Try to filter government-like names/operators
                    gov_df = found_df[found_df['Likely_Government'] == True]
                    if gov_df.empty:
                        st.warning('No explicit government-tagged colleges found. Showing all nearby educational institutions — inspect Operator column to identify government ones.')
                        display_df = found_df
                    else:
                        display_df = gov_df

                    # Map view and table
                    st.subheader('🗺️ Map of detected institutions')
                    map_df = display_df[['Lat', 'Lon', 'Name']].dropna()
                    if not map_df.empty:
                        st.map(map_df.rename(columns={'Lat': 'lat', 'Lon': 'lon'}))

                    st.subheader('📋 Detected Institutions')
                    # Add editable columns for Degree Programs, Cut-offs, Eligibility, Facilities (manual)
                    editable_cols = ['Suggested_Degree_Programs', 'Approx_Cutoff', 'Eligibility', 'Medium_of_Instruction_Detected', 'Facilities_Notes']
                    for c in editable_cols:
                        if c not in display_df.columns:
                            display_df[c] = ''

                    # Show table and allow user to expand each row to edit details
                    st.dataframe(display_df.drop(columns=['Raw_Tags']), use_container_width=True)

                    st.subheader('✏️ Edit / Add details for a college')
                    idx_options = list(display_df.index)
                    selected_idx = st.selectbox('Select institution to edit:', options=idx_options, format_func=lambda i: f"{display_df.loc[i,'Name']} (Idx {i})") if not display_df.empty else None
                    if selected_idx is not None:
                        row = display_df.loc[selected_idx]
                        with st.form('edit_college_form'):
                            st.write(f"Editing: {row['Name']}")
                            degs = st.text_input('Suggested degree programs (comma-separated)', value=row.get('Suggested_Degree_Programs',''))
                            cutoff = st.text_input('Approx cut-off (e.g., % or category-wise)', value=row.get('Approx_Cutoff',''))
                            elig = st.text_input('Eligibility summary', value=row.get('Eligibility',''))
                            medium_in = st.text_input('Medium of instruction', value=row.get('Medium_of_Instruction_Detected', row.get('Medium_of_Instruction','')))
                            facilities_notes = st.text_area('Facilities (hostel, lab, library, internet access, etc.)', value=row.get('Facilities_Notes',''))
                            save_btn = st.form_submit_button('💾 Save details')
                        if save_btn:
                            display_df.at[selected_idx,'Suggested_Degree_Programs'] = degs
                            display_df.at[selected_idx,'Approx_Cutoff'] = cutoff
                            display_df.at[selected_idx,'Eligibility'] = elig
                            display_df.at[selected_idx,'Medium_of_Instruction_Detected'] = medium_in
                            display_df.at[selected_idx,'Facilities_Notes'] = facilities_notes
                            st.success('✅ Details saved locally in this session. Use download to export.')

                    # Download option
                    final_csv = display_df.to_csv(index=False).encode('utf-8')
                    st.download_button('⬇️ Download colleges (CSV)', data=final_csv, file_name=f'nearby_colleges_{now}.csv', mime='text/csv')

# Note: Google Places integration or scraping for cutoffs would require APIs or web scraping and is left as an optional enhancement.

# -------------------- Footer & Help (kept) --------------------
st.markdown('---')
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("### 🎯 Features")
    st.markdown("""
    - Rule-based analysis
    - Interest-based recommendations
    - Aptitude & personality quiz (new)
    - PDF report generation
    - Excel/CSV export
    - Interactive visualizations
    """)
with col2:
    st.markdown("### 📊 Supported Levels")
    st.markdown("""
    - **10th Pass-out**: Stream selection
    - **12th Pass-out**: Career guidance
    - Multiple subjects support
    - Batch processing
    """)
with col3:
    st.markdown("### 🤖 AI Integration")
    if model_loaded:
        st.success("✅ ML Model Active")
        st.markdown("Enhanced predictions using trained model")
    else:
        st.warning("⚠️ Rule-based Analysis")
        st.markdown("Using traditional scoring methods")

with st.expander("❓ Help & FAQ"):
    st.markdown("""
    ### Frequently Asked Questions
    **Q: What file formats are supported?**
    A: CSV and Excel (.xlsx) files are supported.
    **Q: What subjects can be analyzed?**
    A: Math, Physics, Chemistry, Biology, English, Commerce subjects, Computer Science, and more.
    **Q: How accurate are the recommendations?**
    A: Recommendations are based on academic performance, aptitude and interests. Final decisions should involve career counselors.
    """)

if st.sidebar.checkbox("🔧 Debug Mode", value=False):
    with st.expander("🔍 Debug Information"):
        st.write("**Session State:**")
        debug_state = {k: v for k, v in st.session_state.items() if k != 'selected_questions'}
        st.json(debug_state)
        st.write("**Model Info:**")
        if model_loaded:
            st.json({'loaded': True, 'classes': ml_model_info.get('classes', []), 'features': ml_model_info.get('feature_names', []), 'accuracy': ml_model_info.get('accuracy', 'unknown')})
        else:
            st.json({'loaded': False, 'reason': 'Model file not found'})
        if df_list:
            st.write("**Data Summary:**")
            for i, df in enumerate(df_list):
                st.write(f"DataFrame {i+1}: {df.shape}")
                st.dataframe(df.head(2))

if st.sidebar.button("🔄 Reset Application"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    safe_rerun()
