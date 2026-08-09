"""
Task 1: Streamlit Interactive Local LLM Chatbot & Engineering Portal

Run using:
    streamlit run task1_chatbot/app.py
    (or via root runner: python run_all.py --ui)
"""

import os
import subprocess
import streamlit as st
import pandas as pd

from task1_chatbot.llm_engine import LocalChatEngine
from task1_chatbot.part_search_tool import search_parts_for_chatbot
from task4_task5_time_diff.time_calculator import calculate_hour_difference, calculate_business_hour_difference

# Set Streamlit page config
st.set_page_config(
    page_title="BMW GenAI & Vehicle Dynamics Assistant",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "chat_engine" not in st.session_state:
    st.session_state.chat_engine = LocalChatEngine()


def get_git_info() -> str:
    """Retrieve local Git commit information for task documentation."""
    try:
        commit_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        return f"Git Branch: `{branch}` | Commit: `{commit_hash}`"
    except Exception:
        return "Git Repo: Local Repository Active"


# --- SIDEBAR UI ---
st.sidebar.image("https://img.icons8.com/color/96/bmw.png", width=70)
st.sidebar.title("BMW TechWorks")
st.sidebar.caption("GenAI & ML Research Engineer Portal")
st.sidebar.markdown("---")

# Machine Hardware Details
engine = st.session_state.chat_engine
specs = engine.system_info

with st.sidebar.expander("🖥️ Local Hardware Details", expanded=True):
    st.markdown(f"**OS:** {specs['OS']}")
    st.markdown(f"**CPU:** {specs['CPU']} ({specs['CPU_Cores']} cores)")
    st.markdown(f"**RAM:** {specs['RAM_GB']} GB")
    st.markdown(f"**Inference Device:** `{specs['PyTorch_Device'].upper()}`")
    st.markdown(f"**GPU Status:** {specs['GPU_Name']}")
    st.markdown(f"**Python:** {specs['Python_Version']}")

st.sidebar.markdown("---")
st.sidebar.subheader("Git Version Control")
st.sidebar.caption(get_git_info())

st.sidebar.markdown("---")
if st.sidebar.button("🧹 Clear Chat History"):
    st.session_state.chat_history = []
    st.rerun()


# --- MAIN INTERFACE ---
st.title("🚗 BMW Vehicle Dynamics & GenAI Assistant")
st.markdown("Automated LLM Assistant, Predictive Classifier & Technical Part Recommendation System")

tab1, tab2, tab3, tab4 = st.tabs([
    "💬 GenAI Chatbot",
    "🔍 Task 3: Part Similarity Search",
    "📊 Task 2: Classification Model",
    "⏱️ Tasks 4 & 5: Time Calculators"
])

# --- TAB 1: GENAI CHATBOT ---
with tab1:
    st.subheader("Interactive Local Chatbot Assistant")
    st.caption("Powered by Local Inference Engine (CPU-Optimized)")

    # Quick action prompt buttons
    col_q1, col_q2, col_q3, col_q4 = st.columns(4)
    with col_q1:
        if st.button("🔍 Find similar to A1"):
            st.session_state.user_input = "Find 5 similar parts for A1"
    with col_q2:
        if st.button("🔍 Search part A8 (Missing Desc)"):
            st.session_state.user_input = "Recommend alternative parts for A8"
    with col_q3:
        if st.button("📊 Task 2 Model Performance"):
            st.session_state.user_input = "Tell me about Task 2 classification performance"
    with col_q4:
        if st.button("⏱️ Task 5 Business Hours"):
            st.session_state.user_input = "How does Task 5 business hours calculation work?"

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat Input box
    user_prompt = st.chat_input("Ask a question or search for a part (e.g. 'Find 5 similar parts for A1')...")

    if user_prompt:
        # Append user message
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Processing local inference..."):
                response = engine.generate_response(user_prompt)
                st.markdown(response)

        st.session_state.chat_history.append({"role": "assistant", "content": response})


# --- TAB 2: TASK 3 PART SIMILARITY EXPLORER ---
with tab2:
    st.subheader("Task 3: Similar Fictitious Parts Explorer")
    st.markdown("Search for 5 alternative fictitious parts using TF-IDF and spec-augmented vector similarity.")

    col_input, col_n = st.columns([3, 1])
    with col_input:
        query_input = st.text_input("Enter Part ID (e.g. A1, A8, A15) or Free Text Specs:", value="A1")
    with col_n:
        top_n = st.slider("Top N Alternatives:", min_value=1, max_value=10, value=5)

    if st.button("Search Similar Parts"):
        with st.spinner("Calculating similarity matrix..."):
            res_md = search_parts_for_chatbot(query_input, top_n=top_n)
            st.markdown(res_md)


# --- TAB 3: TASK 2 CLASSIFICATION BENCHMARK ---
with tab3:
    st.subheader("Task 2: Binary Classification of 'Type'")
    st.markdown("Benchmark metrics and evaluation artifacts for predicting binary target `Type` ('y' vs 'n').")

    models_dir = r"c:\Users\bvign\Desktop\BMW\genai_ml_tasks\task2_classification\models"
    benchmark_csv = os.path.join(models_dir, "model_benchmark.csv")

    if os.path.exists(benchmark_csv):
        df_bench = pd.read_csv(benchmark_csv)
        st.dataframe(df_bench, use_container_width=True)

        col_img1, col_img2 = st.columns(2)
        with col_img1:
            cm_img = os.path.join(models_dir, "confusion_matrix.png")
            if os.path.exists(cm_img):
                st.image(cm_img, caption="Confusion Matrix (Held-out Test Set)")
        with col_img2:
            roc_img = os.path.join(models_dir, "roc_pr_curves.png")
            if os.path.exists(roc_img):
                st.image(roc_img, caption="ROC & Precision-Recall Curves")

        feat_img = os.path.join(models_dir, "feature_importance.png")
        if os.path.exists(feat_img):
            st.image(feat_img, caption="Top 15 Feature Importances", use_column_width=True)
    else:
        st.warning("Model benchmark artifacts not found. Please run `python run_all.py` first.")


# --- TAB 4: TASKS 4 & 5 TIME CALCULATORS ---
with tab4:
    st.subheader("Tasks 4 & 5: Timestamp Hour Difference Calculators")

    c1, c2 = st.columns(2)
    with c1:
        t_start = st.text_input("Start Timestamp (YYYY/MM/DD HH:MM):", value="2022/02/11 16:00")
    with c2:
        t_end = st.text_input("End Timestamp (YYYY/MM/DD HH:MM):", value="2022/02/14 10:00")

    if st.button("Calculate Differences"):
        try:
            h4 = calculate_hour_difference(t_start, t_end)
            h5 = calculate_business_hour_difference(t_start, t_end)

            st.success(f"**Task 4 (Total Full Hours)**: `{h4}` hour(s)")
            st.success(f"**Task 5 (Business Hours 09:00-17:00 Weekdays)**: `{h5}` hour(s)")
        except Exception as err:
            st.error(f"Error: {err}")
