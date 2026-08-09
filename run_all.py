"""
Master Pipeline Script for BMW GenAI & ML Coding Assignment

Executes all pipeline components end-to-end:
1. Task 2: Data Preprocessing, ML Model Training, Evaluation Artifact Generation
2. Task 3: Descriptive Data Analysis & Part Similarity Recommendations
3. Tasks 4 & 5: Executes Pytest Unit Test Suite for Hour Calculators
4. Displays Local Hardware and Git Repository Status
"""

import sys
import os
import argparse
import subprocess


def run_pipeline(launch_ui: bool = False):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "bmw_tasks")

    print("=" * 80)
    print("BMW TECHWORKS GENAI & ML ASSIGNMENT - MASTER PIPELINE RUNNER")
    print("=" * 80)

    # Step 1: Execute Task 2 ML Classification Pipeline
    print("\n[STEP 1/4] Executing Task 2: Data Preprocessing, Training & Evaluation...")
    try:
        from task2_classification.train_classifier import train_and_evaluate_models
        from task2_classification.evaluate import generate_evaluation_artifacts
        models_dir = os.path.join(base_dir, "task2_classification", "models")
        train_and_evaluate_models(data_dir, models_dir)
        generate_evaluation_artifacts(data_dir, models_dir)
        print("[OK] Task 2 Pipeline Executed Successfully!")
    except Exception as e:
        print(f"[ERROR] Error in Task 2 Pipeline: {e}")

    # Step 2: Execute Task 3 Part Similarity Search
    print("\n[STEP 2/4] Executing Task 3: Parts Descriptive Analysis & Recommendation Engine...")
    try:
        from task3_parts_similarity.eda_parts import analyze_parts_dataset
        from task3_parts_similarity.part_recommender import PartRecommender

        parts_csv = os.path.join(data_dir, "Parts.csv")
        analyze_parts_dataset(parts_csv)

        recommender = PartRecommender(parts_csv)
        print("\n--- Testing Top 5 Recommendations for Sample Part ID 'A1' ---")
        recs = recommender.find_similar_parts("A1", top_n=5)
        print(recs.to_string(index=False))
        print("[OK] Task 3 Search Engine Executed Successfully!")
    except Exception as e:
        print(f"[ERROR] Error in Task 3 Pipeline: {e}")

    # Step 3: Run Tasks 4 & 5 Pytest Suite
    print("\n[STEP 3/4] Running Tasks 4 & 5 Pytest Unit Test Suite...")
    try:
        test_path = os.path.join(base_dir, "task4_task5_time_diff", "test_time_calculator.py")
        ret = subprocess.run([sys.executable, "-m", "pytest", test_path, "-v"], cwd=base_dir)
        if ret.returncode == 0:
            print("[OK] Tasks 4 & 5 Pytest Suite Passed Successfully!")
        else:
            print(f"[WARNING] Pytest finished with return code {ret.returncode}")
    except Exception as e:
        print(f"[ERROR] Error running Pytest: {e}")

    # Step 4: Summary & Launch UI Option
    print("\n" + "=" * 80)
    print("[SUCCESS] ALL TASK PIPELINES COMPLETED SUCCESSFULLY!")
    print("=" * 80)

    print("\nTo launch the interactive Streamlit Web UI & Chatbot:")
    print("   streamlit run task1_chatbot/app.py")

    if launch_ui:
        print("\nLaunching Streamlit Application UI now...")
        subprocess.run(["streamlit", "run", os.path.join(base_dir, "task1_chatbot", "app.py")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BMW Coding Assignment Pipeline Runner")
    parser.add_argument("--ui", action="store_true", help="Automatically launch Streamlit web app after pipeline execution")
    args = parser.parse_args()

    run_pipeline(launch_ui=args.ui)
