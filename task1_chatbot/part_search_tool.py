"""
Task 1 Integration: Part Search Tool for Chatbot

Connects Task 3 PartRecommender to Task 1 Chatbot System, allowing the chatbot to process
queries like 'Find 5 similar parts to A1' or 'Search alternative 250V ceramic fuses'.
Reads dataset from the data/ directory.
"""

import os
from typing import Dict, Any
from task3_parts_similarity.part_recommender import PartRecommender

_RECOMMENDER_INSTANCE = None


def get_recommender_instance(csv_path: str = None) -> PartRecommender:
    """Singleton accessor for PartRecommender instance."""
    global _RECOMMENDER_INSTANCE
    if _RECOMMENDER_INSTANCE is None:
        if csv_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            csv_path = os.path.join(base_dir, "data", "Parts.csv")
        _RECOMMENDER_INSTANCE = PartRecommender(csv_path)
    return _RECOMMENDER_INSTANCE


def search_parts_for_chatbot(query: str, top_n: int = 5) -> str:
    """
    Search alternative parts and return formatted Markdown string for Chatbot UI.

    Args:
        query (str): Part ID (e.g. 'A1') or free-text query string.
        top_n (int): Number of similar parts to retrieve.

    Returns:
        str: Formatted Markdown table with recommendation details.
    """
    recommender = get_recommender_instance()
    recs_df = recommender.find_similar_parts(query, top_n=top_n)

    if recs_df.empty:
        return f"No similar parts found for query: '{query}'."

    md_output = [f"### 🔍 Top {top_n} Alternative Parts for Query: `{query}`\n"]
    md_output.append("| Part ID | Similarity Score | Description | Material | Rating | Voltage |")
    md_output.append("|:---:|:---:|:---|:---:|:---:|:---:|")

    for _, row in recs_df.iterrows():
        pid = row.get('ID', 'N/A')
        score = f"{row.get('Similarity_Score', 0.0):.4f}"
        desc = str(row.get('DESCRIPTION', 'N/A'))
        if len(desc) > 50:
            desc = desc[:47] + "..."
        mat = str(row.get('Material', 'N/A'))
        rating = str(row.get('Rated Current (A)', 'N/A'))
        volt = str(row.get('Rated Voltage (V)', 'N/A'))

        md_output.append(f"| **{pid}** | `{score}` | {desc} | {mat} | {rating} | {volt} |")

    md_output.append("\n*Note: Similarity matches combine text description and engineered spec attributes.*")
    return "\n".join(md_output)


if __name__ == "__main__":
    res = search_parts_for_chatbot("A1", top_n=5)
    print(res)
