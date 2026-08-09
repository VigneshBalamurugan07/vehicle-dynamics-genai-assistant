"""
Verification Harness for Task 3: Part Similarity Search
"""

import os
from task3_parts_similarity.part_recommender import PartRecommender


def test_part_similarity():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "data", "Parts.csv")
    recommender = PartRecommender(csv_path)

    test_ids = ['A1', 'A3', 'A8', 'A15']
    print(f"Testing similarity search for {len(test_ids)} parts...")

    for pid in test_ids:
        recs = recommender.find_similar_parts(pid, top_n=5)
        assert len(recs) == 5, f"Expected 5 recommendations for {pid}, got {len(recs)}"
        assert pid not in recs['ID'].values, f"Target part {pid} should be excluded from recommendations"
        print(f"\nPart ID: {pid} -> Top 5 Similar Parts:")
        for _, row in recs.iterrows():
            print(f"  - Part ID: {row['ID']} | Similarity Score: {row['Similarity_Score']:.4f} | Description: {str(row['DESCRIPTION'])[:60]}...")

    print("\nTask 3 Verification Passed Successfully!")


if __name__ == "__main__":
    test_part_similarity()
