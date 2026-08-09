"""
Task 3: Similarity Search Engine for Alternative Fictitious Parts

Objective:
Find top 5 alternative fictitious parts for any part in Parts.csv based on similarity.

Methodology:
1. Feature Construction: Combines DESCRIPTION (when available) with normalized technical specs
   (Material, Size, Application, Characteristic, Rated Current, Rated Voltage, Mounting) to handle missing descriptions (33.6% of data).
2. Similarity Metrics:
   - Primary: TF-IDF N-gram Vectorization + Cosine Similarity (Fast, precise spec matching).
   - Secondary: Dense Embeddings (Sentence Transformers all-MiniLM-L6-v2) for semantic intent context.
3. Excludes target query part from output results.
"""

import os
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class PartRecommender:
    """Part Recommendation Engine utilizing hybrid text and specification similarity matching."""

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Parts file not found: {csv_path}")

        self.df = pd.read_csv(csv_path, sep=';')
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words='english', min_df=1)
        self.tfidf_matrix = None
        self.dense_embeddings = None
        self.use_dense = False

        self._preprocess_and_fit()

    def _normalize_text(self, text: str) -> str:
        """Clean and normalize string values for consistent term matching."""
        if pd.isna(text) or not str(text).strip():
            return ""
        s = str(text).lower()
        # Normalize dimension variations: '5 x 20' or '5x 20' -> '5x20'
        s = re.sub(r'(\d+)\s*[xX]\s*(\d+)', r'\1x\2', s)
        # Replace pipe '|' and slashes with spaces
        s = re.sub(r'[\|/\,]', ' ', s)
        # Collapse multiple spaces
        s = re.sub(r'\s+', ' ', s)
        return s.strip()

    def _build_composite_text(self, row: pd.Series) -> str:
        """Build enriched feature string combining DESCRIPTION and structured technical attributes."""
        parts = []

        # 1. Include DESCRIPTION if present
        desc = row.get('DESCRIPTION', '')
        if pd.notna(desc) and str(desc).strip():
            parts.append(str(desc))

        # 2. Append technical attributes to guarantee searchability even for missing descriptions
        spec_cols = [
            'Attribut1', 'Application', 'Characteristic', 'Material', 'Size',
            'Mounting', 'Rating', 'Rated Current (A)', 'Rated Voltage (V)',
            'Maximum AC Voltage Rating', 'Product Diameter', 'Product Length'
        ]

        for col in spec_cols:
            val = row.get(col, '')
            if pd.notna(val) and str(val).strip():
                parts.append(str(val))

        composite_raw = " ".join(parts)
        return self._normalize_text(composite_raw)

    def _preprocess_and_fit(self):
        """Prepare composite text representation and compute TF-IDF feature matrix."""
        self.df['composite_text'] = self.df.apply(self._build_composite_text, axis=1)

        # Fit TF-IDF Vectorizer
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['composite_text'])
        print(f"TF-IDF Matrix created: {self.tfidf_matrix.shape} (rows x features)")

        # Attempt to load Sentence Transformer for dense embeddings if available
        try:
            from sentence_transformers import SentenceTransformer
            print("Initializing SentenceTransformer (all-MiniLM-L6-v2) for dense embeddings...")
            st_model = SentenceTransformer('all-MiniLM-L6-v2')
            self.dense_embeddings = st_model.encode(self.df['composite_text'].tolist(), show_progress_bar=False)
            self.use_dense = True
            print("Dense Embeddings generated successfully!")
        except Exception as e:
            print(f"Dense Transformer embedding skipped ({e}). Falling back to TF-IDF Engine.")

    def find_similar_parts(self, query: str, top_n: int = 5, method: str = 'tfidf') -> pd.DataFrame:
        """
        Find top_n similar parts for a given Part ID (e.g. 'A1') or free-text query string.

        Args:
            query (str): Part ID (e.g. 'A1') or search query text.
            top_n (int): Number of alternative parts to return (default 5).
            method (str): 'tfidf' or 'dense'.

        Returns:
            pd.DataFrame: Top similar parts with similarity scores and key spec attributes.
        """
        query_str = str(query).strip()
        query_idx = None

        # Check if query matches a known Part ID in dataset
        matched_rows = self.df[self.df['ID'].str.upper() == query_str.upper()]

        if not matched_rows.empty:
            query_idx = matched_rows.index[0]
            target_id = self.df.loc[query_idx, 'ID']
            print(f"Finding top {top_n} similar parts for Part ID: '{target_id}'")

            if method == 'dense' and self.use_dense:
                query_vec = self.dense_embeddings[query_idx].reshape(1, -1)
                sim_scores = cosine_similarity(query_vec, self.dense_embeddings).flatten()
            else:
                query_vec = self.tfidf_matrix[query_idx]
                sim_scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        else:
            print(f"Finding top {top_n} similar parts for text query: '{query_str}'")
            norm_query = self._normalize_text(query_str)

            if method == 'dense' and self.use_dense:
                from sentence_transformers import SentenceTransformer
                st_model = SentenceTransformer('all-MiniLM-L6-v2')
                query_vec = st_model.encode([norm_query])
                sim_scores = cosine_similarity(query_vec, self.dense_embeddings).flatten()
            else:
                query_vec = self.vectorizer.transform([norm_query])
                sim_scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        results_df = self.df.copy()
        results_df['Similarity_Score'] = np.round(sim_scores, 4)

        # Exclude the query part itself if it was an ID search
        if query_idx is not None:
            results_df = results_df.drop(index=query_idx)

        # Sort by similarity score descending
        top_parts = results_df.sort_values(by='Similarity_Score', ascending=False).head(top_n)

        cols_to_show = [
            'ID', 'Similarity_Score', 'DESCRIPTION', 'Material', 'Size',
            'Rated Current (A)', 'Rated Voltage (V)', 'Mounting', 'Characteristic'
        ]

        # Select only present columns
        present_cols = [c for c in cols_to_show if c in top_parts.columns]
        return top_parts[present_cols]


if __name__ == "__main__":
    parts_csv = r"c:\Users\bvign\Desktop\BMW\genai_ml_tasks\bmw_tasks\Parts.csv"
    recommender = PartRecommender(parts_csv)

    print("\n--- Example 1: Similar parts for Part ID 'A1' ---")
    rec_a1 = recommender.find_similar_parts('A1', top_n=5)
    print(rec_a1.to_string(index=False))

    print("\n--- Example 2: Similar parts for Part ID 'A8' (Missing Description) ---")
    rec_a8 = recommender.find_similar_parts('A8', top_n=5)
    print(rec_a8.to_string(index=False))

    print("\n--- Example 3: Similar parts for Text Query 'Slow blow 250V 5x20mm ceramic' ---")
    rec_text = recommender.find_similar_parts('Slow blow 250V 5x20mm ceramic', top_n=5)
    print(rec_text.to_string(index=False))
