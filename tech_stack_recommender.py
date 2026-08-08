"""
DecodeLabs - Project 3: AI Recommendation Logic
Tech Stack Recommender

Maps a user's raw skills to the closest-matching job roles using
Content-Based Filtering: TF-IDF feature weighting + Cosine Similarity.

Pipeline (per the IPO model):
  INPUT   -> Ingestion:  capture user skills
  PROCESS -> Scoring:    TF-IDF vectorize + Cosine Similarity
  PROCESS -> Sorting:    rank roles by similarity score
  OUTPUT  -> Filtering:  return Top-N matches
"""

import csv
import math
from collections import Counter


# ---------------------------------------------------------------------------
# STEP 1: INGESTION - Load the dataset (the "items" in our recommender)
# ---------------------------------------------------------------------------
def load_job_roles(csv_path):
    """Reads raw_skills.csv into a list of {role, skills(list)} dicts."""
    roles = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            skills = [s.strip().lower() for s in row["skills"].split(",")]
            roles.append({"role": row["job_role"], "skills": skills})
    return roles


# ---------------------------------------------------------------------------
# VECTOR MAPPING - Build a shared vocabulary space
# (Every item + the user profile must map to the SAME vocabulary,
#  or the similarity math breaks - per the "Bridging the Language Barrier" slide)
# ---------------------------------------------------------------------------
def build_vocabulary(roles):
    vocab = set()
    for r in roles:
        vocab.update(r["skills"])
    return sorted(vocab)


# ---------------------------------------------------------------------------
# STEP 2a: TF-IDF WEIGHTING
# TF  = (count of term in doc) / (total terms in doc)
# IDF = log(total docs / docs containing term)
# ---------------------------------------------------------------------------
def compute_idf(roles, vocab):
    n_docs = len(roles)
    idf = {}
    for term in vocab:
        docs_with_term = sum(1 for r in roles if term in r["skills"])
        # +1 smoothing avoids divide-by-zero for terms that appear in all/no docs
        idf[term] = math.log((n_docs) / (1 + docs_with_term)) + 1
    return idf


def compute_tf(skill_list, vocab):
    counts = Counter(skill_list)
    total = len(skill_list) if skill_list else 1
    return {term: counts.get(term, 0) / total for term in vocab}


def tfidf_vector(skill_list, vocab, idf):
    tf = compute_tf(skill_list, vocab)
    return [tf[term] * idf[term] for term in vocab]


# ---------------------------------------------------------------------------
# STEP 2b: COSINE SIMILARITY
# cos(theta) = (A . B) / (||A|| * ||B||)
# Magnitude-invariant -> fixes the Euclidean distance flaw from your slides
# ---------------------------------------------------------------------------
def cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    if mag_a == 0 or mag_b == 0:
        return 0.0  # Cold Start case - zero vector can't be scored
    return dot / (mag_a * mag_b)


# ---------------------------------------------------------------------------
# STEP 3 & 4: SORTING + FILTERING - The Top-N ranking pipeline
# ---------------------------------------------------------------------------
def recommend(user_skills, roles, top_n=3):
    if len(user_skills) < 3:
        raise ValueError("Please provide at least 3 skills for accurate matching.")

    vocab = build_vocabulary(roles)
    idf = compute_idf(roles, vocab)

    user_skills_clean = [s.strip().lower() for s in user_skills]
    user_vector = tfidf_vector(user_skills_clean, vocab, idf)

    # Cold Start check (per "The Achilles Heel" slide)
    if all(v == 0 for v in user_vector):
        return []  # none of the user's skills exist in our vocabulary at all

    scored = []
    for r in roles:
        role_vector = tfidf_vector(r["skills"], vocab, idf)
        score = cosine_similarity(user_vector, role_vector)
        scored.append({"role": r["role"], "score": round(score, 4)})

    # Step 3: Sorting - descending by score
    scored.sort(key=lambda x: x["score"], reverse=True)

    # Step 4: Filtering - truncate to Top-N to prevent choice overload
    return scored[:top_n]


# ---------------------------------------------------------------------------
# CLI ENTRY POINT
# ---------------------------------------------------------------------------
def main():
    print("=" * 55)
    print(" DecodeLabs Tech Stack Recommender")
    print("=" * 55)

    roles = load_job_roles("raw_skills.csv")

    print("\nEnter at least 3 skills, separated by commas.")
    print("Example: Python, Cloud Computing, Automation\n")
    raw_input_str = input("Your skills: ")
    user_skills = [s.strip() for s in raw_input_str.split(",") if s.strip()]

    try:
        results = recommend(user_skills, roles, top_n=3)
    except ValueError as e:
        print(f"\nError: {e}")
        return

    if not results:
        print("\nNo matches found - none of your listed skills exist in our "
              "database yet (Cold Start). Try broader terms like 'Python' or 'SQL'.")
        return

    print(f"\nTop {len(results)} recommended career paths for you:\n")
    for i, r in enumerate(results, start=1):
        match_pct = round(r["score"] * 100, 1)
        print(f"  {i}. {r['role']:<28} match: {match_pct}%")


if __name__ == "__main__":
    main()
