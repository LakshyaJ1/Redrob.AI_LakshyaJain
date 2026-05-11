"""Step 4: compute TF-IDF vectors for all resumes."""

from resume_matching_engine import build_vocabulary, compute_tfidf_vectors, normalized_resume_skills


if __name__ == "__main__":
    skills_by_resume = normalized_resume_skills()
    vocabulary = build_vocabulary(skills_by_resume)
    vectors = compute_tfidf_vectors(skills_by_resume, vocabulary)
    for resume_id, vector in vectors.items():
        non_zero = [(skill, value) for skill, value in zip(vocabulary, vector) if value > 0]
        print(f"{resume_id}: {non_zero}")
