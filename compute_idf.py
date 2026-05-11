"""Step 4 helper: compute document frequencies and IDF values."""

from resume_matching_engine import build_vocabulary, compute_document_frequencies, compute_idf, normalized_resume_skills


if __name__ == "__main__":
    skills_by_resume = normalized_resume_skills()
    vocabulary = build_vocabulary(skills_by_resume)
    df = compute_document_frequencies(skills_by_resume, vocabulary)
    idf = compute_idf(skills_by_resume, vocabulary)
    for skill in vocabulary:
        print(f"{skill}: df={df[skill]}, idf={idf[skill]:.6f}")
