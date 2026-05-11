"""Step 3: build the shared vocabulary from resume skills only."""

from resume_matching_engine import build_vocabulary, normalized_resume_skills


if __name__ == "__main__":
    skills_by_resume = normalized_resume_skills()
    vocabulary = build_vocabulary(skills_by_resume)
    print(vocabulary)
    print(f"Vocabulary size: {len(vocabulary)}")
