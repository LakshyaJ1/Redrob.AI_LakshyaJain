"""Step 5: build binary JD vectors over the resume vocabulary."""

from resume_matching_engine import JOB_DESCRIPTIONS, build_jd_vector, build_vocabulary, normalized_resume_skills


if __name__ == "__main__":
    vocabulary = build_vocabulary(normalized_resume_skills())
    for jd in JOB_DESCRIPTIONS:
        print(f"{jd.id}: {build_jd_vector(jd, vocabulary)}")
