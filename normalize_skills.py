"""Step 1: normalize noisy comma-separated skill strings."""

from resume_matching_engine import RESUMES, normalize_skills


if __name__ == "__main__":
    for resume in RESUMES:
        print(f"{resume.id} {resume.name}: {normalize_skills(resume.raw_skills)}")
