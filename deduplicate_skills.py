"""Step 2: deduplicate canonical skills per resume."""

from resume_matching_engine import RESUMES, deduplicate_skills, normalize_skills


if __name__ == "__main__":
    for resume in RESUMES:
        skills = deduplicate_skills(normalize_skills(resume.raw_skills))
        print(f"{resume.id} {resume.name}: {skills}")
