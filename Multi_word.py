"""Small validation script for multi-word alias handling."""

from resume_matching_engine import normalize_skills


if __name__ == "__main__":
    samples = [
        "Machine Learning, Deep Learning, Feature Engineering",
        "REST API, Spring Boot, Data Structure, competitive programming",
        "Data Visualization, Power-BI, HTML/CSS, Node.js",
    ]
    for sample in samples:
        print(f"{sample} -> {normalize_skills(sample)}")
