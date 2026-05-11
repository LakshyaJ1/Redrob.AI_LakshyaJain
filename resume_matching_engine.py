"""Resume matching engine for the Redrob AI Campus Hackathon problem.

The implementation follows the problem sheet exactly:
- standard library only
- fixed SKILL_ALIASES mapping
- vocabulary built only from normalized, deduplicated resume skills
- resume TF-IDF vectors and binary JD vectors over the same vocabulary
- cosine ranking with alphabetical tie-breaking by candidate name
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


SKILL_ALIASES = {
    # Languages
    "python": "python",
    "pyhton": "python",
    "java": "java",
    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "typescrpit": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    # ML / Data
    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",
    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics",
    "stats": "statistics",
    "regression": "regression",
    "clustering": "clustering",
    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",
    "pandas": "pandas",
    "numpy": "numpy",
    # Web - Frontend
    "react": "react",
    "reacts": "react",
    "reactjs": "react",
    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",
    "redux": "redux",
    "tailwind": "tailwind",
    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",
    "jest": "jest",
    "graphql": "graphql",
    # Web - Backend
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot",
    "springboot": "spring_boot",
    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",
    "microservices": "microservices",
    # Databases
    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "mongodb": "mongodb",
    "redis": "redis",
    # DevOps / Cloud
    "docker": "docker",
    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",
    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",
    "aws": "aws",
    # Mobile
    "android": "android",
    "firebase": "firebase",
    # CS Fundamentals
    "algorithms": "algorithms",
    "algoritms": "algorithms",
    "data structure": "data_structures",
    "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    # Design
    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma",
}


@dataclass(frozen=True)
class Resume:
    id: str
    name: str
    raw_skills: str
    background: str


@dataclass(frozen=True)
class JobDescription:
    id: str
    company: str
    role: str
    required_skills: str
    preferred_skills: str


RESUMES = [
    Resume("01", "Arjun Sharma", "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning", "TCS Intern - BITS Pilani CSE 2024"),
    Resume("02", "Priya Nair", "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS", "Freelance Web Developer - VIT IT 2024"),
    Resume("03", "Rahul Gupta", "Java, Spring Boot, MySql, Microservices, Docker, kubernates", "Infosys SDE Intern - IIT Delhi 2023"),
    Resume("04", "Sneha Patel", "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib", "IISc Research Assistant - IIIT Hyderabad AI 2024"),
    Resume("05", "Vikram Singh", "C++, Algoritms, Data Structure, competitive programming,python", "Google SWE Intern - IIT Bombay 2024"),
    Resume("06", "Ananya Krishnan", "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD", "Full Stack Developer - NIT Trichy 2022"),
    Resume("07", "Karan Mehta", "Python, Sklearn, XGboost, feature engineering, SQL, tableau", "Data Analyst - Delhi University 2023"),
    Resume("08", "Deepika Rao", "Java, Android, Kotlin, Firebase, REST, UI/UX, figma", "Samsung Android Intern - NSIT 2024"),
    Resume("09", "Aditya Kumar", "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest", "Frontend SDE - Flipkart / IIIT Bangalore"),
    Resume("10", "Meera Iyer", "python, R, statistics, ML, regression, clustering, Power-BI", "Data Science Intern - Wipro 2024"),
]


JOB_DESCRIPTIONS = [
    JobDescription(
        "JD-1",
        "Kakao",
        "ML Engineer",
        "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization",
        "NLP, BERT, Feature Engineering, Statistics",
    ),
    JobDescription(
        "JD-2",
        "Naver",
        "Backend Engineer",
        "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes",
        "REST API, CI/CD, Redis",
    ),
    JobDescription(
        "JD-3",
        "Line",
        "Frontend Engineer",
        "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS",
        "Node.js, GraphQL, Redux, Jest, AWS",
    ),
]


def split_skill_tokens(raw_skills: str) -> list[str]:
    """Split comma-separated skills and normalize whitespace/case."""
    return [" ".join(token.strip().lower().split()) for token in raw_skills.split(",")]


def normalize_skills(raw_skills: str, aliases: dict[str, str] | None = None) -> list[str]:
    """Normalize raw skills with alias mapping, discarding unknown tokens."""
    alias_map = aliases or SKILL_ALIASES
    normalized: list[str] = []
    for token in split_skill_tokens(raw_skills):
        if token in alias_map:
            normalized.append(alias_map[token])
    return normalized


def deduplicate_skills(skills: Iterable[str]) -> list[str]:
    """Remove duplicate canonical skills while preserving first occurrence order."""
    seen: set[str] = set()
    deduplicated: list[str] = []
    for skill in skills:
        if skill not in seen:
            seen.add(skill)
            deduplicated.append(skill)
    return deduplicated


def normalized_resume_skills(resumes: Iterable[Resume] = RESUMES) -> dict[str, list[str]]:
    return {
        resume.id: deduplicate_skills(normalize_skills(resume.raw_skills))
        for resume in resumes
    }


def build_vocabulary(deduplicated: dict[str, list[str]]) -> list[str]:
    return sorted({skill for skills in deduplicated.values() for skill in skills})


def compute_document_frequencies(deduplicated: dict[str, list[str]], vocabulary: list[str]) -> dict[str, int]:
    return {
        skill: sum(1 for skills in deduplicated.values() if skill in skills)
        for skill in vocabulary
    }


def compute_idf(deduplicated: dict[str, list[str]], vocabulary: list[str]) -> dict[str, float]:
    total_documents = len(deduplicated)
    document_frequencies = compute_document_frequencies(deduplicated, vocabulary)
    return {
        skill: math.log(total_documents / document_frequencies[skill])
        for skill in vocabulary
    }


def compute_tfidf_vectors(deduplicated: dict[str, list[str]], vocabulary: list[str]) -> dict[str, list[float]]:
    idf = compute_idf(deduplicated, vocabulary)
    vectors: dict[str, list[float]] = {}
    for resume_id, skills in deduplicated.items():
        skill_set = set(skills)
        tf = 1 / len(skills) if skills else 0
        vectors[resume_id] = [
            tf * idf[skill] if skill in skill_set else 0.0
            for skill in vocabulary
        ]
    return vectors


def normalize_jd_skills(jd: JobDescription) -> list[str]:
    return deduplicate_skills(normalize_skills(f"{jd.required_skills}, {jd.preferred_skills}"))


def build_jd_vector(jd: JobDescription, vocabulary: list[str]) -> list[int]:
    jd_skills = set(normalize_jd_skills(jd))
    return [1 if skill in jd_skills else 0 for skill in vocabulary]


def build_jd_vectors(job_descriptions: Iterable[JobDescription], vocabulary: list[str]) -> dict[str, list[int]]:
    return {jd.id: build_jd_vector(jd, vocabulary) for jd in job_descriptions}


def cosine_similarity(left: list[float], right: list[float] | list[int]) -> float:
    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot_product / (left_norm * right_norm)


def rank_candidates(
    resumes: Iterable[Resume],
    tfidf_vectors: dict[str, list[float]],
    jd_vector: list[int],
    top_n: int = 3,
) -> list[tuple[Resume, float]]:
    scored = [
        (resume, cosine_similarity(tfidf_vectors[resume.id], jd_vector))
        for resume in resumes
    ]
    return sorted(scored, key=lambda item: (-item[1], item[0].name))[:top_n]


def run_matching(top_n: int = 3) -> dict[str, list[tuple[Resume, float]]]:
    deduplicated = normalized_resume_skills(RESUMES)
    vocabulary = build_vocabulary(deduplicated)
    tfidf_vectors = compute_tfidf_vectors(deduplicated, vocabulary)
    jd_vectors = build_jd_vectors(JOB_DESCRIPTIONS, vocabulary)
    return {
        jd.id: rank_candidates(RESUMES, tfidf_vectors, jd_vectors[jd.id], top_n)
        for jd in JOB_DESCRIPTIONS
    }


def format_results(results: dict[str, list[tuple[Resume, float]]]) -> str:
    sections: list[str] = []
    for jd in JOB_DESCRIPTIONS:
        header = f"{jd.id} — {jd.company} ({jd.role})"
        candidates = ", ".join(
            f"{resume.name}({score:.2f})"
            for resume, score in results[jd.id]
        )
        sections.append(f"{header}\n{candidates}")
    return "\n\n".join(sections)


def main() -> None:
    print(format_results(run_matching()))


if __name__ == "__main__":
    main()
