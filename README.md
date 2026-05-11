# Redrob.AI_LakshyaJain

This project implements the Redrob AI Campus Hackathon resume matching problem using only the Python standard library.

## Run

```bash
python3 Final.py
```

To open the desktop UI:

```bash
python3 UI.py
```

Expected output:

```text
JD-1 — Kakao (ML Engineer)
Sneha Patel(0.57), Karan Mehta(0.53), Arjun Sharma(0.40)

JD-2 — Naver (Backend Engineer)
Rahul Gupta(0.81), Ananya Krishnan(0.28), Deepika Rao(0.19)

JD-3 — Line (Frontend Engineer)
Aditya Kumar(0.67), Priya Nair(0.58), Ananya Krishnan(0.35)
```

## Validate

```bash
python3 -m unittest discover -s tests
python3 -m py_compile *.py tests/test_resume_matching_engine.py
```

## Files

- `resume_matching_engine.py`: canonical implementation and reusable functions.
- `Final.py`: submission entry point.
- `UI.py`: Tkinter desktop interface for rankings, normalized skills, vocabulary, and JD vectors.
- `normalize_skills.py`, `deduplicate_skills.py`, `build_vocabulary.py`, `compute_idf.py`, `compute_tfidf_vectors.py`, `build_jd_vector.py`, `Cosine_similarity.py`, `Multi_word.py`: runnable stage scripts.
- `tests/test_resume_matching_engine.py`: regression tests for normalization, vocabulary, vectors, rankings, and rounded scores.
