"""Step 6: compute cosine similarity and rank the top candidates."""

from resume_matching_engine import format_results, run_matching


if __name__ == "__main__":
    print(format_results(run_matching()))
