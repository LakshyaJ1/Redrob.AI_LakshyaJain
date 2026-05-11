import unittest

from resume_matching_engine import (
    JOB_DESCRIPTIONS,
    build_jd_vector,
    build_vocabulary,
    normalize_skills,
    normalized_resume_skills,
    run_matching,
)


class ResumeMatchingEngineTest(unittest.TestCase):
    def test_normalizes_and_discards_unknown_skills(self):
        raw_skills = "Pyhton, Deep-learning, pandas, matplotlib, unknown"
        self.assertEqual(
            normalize_skills(raw_skills),
            ["python", "deep_learning", "pandas", "data_visualization"],
        )

    def test_vocabulary_is_sorted_and_resume_only(self):
        vocabulary = build_vocabulary(normalized_resume_skills())
        self.assertEqual(vocabulary, sorted(vocabulary))
        self.assertEqual(len(vocabulary), 48)
        self.assertIn("data_visualization", vocabulary)
        self.assertNotIn("pytorch", vocabulary)
        self.assertNotIn("redis", vocabulary)

    def test_jd_vector_uses_resume_vocabulary(self):
        vocabulary = build_vocabulary(normalized_resume_skills())
        jd1_vector = build_jd_vector(JOB_DESCRIPTIONS[0], vocabulary)
        self.assertEqual(jd1_vector[vocabulary.index("python")], 1)
        self.assertEqual(jd1_vector[vocabulary.index("tensorflow")], 1)
        self.assertEqual(sum(jd1_vector), 10)

    def test_final_rankings(self):
        results = run_matching()
        self.assertEqual(
            [resume.name for resume, _ in results["JD-1"]],
            ["Sneha Patel", "Karan Mehta", "Arjun Sharma"],
        )
        self.assertEqual(
            [resume.name for resume, _ in results["JD-2"]],
            ["Rahul Gupta", "Ananya Krishnan", "Deepika Rao"],
        )
        self.assertEqual(
            [resume.name for resume, _ in results["JD-3"]],
            ["Aditya Kumar", "Priya Nair", "Ananya Krishnan"],
        )

    def test_scores_round_to_expected_output_values(self):
        results = run_matching()
        rounded_scores = {
            jd_id: [round(score, 2) for _, score in candidates]
            for jd_id, candidates in results.items()
        }
        self.assertEqual(rounded_scores["JD-1"], [0.57, 0.53, 0.40])
        self.assertEqual(rounded_scores["JD-2"], [0.81, 0.28, 0.19])
        self.assertEqual(rounded_scores["JD-3"], [0.67, 0.58, 0.35])


if __name__ == "__main__":
    unittest.main()
