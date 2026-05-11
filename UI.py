"""Tkinter UI for the resume matching engine.

Run:
    python3 UI.py
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from resume_matching_engine import (
    JOB_DESCRIPTIONS,
    RESUMES,
    build_jd_vectors,
    build_vocabulary,
    compute_tfidf_vectors,
    cosine_similarity,
    normalize_jd_skills,
    normalized_resume_skills,
)


class ResumeRankerUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Redrob Resume Matching Engine")
        self.root.geometry("1060x720")
        self.root.minsize(900, 620)

        self.skills_by_resume = normalized_resume_skills()
        self.vocabulary = build_vocabulary(self.skills_by_resume)
        self.tfidf_vectors = compute_tfidf_vectors(self.skills_by_resume, self.vocabulary)
        self.jd_vectors = build_jd_vectors(JOB_DESCRIPTIONS, self.vocabulary)
        self.jd_by_label = {
            self._jd_label(jd): jd
            for jd in JOB_DESCRIPTIONS
        }

        self.selected_jd = tk.StringVar(value=self._jd_label(JOB_DESCRIPTIONS[0]))

        self._configure_style()
        self._create_layout()
        self._refresh_rankings()
        self._load_resume_skills()
        self._load_vocabulary()
        self._load_jd_vectors()

    def _configure_style(self) -> None:
        style = ttk.Style()
        style.configure("Title.TLabel", font=("Arial", 18, "bold"))
        style.configure("Subtitle.TLabel", font=("Arial", 10))
        style.configure("Section.TLabel", font=("Arial", 12, "bold"))
        style.configure("Treeview", rowheight=28)

    def _create_layout(self) -> None:
        main = ttk.Frame(self.root, padding=16)
        main.pack(fill=tk.BOTH, expand=True)

        header = ttk.Frame(main)
        header.pack(fill=tk.X)

        title_area = ttk.Frame(header)
        title_area.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(title_area, text="Resume Matching Engine", style="Title.TLabel").pack(anchor=tk.W)
        ttk.Label(
            title_area,
            text="TF-IDF resume vectors, binary JD vectors, cosine similarity, top-3 ranking",
            style="Subtitle.TLabel",
        ).pack(anchor=tk.W, pady=(3, 0))

        control_area = ttk.Frame(header)
        control_area.pack(side=tk.RIGHT)
        ttk.Label(control_area, text="Job Description").pack(anchor=tk.W)
        jd_selector = ttk.Combobox(
            control_area,
            textvariable=self.selected_jd,
            values=list(self.jd_by_label.keys()),
            state="readonly",
            width=34,
        )
        jd_selector.pack(fill=tk.X, pady=(4, 0))
        jd_selector.bind("<<ComboboxSelected>>", lambda _event: self._refresh_rankings())

        self.notebook = ttk.Notebook(main)
        self.notebook.pack(fill=tk.BOTH, expand=True, pady=(16, 0))

        self.rankings_tab = ttk.Frame(self.notebook, padding=12)
        self.skills_tab = ttk.Frame(self.notebook, padding=12)
        self.vocabulary_tab = ttk.Frame(self.notebook, padding=12)
        self.jd_vectors_tab = ttk.Frame(self.notebook, padding=12)

        self.notebook.add(self.rankings_tab, text="Rankings")
        self.notebook.add(self.skills_tab, text="Resume Skills")
        self.notebook.add(self.vocabulary_tab, text="Vocabulary")
        self.notebook.add(self.jd_vectors_tab, text="JD Vectors")

        self._create_rankings_tab()
        self._create_resume_skills_tab()
        self._create_vocabulary_tab()
        self._create_jd_vectors_tab()

    def _create_rankings_tab(self) -> None:
        ttk.Label(self.rankings_tab, text="Candidate Ranking", style="Section.TLabel").pack(anchor=tk.W)

        columns = ("rank", "id", "name", "score", "matched_skills", "background")
        self.rankings_table = ttk.Treeview(
            self.rankings_tab,
            columns=columns,
            show="headings",
            height=12,
        )
        headings = {
            "rank": "Rank",
            "id": "ID",
            "name": "Candidate",
            "score": "Score",
            "matched_skills": "JD Skill Matches",
            "background": "Background",
        }
        widths = {
            "rank": 60,
            "id": 60,
            "name": 150,
            "score": 80,
            "matched_skills": 250,
            "background": 360,
        }
        for column in columns:
            self.rankings_table.heading(column, text=headings[column])
            self.rankings_table.column(column, width=widths[column], anchor=tk.W)

        self.rankings_table.pack(fill=tk.BOTH, expand=True, pady=(8, 12))

        self.output_text = tk.Text(self.rankings_tab, height=8, wrap=tk.WORD)
        self.output_text.pack(fill=tk.X)
        self.output_text.configure(state=tk.DISABLED)

    def _create_resume_skills_tab(self) -> None:
        columns = ("id", "name", "skills")
        self.skills_table = ttk.Treeview(self.skills_tab, columns=columns, show="headings")
        self.skills_table.heading("id", text="ID")
        self.skills_table.heading("name", text="Candidate")
        self.skills_table.heading("skills", text="Normalized Deduplicated Skills")
        self.skills_table.column("id", width=60)
        self.skills_table.column("name", width=170)
        self.skills_table.column("skills", width=760)
        self.skills_table.pack(fill=tk.BOTH, expand=True)

    def _create_vocabulary_tab(self) -> None:
        top = ttk.Frame(self.vocabulary_tab)
        top.pack(fill=tk.X)
        ttk.Label(top, text=f"Vocabulary Size: {len(self.vocabulary)}", style="Section.TLabel").pack(anchor=tk.W)

        self.vocabulary_text = tk.Text(self.vocabulary_tab, wrap=tk.WORD)
        self.vocabulary_text.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.vocabulary_text.configure(state=tk.DISABLED)

    def _create_jd_vectors_tab(self) -> None:
        columns = ("jd", "normalized_skills", "active_vector_positions")
        self.jd_vectors_table = ttk.Treeview(self.jd_vectors_tab, columns=columns, show="headings")
        self.jd_vectors_table.heading("jd", text="JD")
        self.jd_vectors_table.heading("normalized_skills", text="Normalized JD Skills")
        self.jd_vectors_table.heading("active_vector_positions", text="Active Vocabulary Positions")
        self.jd_vectors_table.column("jd", width=180)
        self.jd_vectors_table.column("normalized_skills", width=470)
        self.jd_vectors_table.column("active_vector_positions", width=330)
        self.jd_vectors_table.pack(fill=tk.BOTH, expand=True)

    def _refresh_rankings(self) -> None:
        selected = self.jd_by_label[self.selected_jd.get()]
        jd_vector = self.jd_vectors[selected.id]
        jd_skill_set = set(normalize_jd_skills(selected))

        rows = []
        for resume in RESUMES:
            score = cosine_similarity(self.tfidf_vectors[resume.id], jd_vector)
            matched_skills = [skill for skill in self.skills_by_resume[resume.id] if skill in jd_skill_set]
            rows.append((resume, score, matched_skills))
        rows.sort(key=lambda item: (-item[1], item[0].name))

        self.rankings_table.delete(*self.rankings_table.get_children())
        for rank, (resume, score, matched_skills) in enumerate(rows, start=1):
            self.rankings_table.insert(
                "",
                tk.END,
                values=(
                    rank,
                    resume.id,
                    resume.name,
                    f"{score:.2f}",
                    ", ".join(matched_skills) or "-",
                    resume.background,
                ),
            )

        top_three = ", ".join(f"{resume.name}({score:.2f})" for resume, score, _ in rows[:3])
        details = (
            f"{selected.id} — {selected.company} ({selected.role})\n"
            f"{top_three}\n\n"
            f"Normalized JD skills:\n{', '.join(normalize_jd_skills(selected))}"
        )
        self.output_text.configure(state=tk.NORMAL)
        self.output_text.delete("1.0", tk.END)
        self.output_text.insert(tk.END, details)
        self.output_text.configure(state=tk.DISABLED)

    def _load_resume_skills(self) -> None:
        for resume in RESUMES:
            self.skills_table.insert(
                "",
                tk.END,
                values=(resume.id, resume.name, ", ".join(self.skills_by_resume[resume.id])),
            )

    def _load_vocabulary(self) -> None:
        numbered_skills = "\n".join(
            f"{index + 1:02d}. {skill}"
            for index, skill in enumerate(self.vocabulary)
        )
        self.vocabulary_text.configure(state=tk.NORMAL)
        self.vocabulary_text.delete("1.0", tk.END)
        self.vocabulary_text.insert(tk.END, numbered_skills)
        self.vocabulary_text.configure(state=tk.DISABLED)

    def _load_jd_vectors(self) -> None:
        for jd in JOB_DESCRIPTIONS:
            active_positions = [
                str(index + 1)
                for index, value in enumerate(self.jd_vectors[jd.id])
                if value == 1
            ]
            self.jd_vectors_table.insert(
                "",
                tk.END,
                values=(
                    self._jd_label(jd),
                    ", ".join(normalize_jd_skills(jd)),
                    ", ".join(active_positions),
                ),
            )

    @staticmethod
    def _jd_label(jd) -> str:
        return f"{jd.id} — {jd.company} ({jd.role})"


def main() -> None:
    root = tk.Tk()
    ResumeRankerUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
