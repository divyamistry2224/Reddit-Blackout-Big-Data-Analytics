from pathlib import Path

root = Path(__file__).resolve().parents[2]
source = root / "report-sections"

report = (root / "eda-report.qmd").read_text()

q3 = (source / "q3-report.qmd").read_text()
q4 = (source / "q4-report.qmd").read_text()
q9 = (source / "q9-report.qmd").read_text()
other = (source / "divya-report-sections.qmd").read_text()

start = report.index("# Q3.")
end = report.index("# Q5.", start)

report = (
    report[:start]
    + q3.strip() + "\n\n"
    + q4.strip() + "\n\n"
    + report[end:]
)

report += "\n\n" + q9.strip()
report += "\n\n" + other.strip()

report += "\n\n" + (source / "q16-report.qmd").read_text().strip()


target = root / "final-report-draft.qmd"
report = report.replace(
    "Initial EDA Results",
    "Exploratory, NLP and Machine Learning Analysis"
)


report += "\n\n" + (
    source / "divya-discussion.qmd"
).read_text().strip()

report += "\n\n" + (
    source / "divya-technical-appendix.qmd"
).read_text().strip()


report = report.replace(
    "This report presents initial exploratory data analysis (EDA)",
    "This report presents exploratory data analysis, natural language processing and machine learning"
)

report = report.replace(
    "The analysis addresses six research questions.",
    "This integrated draft contains six EDA questions and four additional NLP and machine learning analyses."
)

report = report.replace(
    "**Q3:** In the median community, the top 1% of commenters contribute approximately 14% of comments. This share changed very little between June and July 2023 (+0.27 percentage points).",
    "**Q3:** Across 17,630 matched communities and 14 months, the median within-community concentration change was +0.67 percentage points. Concentration increased in 57.11% of communities. Large communities showed higher concentration than small communities."
)

report = report.replace(
    "**Q4:** The initial spike detector is not selective enough: 29 of 33 days had at least three spiking communities. Stricter criteria are needed before spikes can be linked to world events.",
    "**Q4:** The revised spike detector identified 22 candidate dates. NLP examined six dates and 84 community-date pairs, identifying 53 sampled title records associated with five shared discussion topics."
)

marker = "# Data and Cleaning"

additional_findings = """
**Additional NLP and machine learning findings**

- **Q9:** AI-related mention rates declined in technology communities across the sampled months, without uniform diffusion into other categories.
- **Q10:** Question-containing titles had a high-engagement rate of 11.55%, compared with 7.29% for other titles.
- **Q15:** Six behavioral clusters were identified among 87,155 sampled authors.
- **Q16:** The Random Forest achieved macro F1 of 0.4383, compared with 0.1972 for the majority-class baseline.

**Central research narrative**

What really changed on Reddit after the blackout,
and what only appears to have changed because of
archive collection practices?

Q3, Q5 and Q6 form the core of this investigation.
Q1, Q2 and Q4 provide supporting evidence. The
additional NLP and machine learning analyses
describe broader participation and engagement patterns.

June 2023 is not a clean pre-blackout baseline.
The findings should therefore not be interpreted
as causal estimates of the blackout's impact.

This integrated draft includes Divya's completed
analyses alongside the existing team EDA sections.
The other members' latest analyses remain to be integrated.

"""

report = report.replace(
    marker,
    additional_findings + marker,
    1
)

report = report.replace(
    "The same exclusion rules are applied in all analyses so that results are comparable.",
    "The following cleaning rules provide a common foundation. Question-specific exceptions are documented in the corresponding methods; Q15 retains suspected bot accounts for behavioral clustering."
)


target.write_text(report + "\n")

print("Integrated report draft created.")
print("Original team report preserved.")
