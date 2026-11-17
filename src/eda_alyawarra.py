from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parents[1]
processed_dir = project_root / "data" / "processed"
output_dir = project_root / "results" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

facts = pd.read_csv(processed_dir / "alyawarra_facts.csv")
queries = pd.read_csv(processed_dir / "alyawarra_queries.csv")

# Plot 1: Recorded facts per kinship term, sorted numerically.
term_order = sorted(
    facts["relation"].unique(),
    key=lambda term: int(term.removeprefix("Term")),
)
term_counts = facts["relation"].value_counts().reindex(term_order)

fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.bar(term_counts.index, term_counts.values)

ax.bar_label(bars, padding=3, fontsize=8)
ax.set_title("Alyawarra: Recorded Facts per Kinship Term")
ax.set_xlabel("Kinship term")
ax.set_ylabel("Number of facts")
ax.set_ylim(0, term_counts.max() * 1.15)
ax.tick_params(axis="x", rotation=90)

fig.tight_layout()
fig.savefig(output_dir / "alyawarra_term_counts.png", dpi=300)
plt.close(fig)

# Plot 2: Include zero-height bars for unobserved answer counts.
answer_range = range(1, int(queries["answer_count"].max()) + 1)
answer_counts = (
    queries["answer_count"]
    .value_counts()
    .reindex(answer_range, fill_value=0)
)

fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(answer_counts.index, answer_counts.values)

ax.set_title("Alyawarra: Recorded Answers per Query")
ax.set_xlabel("Number of recorded answers")
ax.set_ylabel("Number of queries")
ax.set_xticks(list(answer_range))

fig.tight_layout()
fig.savefig(output_dir / "alyawarra_answers_per_query.png", dpi=300)
plt.close(fig)

top_five_share = (
    term_counts.nlargest(5).sum() / len(facts) * 100
)
multiple_answers = (queries["answer_count"] > 1).sum()

print(f"Saved plots to: {output_dir}")
print(f"Top five terms account for {top_five_share:.2f}% of facts.")
print(
    f"Queries with multiple recorded answers: "
    f"{multiple_answers}/{len(queries)} "
    f"({multiple_answers / len(queries):.2%})"
)