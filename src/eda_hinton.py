from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parents[1]
processed_dir = project_root / "data" / "processed"
output_dir = project_root / "results" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

facts = pd.read_csv(processed_dir / "hinton_facts.csv")
queries = pd.read_csv(processed_dir / "hinton_queries.csv")

# Plot 1: Number of recorded facts for each relation.
relation_counts = facts["relation"].value_counts().sort_index()

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(relation_counts.index, relation_counts.values)

ax.bar_label(bars, padding=3)
ax.set_title("Hinton: Recorded Facts per Relation")
ax.set_xlabel("Relation")
ax.set_ylabel("Number of facts")
ax.set_ylim(0, relation_counts.max() + 3)
ax.tick_params(axis="x", rotation=45)
ax.yaxis.get_major_locator().set_params(integer=True)

fig.tight_layout()
fig.savefig(output_dir / "hinton_relation_counts.png", dpi=300)
plt.close(fig)

# Plot 2: Number of recorded answers per observed query.
answer_counts = queries["answer_count"].value_counts().sort_index()

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(
    answer_counts.index.astype(str),
    answer_counts.values,
)

ax.bar_label(bars, padding=3)
ax.set_title("Hinton: Recorded Answers per Query")
ax.set_xlabel("Number of recorded answers")
ax.set_ylabel("Number of queries")
ax.set_ylim(0, answer_counts.max() + 15)
ax.yaxis.get_major_locator().set_params(integer=True)

fig.tight_layout()
fig.savefig(output_dir / "hinton_answers_per_query.png", dpi=300)
plt.close(fig)

multiple_answers = (queries["answer_count"] > 1).sum()

print(f"Saved plots to: {output_dir}")
print(
    f"Queries with multiple recorded answers: "
    f"{multiple_answers}/{len(queries)} "
    f"({multiple_answers / len(queries):.2%})"
)