from pathlib import Path
import re
import pandas as pd

project_root = Path(__file__).resolve().parents[1]
file_path = project_root / "data" / "raw" / "alyawarra_kin.db"

records = []
invalid_lines = []

with file_path.open("r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        line = line.strip()

        if not line:
            continue

        match = re.fullmatch(
            r"R\(\s*(Term\d+)\s*,\s*(Person\d+)\s*,\s*(Person\d+)\s*\)\.?",
            line,
        )

        if match:
            relation, person, answer = match.groups()
            records.append({
                "person": person,
                "relation": relation,
                "answer": answer,
            })
        else:
            invalid_lines.append((line_number, line))

facts = pd.DataFrame(
    records,
    columns=["person", "relation", "answer"],
)

people = set(facts["person"]) | set(facts["answer"])

print("First five records:")
print(facts.head().to_string(index=False))

print("\nDataset checks:")
print("Total records:", len(facts))
print("Unique people:", len(people))
print("Unique relations:", facts["relation"].nunique())
print("Duplicate records:", facts.duplicated().sum())
print("Self-relations:", (facts["person"] == facts["answer"]).sum())

print("\nMissing values:")
print(facts.isna().sum())

print("\nLines that could not be parsed:", len(invalid_lines))
for line_number, text in invalid_lines[:10]:
    print(f"Line {line_number}: {text}")

# Sort terms numerically: Term2 comes before Term10.
term_order = sorted(
    facts["relation"].unique(),
    key=lambda term: int(term.removeprefix("Term")),
)

print("\nFacts per relation:")
print(facts["relation"].value_counts().reindex(term_order))

# Check whether an ordered pair has multiple different recorded terms.
pair_counts = (
    facts.groupby(["person", "answer"])["relation"]
    .nunique()
)

possible_pairs = len(people) * (len(people) - 1)

print("\nPerson-pair checks:")
print("Observed ordered pairs:", len(pair_counts))
print("Possible ordered pairs excluding self:", possible_pairs)
print("Pairs with multiple different terms:", (pair_counts > 1).sum())

# Count distinct answers to each observed query.
queries = (
    facts.groupby(["person", "relation"])["answer"]
    .nunique()
    .reset_index(name="answer_count")
)

print("\nQuery checks:")
print("Queries with at least one recorded answer:", len(queries))
print("Median recorded answers per query:", queries["answer_count"].median())
print("Maximum recorded answers per query:", queries["answer_count"].max())

print("\nNumber of queries by answer count:")
print(queries["answer_count"].value_counts().sort_index())

# Stop before saving if parsing or duplicate checks reveal problems.
if invalid_lines:
    raise ValueError("Inspect unparsed lines before saving processed data.")

if facts.duplicated().any():
    raise ValueError("Inspect duplicate facts before saving processed data.")

processed_dir = project_root / "data" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)

facts.to_csv(processed_dir / "alyawarra_facts.csv", index=False)
queries.to_csv(processed_dir / "alyawarra_queries.csv", index=False)

print("\nSaved alyawarra_facts.csv and alyawarra_queries.csv")