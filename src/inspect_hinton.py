from pathlib import Path
import re
import pandas as pd

# Locate the raw file relative to this script.
project_root = Path(__file__).resolve().parents[1]
file_path = project_root / "data" / "raw" / "kinship" / "kinship.data"

records = []
invalid_lines = []

with file_path.open("r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        line = line.strip()

        if not line:
            continue

        # Accept relation(person1, person2), with an optional final period.
        match = re.fullmatch(
            r"(\w+)\(\s*([^,()]+)\s*,\s*([^,()]+)\s*\)\.?",
            line,
        )

        if match:
            relation, person1, person2 = match.groups()
            records.append({
                "relation": relation,
                "person1": person1.strip(),
                "person2": person2.strip(),
            })
        else:
            invalid_lines.append((line_number, line))

df = pd.DataFrame(
    records,
    columns=["relation", "person1", "person2"],
)

people = set(df["person1"]) | set(df["person2"])

print("First five records:")
print(df.head().to_string(index=False))

print("\nDataset checks:")
print("Total records:", len(df))
print("Unique people:", len(people))
print("Unique relations:", df["relation"].nunique())
print("Duplicate records:", df.duplicated().sum())
print("Missing values:")
print(df.isna().sum())

print("\nFacts per relation:")
print(df["relation"].value_counts().sort_index())

print("\nLines that could not be parsed:", len(invalid_lines))
for line_number, text in invalid_lines:
    print(f"Line {line_number}: {text}")

# Convert source facts into the direction used by our prediction task.
facts = df.rename(columns={
    "person2": "person",
    "person1": "answer",
})[["person", "relation", "answer"]]

# Save a processed copy while preserving the raw file.
processed_dir = project_root / "data" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)

facts.to_csv(processed_dir / "hinton_facts.csv", index=False)

# Count the recorded answers for each (person, relation) query.
queries = (
    facts.groupby(["person", "relation"])["answer"]
    .nunique()
    .reset_index(name="answer_count")
)

queries.to_csv(processed_dir / "hinton_queries.csv", index=False)

print("\nQuery checks:")
print("Queries with at least one recorded answer:", len(queries))

print("\nNumber of queries by answer count:")
print(queries["answer_count"].value_counts().sort_index())

print("\nQueries with multiple answers:")
print(
    queries.loc[queries["answer_count"] > 1]
    .to_string(index=False)
)

print("\nSaved hinton_facts.csv and hinton_queries.csv")