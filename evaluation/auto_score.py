import pandas as pd
import re

INPUT = "model_outputs_v2.csv"

def is_not_found(ans: str) -> bool:
    return ans.strip() == "NOT_FOUND_IN_CONTEXT"

def has_any_citation(ans: str) -> bool:
    return bool(re.search(r"\bp\.?\s*\d+\b", ans.lower()))

def main():
    df = pd.read_csv(INPUT)

    df["citation_auto_0_1"] = df["answer"].apply(
        lambda x: 1 if has_any_citation(str(x)) else 0
    )

    df["risky_no_citation"] = df.apply(
        lambda r: (not is_not_found(str(r["answer"]))) and (r["citation_auto_0_1"] == 0),
        axis=1
    )

    summary = df.groupby("model").agg(
        avg_latency=("latency_sec", "mean"),
        citation_rate=("citation_auto_0_1", "mean"),
        risky_no_citation_rate=("risky_no_citation", "mean"),
    ).reset_index()

    df.to_csv("model_outputs_scored.csv", index=False)
    summary.to_csv("model_summary.csv", index=False)

    print("Wrote: model_outputs_scored.csv")
    print("Wrote: model_summary.csv")
    print("\n=== Summary ===")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
