"""Small development benchmark. Labels point to source initials and passage ordinals."""

import json
from statistics import mean

from app import demo_index

CASES = [
    ("Are user inputs used for model training?", ["A1"]),
    ("Is permission required for human review?", ["A2"]),
    ("When is model accuracy evaluated?", ["A3"]),
    ("How are malicious prompts handled?", ["A4"]),
    ("What is the log retention period?", ["P1", "O1"]),
    ("In which country are customer records stored?", ["P2"]),
    ("Which protocol supports enterprise SSO?", ["P3"]),
    ("What is the disaster recovery test cadence?", ["P4"]),
    ("How long are database backups kept?", ["P5"]),
    ("Who manages keys for stored customer data?", ["P6"]),
    ("When are service incidents reported to account owners?", ["O2"]),
    ("Do administrators require multi-factor authentication?", ["O3"]),
    ("How frequently are production access permissions reviewed?", ["O4"]),
    ("Are saved copies of the database created every day?", ["P5"]),
    ("Where are client files located?", ["P2"]),
    ("Can staff read flagged AI outputs?", ["A2"]),
    ("Do you offer a bug bounty?", []),
    ("Do you have SOC 2 certification?", []),
    ("Is there an uptime guarantee?", []),
    ("Which GPU vendor do you use?", []),
    ("How long are customer prompts retained?", []),
    ("Do you support single sign-on through OpenID Connect?", []),
    ("Are backups stored in India?", []),
    ("Do you train models on public datasets?", []),
]


def evaluate():
    idx = demo_index()
    metrics = {}
    for mode in ["bm25", "dense", "rrf", "hybrid"]:
        rr = []
        recall = []
        for q, gold in CASES:
            if not gold:
                continue
            hits = idx.search(q, mode)
            ids = [h["source"][0] + str(h["section"]) for h in hits if h["score"] > 0]
            rr.append(next((1 / r for r, id_ in enumerate(ids, 1) if id_ in gold), 0))
            recall.append(len(set(ids[:3]) & set(gold)) / len(gold))
        metrics[mode] = {
            "MRR@5": round(mean(rr), 3),
            "Recall@3": round(mean(recall), 3),
        }
    wrong = []
    for q, gold in CASES:
        expected = "Gap" if not gold else "Conflict" if len(gold) > 1 else "Draft"
        actual = idx.answer(q, False)["status"]
        if actual != expected:
            wrong.append([q, expected, actual])
    metrics["routing"] = {
        "correct": len(CASES) - len(wrong),
        "total": len(CASES),
        "errors": wrong,
    }
    return metrics


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
