"""Tổng hợp benchmark, điểm hòa vốn và bootstrap ghép cặp theo câu hỏi.

Không gọi API. Chạy sau benchmark: python -m tools.analyze_benchmark
"""
import json
import math
from collections import defaultdict

import numpy as np

from kb import config


def main():
    """Kiểm tra đủ 150 cặp, tính các thống kê từ dữ liệu gốc và lưu JSON để đối chiếu."""
    path = config.OUT / "bench_results.jsonl"
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        latest[row["system"], row["id"]] = row
    questions = json.loads((config.DATA / "questions.json").read_text(encoding="utf-8"))
    ids = [q["id"] for q in questions]
    systems = ["closed_book", "flat", "agentic", "wiki", "graph", "hybrid"]
    assert set(latest) == {(s, q) for s in systems for q in ids}, "Benchmark chưa đủ 150 cặp"
    assert all(r["error"] is None for r in latest.values()), "Còn lỗi hệ thống"
    by_system = defaultdict(list)
    for row in latest.values():
        by_system[row["system"]].append(row)
    summary = {}
    for system, rows in by_system.items():
        # Cả hai tầng dùng cùng model/giá trong lượt này. Tính từ token để tránh
        # mất độ chính xác do cost_usd của mỗi dòng đã làm tròn 5 chữ số.
        costs = []
        for r in rows:
            prices = list(r["price"].values())
            assert prices and all(p == prices[0] for p in prices)
            pin, pout = prices[0]
            costs.append((r["input_tokens"] * pin + r["output_tokens"] * pout) / 1e6)
        recalls = [r["recall"] for r in rows if r["recall"] is not None]
        summary[system] = {
            "accuracy": sum(r["score"] for r in rows) / len(rows),
            "mean_recall": sum(recalls) / len(recalls),
            "mean_cost_usd": sum(costs) / len(costs),
            "mean_input_tokens": sum(r["input_tokens"] for r in rows) / len(rows),
            "mean_output_tokens": sum(r["output_tokens"] for r in rows) / len(rows),
            "calls": sum(r["calls"] for r in rows),
            "cached_calls": sum(r.get("cached_calls", 0) for r in rows),
            "accuracy_by_type": {t: sum(r["score"] for r in rows if r["type"] == t) / sum(r["type"] == t for r in rows)
                                 for t in sorted({r["type"] for r in rows})},
        }
    costs = json.loads((config.OUT / "index_costs.json").read_text(encoding="utf-8"))
    breakeven = {}
    for system, index in (("wiki", "wiki"), ("graph", "graph"), ("hybrid", "graph")):
        saving = summary["flat"]["mean_cost_usd"] - summary[system]["mean_cost_usd"]
        breakeven[system] = {"index_cost_usd": costs[index]["cost_usd"], "saving_per_question_usd": saving,
                             "questions": math.ceil(costs[index]["cost_usd"] / saving) if saving > 0 else None}
    rng = np.random.default_rng(17)
    samples = rng.integers(0, len(ids), size=(1000, len(ids)))
    bootstrap = {}
    for system in ("agentic", "wiki", "graph", "hybrid"):
        diff = np.array([latest[system, q]["score"] - latest["flat", q]["score"] for q in ids])
        low, high = np.quantile(diff[samples].mean(axis=1), [.025, .975])
        bootstrap[system + "-flat"] = {"difference": float(diff.mean()), "ci95": [float(low), float(high)]}
    manual_keys = [("flat", "q01"), ("graph", "q06"), ("wiki", "q11"), ("agentic", "q14"), ("closed_book", "q24")]
    manual = [{"system": s, "id": q, "question": next(x["question"] for x in questions if x["id"] == q),
               "expected": next(x["expected"] for x in questions if x["id"] == q),
               "answer": latest[s,q]["answer"], "judge_score": latest[s,q]["score"], "judge_reason": latest[s,q]["reason"]}
              for s,q in manual_keys]
    output = {"rows": len(latest), "summary": summary, "breakeven": breakeven,
              "paired_bootstrap": {"seed":17,"iterations":1000,"comparisons":bootstrap},
              "manual_review_inputs":manual}
    (config.OUT / "part7_analysis.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
