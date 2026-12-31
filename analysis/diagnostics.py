import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rehab.metrics import softmax
from rehab.supplement import protocol as p, report


def regression(y, neural, tree):
    x, z = neural.ravel() - y, tree.ravel() - y
    return float(np.mean((x * z > 0) & (np.abs(z) > np.abs(x))))


def predictions(tasks, root, receipts):
    expected = p.cells(tasks)
    banks = defaultdict(dict)
    for jid, receipt in receipts.items():
        j = receipt["job"]
        if j["stage"] == "P0":
            side = "shared" if j["lib"] == "all" else "separate"
            key = (side, j["rep"], j["member"])
        elif j["stage"] == "P1":
            key = ("tree", j["split"])
        else:
            continue
        path = root / "jobs" / jid / "predictions.npz"
        p.require(p.digest(path) == receipt["sha256"], jid + " prediction mismatch")
        block = report.fetch(path, p.job_cells(tasks, j), tasks, j["stage"])
        report.update(banks[key], block)
    for m in p.MEMBERS:
        path = p.archived(f"E1-m{m}")[0]
        report.update(banks["shared", 0, m], report.fetch(path, expected, tasks, "P0"))
    nets = {
        (side, r): report.ensemble([banks[side, r, m] for m in p.MEMBERS], expected)
        for side in ("shared", "separate")
        for r in p.ROUNDS
    }
    return nets, banks["tree", "lib"], banks["tree", "task"]


def summarize(tasks, nets, wide, local):
    rows = {}
    for t, a in tasks.items():
        fields = defaultdict(list)
        for (side, _), bank in nets.items():
            prefix = "" if side == "shared" else "separate_"
            for k, mask in enumerate(a.test):
                index = t, k
                x, z = bank[index], local[index]
                y = a.y[mask].ravel()
                for name, tree in (("neural", None), ("dataset", wide[index]), ("task", z)):
                    for metric, value in report.metric(a, k, x, tree).items():
                        fields[prefix + name + "_" + metric].append(value)
                    if 1 < a.c < x.shape[1]:
                        for metric, value in report.metric(a, k, x[:, :a.c], tree).items():
                            fields[prefix + "normalized_" + name + "_" + metric].append(value)
                if side != "shared":
                    continue
                if a.c == 1:
                    fields["same_sign_larger_tree_error"].append(regression(y, x, z))
                else:
                    prob = softmax(x)[:, :a.c]
                    fields["task_class0_fraction"].append(np.mean((prob + z).argmax(1) == 0))
        row = {field: report.average(values) for field, values in fields.items()}
        row["test_sizes"] = a.test.sum(1).tolist()
        row["training_sizes"] = [len(ix) for ix in a.train]
        if a.c > 1:
            row["class_counts"] = np.bincount(a.y.astype(int), minlength=a.c).tolist()
        rows[t] = row
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = p.OUTPUT / "supplement"
    latest = p.read(root / "latest.json")
    folder = root / "reports" / latest["report"]
    audit = folder / "audit.json"
    p.require(latest["status"] == "verified" and p.digest(audit) == latest["audit_sha256"],
              "run the supplement audit first")
    receipts = p.read(folder / "receipts.json")
    p.require(p.key(receipts) == p.read(audit)["receipt_digest"], "receipt mismatch")
    tasks = p.load_tasks()
    rows = summarize(tasks, *predictions(tasks, root, receipts))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(rows, stream, indent=2, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
