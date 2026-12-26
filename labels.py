"""Score the coin extraction against 400 announcements with labels checked against the title by rule and reading.

Batch 1 (200) was used to fix the rules. Batch 2 (200) was drawn and labelled afterwards,
and the rules were not changed after it was scored, so batch 2 is the fair number.
"""
from __future__ import annotations

import json

import events as ev
from store import ROOT, connect


def score() -> dict:
    table = ev.coin_table()
    db = connect()
    out = {}
    for batch in (1, 2):
        hit = extra = missed = absent = 0
        for item in json.loads((ROOT / "fixtures" / "coin_labels.json").read_text()):
            if item["batch"] != batch:
                continue
            found = db.execute("select title, description from versions where source=? and id=? and sha256=?",
                               [item["source"], item["id"], item["sha256"]]).fetchone()
            if found is None:  # the exchange has edited or removed it since
                absent += 1
                continue
            truth = ({ev.base_name(c) for c in item["coins"]} & set(table)) - ev.MARKET
            got = set(ev.extract(found[0] + " \n " + found[1], table))
            hit, extra, missed = hit + len(truth & got), extra + len(got - truth), missed + len(truth - got)
        out[f"batch {batch}"] = dict(right=hit, wrong=extra, missed=missed, unavailable=absent,
                                     precision=round(hit / max(hit + extra, 1), 4), recall=round(hit / max(hit + missed, 1), 4))
    return out


if __name__ == "__main__":
    report = score()
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "coin-extraction.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
