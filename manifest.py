"""Write the list of study events without their text: ids, links, hashes, kinds and times."""
import json

import events as ev
from store import ROOT

FIELDS = ["source", "id", "url", "sha256", "type", "coins", "group", "published", "time_a", "time_b", "first_receipt"]


def main() -> None:
    lines = [json.dumps({k: e[k] for k in FIELDS}, separators=(",", ":")) for e in ev.load()]
    (ROOT / "reports" / "events.jsonl").write_text("\n".join(lines) + "\n")
    print(len(lines), "announcements")


if __name__ == "__main__":
    main()
