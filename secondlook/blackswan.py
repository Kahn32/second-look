"""Converter: BlackSwanSuite-MCQ validation JSONL -> local schema (secondlook.data).

Mapping VERIFIED against the real file (1793 rows; keys q_id,set,video_id,task,preevent_file_name,
event_file_name,postevent_file_name,default_question,mcq_options,mcq_gt_option,difficulty,
original_oops_video). Only Detective rows are kept. event path, difficulty and source-video name
are dropped (never reach the router).
"""
import json
from pathlib import Path


def convert(src: Path, out: Path, root: Path):
    rows, skipped = [], {"non_detective": 0, "bad": 0}
    for line in src.read_text().splitlines():
        r = json.loads(line)
        if r["set"] != "val":
            raise ValueError("only the labeled validation split is allowed")
        if r["task"] != "Detective":
            skipped["non_detective"] += 1; continue
        pre, post = r["preevent_file_name"], r["postevent_file_name"]
        if r["event_file_name"] or not (root / pre).is_file() or not (root / post).is_file() \
                or len(r["mcq_options"]) != 3 or r["mcq_gt_option"] not in (0, 1, 2):
            skipped["bad"] += 1; continue
        rows.append({"video_id": f"bs{r['video_id']}", "question_id": f"bs{r['q_id']}", "task": "detective",
                     "pre_path": pre, "post_path": post, "question": r["default_question"],
                     "choices": list(r["mcq_options"]), "correct_index": r["mcq_gt_option"]})
    out.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    return len(rows), skipped


if __name__ == "__main__":
    import sys
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "data/blackswan/BlackSwanSuite_MCQ_Val.jsonl")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "data/blackswan/detective_val.jsonl")
    print(convert(src, out, src.parent))  # segment files live next to the source JSONL
