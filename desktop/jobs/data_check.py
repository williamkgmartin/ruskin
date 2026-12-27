#!/usr/bin/env python3
"""Check a dataset when it is picked: {"path"} on stdin. Runs in Ruskin's environment and uses Ruskin's own row rules.

Ruskin stops at the first bad row, hours later if the job was queued. So bad rows are left out here and the job gets a
clean copy: {"path", "examples", "skipped", "problem", "held_out", "sample": {"prompt", "reply"}}.
"""
import csv, hashlib, io, json, os, sys
from pathlib import Path

from jobs import ROOT, linux_path


def rows(p):
    """(place, row or an exception) for each row of the file."""
    kind = p.suffix.lower()
    if kind == ".parquet":
        import pyarrow.parquet as pq
        for i, r in enumerate(pq.read_table(p).to_pylist(), 1):
            yield f"Row {i}", r
        return
    raw = p.read_bytes()
    try:
        text = raw.decode("utf-8-sig")  # Windows programs like to put a mark in front
    except UnicodeDecodeError:
        text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "cp1252", "replace")
    if kind == ".csv":
        for i, r in enumerate(csv.DictReader(io.StringIO(text, newline="")), 1):
            yield f"Row {i}", {(k or "").strip().lower(): v or "" for k, v in r.items() if k is not None}
        return
    if kind == ".json" and text.lstrip().startswith("["):
        for i, r in enumerate(json.loads(text), 1):
            yield f"Example {i}", r
        return
    for n, line in enumerate(text.split("\n"), 1):
        if line.strip():
            try:
                yield f"Line {n}", json.loads(line)
            except ValueError:
                yield f"Line {n}", ValueError("not valid JSON")


def main(req):
    from ruskin.data import _normalize_row
    p = Path(linux_path(req["path"]))
    if not p.is_file():
        return {"error": "File not found."}
    good, skipped, problem = [], 0, None
    for place, row in rows(p):
        try:
            if isinstance(row, Exception):
                raise row
            row = _normalize_row(row, "")
            for m in row["messages"]:
                if not isinstance(m["content"], str) or (m["role"] == "assistant" and not m["content"].strip()):
                    raise ValueError("empty reply" if m["role"] == "assistant" else "not text")
            good.append(row)
        except Exception as e:
            skipped += 1
            problem = problem or f"{place}: {str(e).lstrip(': ') or type(e).__name__}"
    if not good:
        return {"error": f"No usable examples. {problem or 'The file is empty.'}"}
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in good).encode("utf-8", "replace")
    dst = ROOT / "data" / f"{hashlib.sha256(body).hexdigest()[:16]}.jsonl"  # the name jobs.keep_file would give it
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
        tmp.write_bytes(body)
        os.replace(tmp, dst)
    turns = good[0]["messages"]
    return {"path": str(dst), "examples": len(good), "skipped": skipped, "problem": problem,
            "held_out": min(64, len(good) // 10),  # ruskin train's own split
            "sample": {"prompt": next((m["content"] for m in turns if m["role"] == "user"), "")[:400], "reply": turns[-1]["content"][:400]}}


if __name__ == "__main__":
    try:
        result = main(json.load(sys.stdin))
    except (OSError, ValueError, csv.Error) as e:
        result = {"error": f"Cannot read this file: {e}"}
    print(json.dumps(result))
    sys.exit("error" in result)
