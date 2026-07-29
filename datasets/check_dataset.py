#!/usr/bin/env python3
"""
Validate ShockWave dataset files.

Reports: prompt count, language mix, uniqueness, source size, and real
input/output token counts measured by the server (no local tokenizer).

Usage:
  python3 check_dataset.py multilingual_prompt_1000.json
  python3 check_dataset.py *.json
  python3 check_dataset.py f.json --url http://localhost:8000/v1 --sample 20
  python3 check_dataset.py f.json --url http://localhost:8000/v1 --measure-output
"""

import argparse
import hashlib
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict

try:
    import requests
except ImportError:
    requests = None


def detect_lang(text):
    m = re.search(r"following\s+(\w+)\s+text", text)
    if m:
        return m.group(1)
    m = re.search(r"following\s+(\w+)\s+passage", text)
    return m.group(1) if m else "Unknown"


def load(path):
    with open(path, encoding="utf-8") as fh:
        blob = json.load(fh)
    if "data" not in blob:
        sys.exit("%s: missing top-level 'data' key" % path)
    return blob["data"]


def measure(url, model, messages, max_tokens=1):
    r = requests.post(url.rstrip("/") + "/chat/completions",
                      json={"model": model, "messages": messages,
                            "max_tokens": max_tokens},
                      timeout=300)
    r.raise_for_status()
    return r.json()["usage"]


def report(path, args):
    data = load(path)
    total = len(data)
    print("\n" + "=" * 62)
    print("FILE: %s" % path)
    print("=" * 62)
    print("%-28s | %d" % ("Total prompts", total))
    if total == 0:
        print("  EMPTY FILE")
        return

    # ---- schema ----
    bad = 0
    for rec in data:
        p = rec.get("payload", {})
        msgs = p.get("messages")
        if not msgs or not isinstance(msgs, list):
            bad += 1
        elif msgs[-1].get("role") != "user" or not msgs[-1].get("content"):
            bad += 1
    print("%-28s | %s" % ("Schema errors", bad if bad else "none"))

    # ---- uniqueness ----
    hashes = [hashlib.sha1(r["payload"]["messages"][-1]["content"]
                           .encode("utf-8")).hexdigest() for r in data]
    counts = Counter(hashes)
    uniq = len(counts)
    dupes = total - uniq
    worst = counts.most_common(1)[0][1]
    print("%-28s | %d  (%.1f%%)" % ("Unique prompts", uniq, 100.0 * uniq / total))
    print("%-28s | %d" % ("Duplicate prompts", dupes))
    print("%-28s | %d" % ("Max repeats of one prompt", worst))

    # ---- language mix + source size ----
    by_lang = defaultdict(list)
    for rec in data:
        content = rec["payload"]["messages"][-1]["content"]
        by_lang[detect_lang(content)].append(rec)

    print("\nLANGUAGE MIX")
    print("-" * 62)
    print("%-10s | %7s | %6s | %s" % ("Language", "count", "share", "src chars (min/avg/max)"))
    print("-" * 62)
    for lang, recs in sorted(by_lang.items(), key=lambda kv: -len(kv[1])):
        sizes = [len(r["payload"]["messages"][-1]["content"]) for r in recs]
        print("%-10s | %7d | %5.1f%% | %d / %d / %d"
              % (lang, len(recs), 100.0 * len(recs) / total,
                 min(sizes), int(st.mean(sizes)), max(sizes)))

    # ---- declared max_tokens ----
    mt = Counter(r["payload"].get("max_tokens") for r in data)
    print("\n%-28s | %s" % ("Declared max_tokens",
                            ", ".join("%s x%d" % (k, v) for k, v in mt.items())))

    # ---- measured tokens ----
    if not args.url:
        print("\n(no --url given: input/output token counts not measured)")
        return
    if requests is None:
        print("\n(requests not installed: pip install requests)")
        return

    print("\nMEASURED TOKENS  (server: %s, model: %s)" % (args.url, args.model))
    print("-" * 62)
    print("%-10s | %-22s | %s" % ("Language", "input tokens", "output tokens"))
    print("%-10s | %-22s | %s" % ("", "min / avg / max", "min / avg / max"))
    print("-" * 62)

    grand_in, grand_out = [], []
    for lang, recs in sorted(by_lang.items(), key=lambda kv: -len(kv[1])):
        step = max(1, len(recs) // args.sample)
        picks = recs[::step][:args.sample]
        ins, outs = [], []
        for rec in picks:
            msgs = rec["payload"]["messages"]
            try:
                u = measure(args.url, args.model, msgs, 1)
                ins.append(u["prompt_tokens"])
            except Exception as exc:
                print("  %s: input probe failed (%s)" % (lang, exc))
                break
            if args.measure_output:
                try:
                    u = measure(args.url, args.model, msgs,
                                rec["payload"].get("max_tokens", 1000))
                    outs.append(u["completion_tokens"])
                except Exception as exc:
                    print("  %s: output probe failed (%s)" % (lang, exc))
        if not ins:
            continue
        grand_in += ins
        grand_out += outs
        in_s = "%d / %d / %d" % (min(ins), int(st.mean(ins)), max(ins))
        out_s = ("%d / %d / %d" % (min(outs), int(st.mean(outs)), max(outs))
                 if outs else "not measured")
        print("%-10s | %-22s | %s  (n=%d)" % (lang, in_s, out_s, len(ins)))

    if grand_in:
        print("-" * 62)
        print("%-10s | %-22s | %s"
              % ("ALL",
                 "%d / %d / %d" % (min(grand_in), int(st.mean(grand_in)),
                                   max(grand_in)),
                 ("%d / %d / %d" % (min(grand_out), int(st.mean(grand_out)),
                                    max(grand_out))
                  if grand_out else "not measured")))
        drift = st.mean(grand_in) - args.target
        print("\n%-28s | %d" % ("Target input tokens", args.target))
        print("%-28s | %+.0f  (%.1f%%)"
              % ("Mean drift from target", drift,
                 100.0 * drift / args.target))
        if abs(drift) > args.target * 0.05:
            print("\n  NOTE: >5%% off target. Scale the per-language 'chars'")
            print("        value in the generator by target/measured and re-run.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--url", help="e.g. http://localhost:8000/v1")
    ap.add_argument("--model", default="llama-3.3-70b-instruct")
    ap.add_argument("--sample", type=int, default=10,
                    help="prompts probed per language (default 10)")
    ap.add_argument("--target", type=int, default=1000,
                    help="intended input tokens (default 1000)")
    ap.add_argument("--measure-output", action="store_true",
                    help="also generate real completions (SLOW)")
    args = ap.parse_args()
    for path in args.files:
        report(path, args)
    print()


if __name__ == "__main__":
    main()
