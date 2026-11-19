#!/usr/bin/env python3
"""
Check that, for every i, ".".join(jsonl[i]["name"]) == json_strings[i],
and that both files contain the same number of entries.

Usage:
    python check_equivalence.py data.jsonl strings.json
    python check_equivalence.py data.jsonl strings.json --max-report 20
"""

import argparse
import json
import sys


def load_strings(path):
    """Load the strings from the JSON file.

    The file is expected to be a single JSON object (dict) whose values are
    strings, taken in file order. A top-level list of strings is also accepted.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        values = list(data.values())  # dicts preserve insertion order
    elif isinstance(data, list):
        values = data
    else:
        sys.exit(f"Unexpected top-level JSON type in {path}: {type(data).__name__}")

    for i, v in enumerate(values):
        if not isinstance(v, str):
            sys.exit(f"Entry {i} in {path} is not a string (got {type(v).__name__}).")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jsonl_path", help="Path to the .jsonl file")
    parser.add_argument("json_path", help="Path to the .json file")
    parser.add_argument("--field", default="name", help="Field holding the list of strings (default: name)")
    parser.add_argument("--sep", default=".", help="Separator used when joining the list (default: a period)")
    parser.add_argument("--max-report", type=int, default=10, help="Max mismatches to print (default: 10)")
    args = parser.parse_args()

    strings = load_strings(args.json_path)
    n_strings = len(strings)

    n_jsonl = 0
    n_mismatch = 0
    n_bad_lines = 0

    with open(args.jsonl_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue  # skip blank lines

            try:
                obj = json.loads(line)
                names = obj[args.field]
                if not isinstance(names, list) or not all(isinstance(s, str) for s in names):
                    raise TypeError(f"'{args.field}' is not a list of strings")
                joined = args.sep.join(names)
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                n_bad_lines += 1
                if n_bad_lines <= args.max_report:
                    print(f"[line {line_no}] could not parse: {e}")
                n_jsonl += 1
                continue

            i = n_jsonl  # zero-based index of this object
            if i < n_strings and joined != strings[i]:
                n_mismatch += 1
                if n_mismatch <= args.max_report:
                    print(f"[index {i}, line {line_no}] MISMATCH")
                    print(f"    joined : {joined!r}")
                    print(f"    json   : {strings[i]!r}")
            n_jsonl += 1

    print()
    print(f"JSONL objects : {n_jsonl}")
    print(f"JSON strings  : {n_strings}")

    ok = True
    if n_jsonl != n_strings:
        ok = False
        print(f"COUNT MISMATCH: {n_jsonl} objects vs {n_strings} strings")
    if n_mismatch:
        ok = False
        print(f"CONTENT MISMATCHES: {n_mismatch} (compared over first {min(n_jsonl, n_strings)} entries)")
    if n_bad_lines:
        ok = False
        print(f"UNPARSEABLE JSONL LINES: {n_bad_lines}")

    if ok:
        print("OK: all entries match and counts are equal.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
