#!/usr/bin/env python3
"""Mechanical decision-agreement score for /stability-test run outputs.

Token Jaccard (jaccard.py) false-negatives runs that agree on every DECISION but
phrase them differently — BAYESIAN-PARITY.md §7 documents K=5 runs that "agree
semantically on decisions" scoring 0.24-0.39 lexical Jaccard. This script is the
mechanical counterpart for that failure mode: it extracts each run's decision
tokens with fixed regexes (no LLM, no judgment), then computes pairwise Jaccard
over the decision-token sets.

Extraction (fixed, stdlib re only):
  1. Verdict vocabulary — ALL-CAPS words from a fixed list (PASS, FAIL, WARN,
     STABLE, MARGINAL, UNSTABLE, BROKEN, ACHIEVED, VALID, INVALID, COMPLETE,
     INCOMPLETE, SUPPORTED, UNSUPPORTED, UNCERTAIN, VERIFIED, HALLUCINATED,
     FAITHFUL, UNFAITHFUL, WINNER, REGRESSION, INCONCLUSIVE, TIE, SIGNAL, NOISE,
     MAJOR, MINOR, CONFIRMED, REFUTED, BLOCKED, APPROVED, REJECTED, YES, NO).
     Case-sensitive: only the capitalised verdict form counts as a decision.
  2. Numbers — standalone integers/decimals (counts, scores, totals).
  Each file's matches collapse into a set; duplicates don't matter.

Scoring per pair: Jaccard over the two decision-token sets. Both sets empty ->
1.0 (nothing decided, nothing disagreed); exactly one empty -> 0.0 (one run
decided, the other did not).

When EVERY run's set is empty, no decision was extracted anywhere, so a mean of
1.0 would read as perfect agreement. The script then prints
"Mean: n/a (no decision tokens found in any run)" and exits 0. Mixed
empty/non-empty sets keep the scoring above.

SUPPLEMENTARY SCORE ONLY: no verdict bands are attached — this score never
replaces token Jaccard, never maps onto the 0.80/0.50/0.30 thresholds, and is
never a promotion-gate or ACHIEVED-bar input. Low token Jaccard with decision
agreement 1.0 diagnoses format variance, not decision variance (fix L6, not L3).

WHY THAT BAR STANDS — measured, not asserted (2026-08-02, see
`.claude/reviews/2026-08-02-loop-engineering-and-genetic-progression.md` §16 A2).
An empirical pass over committed artefacts asked whether this score is
format-INVARIANT enough to promote to a gate input. It is not, in both
directions:

  * A vocabulary miss makes a real agreement invisible. Two committed runs of
    `/condition-audit` both emit the verdict `WARN (5 issues)`
    (`.claude/regression/run-condition-audit/ab-test-20260801-175327/version-a/`
    `input-4-run-1.md:27` and `input-4-run-3.md:28`) and scored 0.8519 — while
    WARN was absent from VERDICT_WORDS, so the metric never saw the decision
    they agreed on. WARN has since been added to the list; the class of bug has
    not been eliminated, only one instance of it.
  * Numeral mass swamps the verdicts. Standalone numbers dominate real run
    files, so two outputs identical except for a PASS -> FAIL reversal score
    0.9091 on ~20 shared numerals. A full decision REVERSAL outscores a genuine
    agreement and clears 0.80.

Treat this as a diagnostic that is only meaningful when the runs under
comparison share a fixed verdict vocabulary AND emit no incidental numerals.
Widening VERDICT_WORDS improves coverage; it does not make the score safe to
gate on, because the numeral term is structural. Do not promote it.

Pure Python 3 standard library only.

Usage:
    python3 .claude/scripts/decision-agreement.py run-1.md run-2.md [run-3.md ...]
    python3 .claude/scripts/decision-agreement.py --json run-*.md   # machine-readable

--json prints a single JSON object:
    {"files": [...], "tokens": {file: [...], ...},
     "pairwise": [{"a": ..., "b": ..., "agreement": ...}, ...], "mean": ...}
When no run has any decision token, "mean" and every pairwise "agreement" are
null and the object gains "no_decision_tokens": true.
"""

import json
import re
import sys

VERDICT_WORDS = (
    "PASS|FAIL|WARN|STABLE|MARGINAL|UNSTABLE|BROKEN|ACHIEVED|VALID|INVALID|"
    "COMPLETE|INCOMPLETE|SUPPORTED|UNSUPPORTED|UNCERTAIN|VERIFIED|"
    "HALLUCINATED|FAITHFUL|UNFAITHFUL|WINNER|REGRESSION|INCONCLUSIVE|TIE|"
    "SIGNAL|NOISE|MAJOR|MINOR|CONFIRMED|REFUTED|BLOCKED|APPROVED|REJECTED|YES|NO"
)
VERDICT_RE = re.compile(r"\b(?:" + VERDICT_WORDS + r")\b")
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def die(message):
    """Print a one-line error to stderr and exit non-zero (no traceback)."""
    print("decision-agreement: error: " + message, file=sys.stderr)
    sys.exit(1)


def parse_args(argv):
    """Parse [--json] file file [file ...]. Returns (paths, as_json)."""
    as_json = False
    paths = []
    for arg in argv:
        if arg in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        elif arg == "--json":
            as_json = True
        elif arg.startswith("-"):
            die("unknown option: " + arg)
        else:
            paths.append(arg)
    if len(paths) < 2:
        die("need at least 2 files to compare\n"
            "  usage: decision-agreement.py [--json] <file1> <file2> [file3 ...]")
    return paths, as_json


def extract(path):
    """Read a file and return its decision-token set (verdict words + numbers)."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except FileNotFoundError:
        die("file not found: " + path)
    except OSError as exc:
        die("could not read file '{0}': {1}".format(path, exc.strerror or str(exc)))
    return set(VERDICT_RE.findall(text)) | set(NUMBER_RE.findall(text))


def agreement(set_a, set_b):
    """Jaccard over decision-token sets; both empty -> 1.0, one empty -> 0.0."""
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def main(argv):
    paths, as_json = parse_args(argv)
    token_sets = {path: extract(path) for path in paths}

    pairs = []
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            pairs.append({
                "a": paths[i],
                "b": paths[j],
                "agreement": agreement(token_sets[paths[i]], token_sets[paths[j]]),
            })
    no_tokens = not any(token_sets.values())
    if no_tokens:
        for pair in pairs:
            pair["agreement"] = None
        mean_score = None
    else:
        mean_score = sum(pair["agreement"] for pair in pairs) / len(pairs)

    if as_json:
        payload = {
            "files": paths,
            "tokens": {p: sorted(token_sets[p]) for p in paths},
            "pairwise": pairs,
            "mean": None if no_tokens else round(mean_score, 4),
        }
        if no_tokens:
            payload["no_decision_tokens"] = True
        print(json.dumps(payload, indent=2))
        return 0

    print("Decision-agreement score (fixed verdict vocabulary + numbers, set-based)")
    print("Files: {0}   Pairs: {1}".format(len(paths), len(pairs)))
    print("")
    for path in paths:
        tokens = sorted(token_sets[path])
        print("{0}: {1}".format(path, " ".join(tokens) if tokens else "(no decision tokens)"))
    print("")
    width = max(len(pair["a"]) + len(pair["b"]) for pair in pairs) + 4
    for pair in pairs:
        label = "{0} vs {1}".format(pair["a"], pair["b"])
        value = "n/a" if no_tokens else "{0:.4f}".format(pair["agreement"])
        print("{0:<{1}} {2}".format(label, width, value))
    print("")
    if no_tokens:
        print("Mean: n/a (no decision tokens found in any run)")
    else:
        print("Mean: {0:.4f}".format(mean_score))
    print("Supplementary score — no verdict bands; never replaces token Jaccard "
          "and never feeds a promotion gate or the ACHIEVED bar.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
