"""Offline, deterministic, format-based EM. Store final text for later regrading."""
import csv
import re
import unicodedata

import pyarrow.parquet as pq

from inputs import SIZES

CHOICE = {
    "date_understanding", "disambiguation_qa", "geometric_shapes", "hyperbaton",
    "movie_recommendation", "penguins_in_a_table", "reasoning_about_colored_objects",
    "ruin_names", "salient_translation_error_detection", "snarks", "temporal_sequences",
    *(f"{stem}_{num}_objects" for stem in ("logical_deduction", "tracking_shuffled_objects")
      for num in ("three", "five", "seven")),
}


def last_box(text):
    """The last balanced LaTeX box, including any nested groups inside it."""
    hits = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not hits:
        return None
    start = hits[-1].end()
    depth = 1
    for end in range(start, len(text)):
        if text[end - 1] == "\\":
            continue
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
            if depth == 0:
                return text[start:end].strip()
    return None


def references(data):
    gold = {}
    with (data / "verified.csv").open(encoding="utf-8-sig") as f:
        for i, row in enumerate(csv.DictReader(f)):
            gold[f"simpleqa/{i}"] = row["answer"]
    for path in sorted((data / "bbh").glob("*.parquet")):
        answers = pq.read_table(path, columns=["target"])["target"].to_pylist()
        for i, answer in enumerate(answers):
            gold[f"bbh/{path.stem}/{i}"] = answer
    solutions = pq.read_table(data / "math-test.parquet", columns=["solution"])["solution"]
    for i, sol in enumerate(solutions.to_pylist()):
        gold[f"math/{i}"] = last_box(sol)
    if len(gold) != sum(SIZES.values()) or not all(gold.values()):
        raise ValueError("Missing reference answer")
    return gold


def normalize(key, text):
    s = unicodedata.normalize("NFC", text).strip().replace("−", "-")
    s = s.strip("$").strip()
    if key.startswith("math/"):
        s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
        s = s.replace(r"\left", "").replace(r"\right", "")
        s = s.replace(r"\,", "").replace(r"\!", "")
        return re.sub(r"\s+", "", s)
    s = " ".join(s.casefold().split()).rstrip(".").strip()
    if key.startswith("bbh/"):
        task = key.split("/")[1]
        if task in CHOICE:
            m = re.fullmatch(r"\(?([a-z])\)?", s)
            return m[1] if m else s
        if task == "dyck_languages":
            return s.replace(" ", "")
    return s


def extract(key, text):
    s = text.strip()
    if not s:
        return ""
    if key.startswith("math/"):
        return last_box(s) or ""
    # Restrict extraction to the final answer. Never search thought tokens or
    # score by looking for a reference anywhere in the assistant's prose.
    if key.startswith("bbh/"):
        s = re.split(r"(?i)\b(?:so\s+)?(?:the\s+)?(?:final\s+)?answer\s*(?:is\b\s*:?|:)", s)[-1]
    s = re.sub(r"(?i)^\s*(?:final answer|answer|a)\s*:\s*", "", s).strip()
    s = s.replace("**", "").strip()
    if s.startswith(r"\boxed{") or s.startswith(r"$\boxed{"):
        s = last_box(s) or ""
    return s.strip()


def grade(rows, tok, gold):
    for row in rows:
        pos = row["think_end"]
        answer = "" if pos is None else tok.decode(row["ids"][pos + 1:],
                                                   skip_special_tokens=True).strip()
        key = row["id"]
        pred = extract(key, answer)
        row.update(answer=answer, prediction=pred, reference=gold[key],
                   correct=bool(row["complete"] and pred and
                                normalize(key, pred) == normalize(key, gold[key])))
