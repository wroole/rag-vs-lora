"""
Spider translation EN -> RU/SK (multilingual part of the thesis), the same pipeline as translate_hotpotqa.py.

Only the questions are translated. SQL, database schemas, table/column names and the values stored in
the databases stay unchanged, so the same reference SQL is correct for every language.

How the values are kept:
  * Every string value of the SQL ('France', "%Smith%") that is written in the English question is replaced
    by a placeholder {V1}, {V2}... before translation and put back after it.
    'Show singers from France' -> 'Show singers from {V1}' -> 'Покажите певцов из {V1}' -> 'Покажите певцов из France'
  * The translation must keep every placeholder exactly once, and every number of the English question.

Stages (each stage is one big batched LLM call, results cached by prompt hash):
  1. questions with placeholders (+ up to 2 retry prompts for outputs that fail the checks)
  2. check: the translated question is translated back to English and must be close to the original
     (a wrong translation is dropped and replaced from the pool)

A sample is kept only if it passes in every language, so EN/RU/SK contain the same questions.

Usage (from this folder):
  sbatch run_translate_spider.sh                     # full run as a PERUN job (recommended)
  python translate_spider.py                         # validation (all 1034) + train pool 1500, keep 1000 each
  python translate_spider.py --limit 20              # quick test (not installed)
  python translate_spider.py --backend echo --limit 20   # no GPU, pipeline check only

Output:
  data/{en,ru,sk}/spider.csv   final files: columns split, id, db_id, question, query; both splits;
                               the same ids, db_id and SQL in the same order in every language.
                               Written only after a full run when all final checks pass.
                               Old data/{lang}/spider_*.csv files are moved to <out>/old_data/, not deleted.
  <out>/{en,ru,sk}/spider.csv  the same files, always written
  <out>/spider_report.md       counts, drop reasons, checks, examples
  <out>/spider_parallel_view.csv  EN | RU | SK side by side + back-translations + SQL, for reading in Excel
  <out>/spider_dropped.csv     dropped questions with the reason and the model output
"""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import argparse, csv, json, re, shutil, sys

try:
    HERE = Path(__file__).resolve().parent
except NameError:  # inside a notebook
    HERE = Path.cwd().resolve()
sys.path.insert(0, str(HERE))
import translate_hotpotqa as hq  # shared parts: model, cache, checks (Translator, Cache, plausible, ...)

parser = argparse.ArgumentParser(description="Translate Spider questions into the languages from config.LANGS")
parser.add_argument("--backend", choices=["vllm", "hf", "echo"], default="vllm")
parser.add_argument("--n-samples", type=int, default=1500, help="pool: first N questions of each split (validation has 1034)")
parser.add_argument("--keep", type=int, default=1000, help="use the first K questions of each split that pass all checks")
parser.add_argument("--limit", type=int, default=None, help="use only the first N questions of each split (tests)")
parser.add_argument("--out", type=Path, default=hq.ROOT / "data" / "translate_claude")
parser.add_argument("--chunk", type=int, default=4096)
parser.add_argument("--hf-batch", type=int, default=32)
parser.add_argument("--gpu-mem", type=float, default=0.90)
parser.add_argument("--max-model-len", type=int, default=4096)
parser.add_argument("--no-install", action="store_true", help="do not write data/{en,ru,sk}/spider.csv")
args, _ = parser.parse_known_args()
for name in ("backend", "chunk", "hf_batch", "gpu_mem", "max_model_len", "limit"):
    setattr(hq.args, name, getattr(args, name))  # the shared code reads its settings from hq.args

cfg = hq.cfg
LANGS = hq.LANGS
N = min(args.limit, args.n_samples) if args.limit else args.n_samples
SPLITS = {"validation": f"validation[:{N}]", "train": f"train[:{N}]"}
OUT = args.out
CACHE_FILE = OUT / "cache" / f"spider_{args.backend}_{hq.MODEL.replace('/', '__')}.jsonl"
FINAL_NAME = "spider.csv"
FIELDS = ["split", "id", "db_id", "question", "query"]
PLACEHOLDER_RE = re.compile(r"\{V(\d+)\}")


# ----------------------------------------------------------------------------- values

def sql_values(query):
    """String values of the SQL: 'France' -> France, '%Smith%' -> Smith."""
    values = []
    for single, double in re.findall(r"'((?:[^']|'')*)'|\"([^\"]*)\"", query):
        value = (single or double).replace("''", "'").strip("% ")
        if value and value not in values:
            values.append(value)
    return values


def with_placeholders(question, query):
    """Replace the SQL values written in the question by {V1}, {V2}... Returns (text, {placeholder: original text})."""
    found = {}
    text = question
    for value in sorted(sql_values(query), key=len, reverse=True):  # longest first: 'New York City' before 'York'
        pattern = re.compile((r"(?<!\w)" if value[0].isalnum() else "") + re.escape(value) + (r"(?!\w)" if value[-1].isalnum() else ""), re.IGNORECASE)
        match = pattern.search(text)
        if not match:
            continue
        placeholder = "{V%d}" % (len(found) + 1)
        found[placeholder] = match.group(0)
        text = pattern.sub(placeholder, text)
    return text, found


def restore(text, values):
    for placeholder, value in values.items():
        text = text.replace(placeholder, value)
    return text


def numbers(text):
    return Counter(re.findall(r"\d+(?:\.\d+)?", text))


# ----------------------------------------------------------------------------- prompts

def question_prompts(text, lang):
    name = LANGS[lang]
    not_czech = ", not in Czech" if lang == "sk" else ""
    keep = "Keep the placeholders like {V1} exactly as they are, do not translate them. " if PLACEHOLDER_RE.search(text) else ""
    return [
        f"Translate the question from English into {name}. {keep}Return only the translated question.\n\n{text}",
        f"Translate the whole question from English into {name}{not_czech}. {keep}"
        f"Return only the translated question, in one line.\n\n{text}",
        f"You are a professional translator. Translate this English database question into fluent {name}{not_czech}. "
        f"{keep}Output only the {name} question, nothing else.\n\nEnglish: {text}",
    ]


def question_ok(source, target, lang):
    """Shared checks + every placeholder exactly as often as in the source + the numbers of the source."""
    if not hq.plausible(source, target, lang):
        return False
    if Counter(PLACEHOLDER_RE.findall(target)) != Counter(PLACEHOLDER_RE.findall(source)):
        return False
    source_numbers, target_numbers = numbers(PLACEHOLDER_RE.sub("", source)), numbers(PLACEHOLDER_RE.sub("", target))
    return all(target_numbers[n] >= c for n, c in source_numbers.items())


def translate_with_retries(cache, items, name, stats):
    """items: {key: (prompt variants, source, lang, max_tokens)} -> ({key: text or None}, {key: last output})."""
    accepted, last_output, pending, attempt = {key: None for key in items}, {}, list(items), 0
    while pending:
        requests, request_keys = [], {}
        for key in pending:
            prompts, source, _, max_tokens = items[key]
            if attempt < len(prompts):
                r = hq.request(prompts[attempt], max_tokens, source)
                requests.append(r)
                request_keys[key] = r["key"]
        if not requests:
            break
        outputs = cache.run(requests, name if attempt == 0 else f"{name} (retry {attempt})")
        still = []
        for key, request_key in request_keys.items():
            _, source, lang, _ = items[key]
            record = outputs[request_key]
            line = hq.first_line(record["text"])
            last_output[key] = record["text"][:500]
            if record["ok"] and question_ok(source, line, lang):
                accepted[key] = line
                stats[f"retry_question_attempt{attempt}_{lang}"] += 1
            else:
                still.append(key)
        pending = still
        attempt += 1
    return accepted, last_output


def back_agrees(question_en, back):
    """The back-translation must be close to the English question (paraphrases are fine, a different question is not)."""
    en, back = hq.normalize_answer(question_en), hq.normalize_answer(back)
    return hq.token_f1(en, back) >= 0.4 or hq.fuzz.token_set_ratio(en, back) >= 70


# ----------------------------------------------------------------------------- pipeline

def load_samples():
    from datasets import load_dataset
    return {split: list(load_dataset("xlangai/spider", split=spec)) for split, spec in SPLITS.items()}


def main():
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    data = load_samples()
    samples = [(split, f"{split}_{index:04d}", sample) for split, rows in data.items() for index, sample in enumerate(rows)]
    cache = hq.Cache(CACHE_FILE)
    stats = Counter()

    prepared = {}
    for i, (_, _, sample) in enumerate(samples):
        text, values = with_placeholders(sample["question"].strip(), sample["query"])
        prepared[i] = (text, values)
        stats["questions_with_values"] += bool(values)
        stats["values_total"] += len(values)

    # ---- stage 1: questions
    items = {
        (lang, i): (question_prompts(text, lang), text, lang, len(text) + 64)
        for lang in LANGS for i, (text, _) in prepared.items()
    }
    translated, last_output = translate_with_retries(cache, items, "1/2 questions", stats)

    # ---- stage 2: back-translation check
    results, requests, back_keys = {}, [], {}
    for (lang, i), text in translated.items():
        if text is None:
            results[lang, i] = {"reason": "bad_translation", "output": last_output.get((lang, i), "")}
            continue
        question = restore(text, prepared[i][1])
        results[lang, i] = {"question": question}
        prompt = f"Translate the {LANGS[lang]} text into English. Return only the translation.\n\n{question}"
        r = hq.request(prompt, len(question) + 64, samples[i][2]["question"].strip())
        back_keys[lang, i] = r["key"]
        requests.append(r)
    outputs = cache.run(requests, "2/2 check (back-translation)")
    for (lang, i), key in back_keys.items():
        record = outputs[key]
        back = hq.first_line(record["text"])
        results[lang, i]["back"] = back
        question_en = samples[i][2]["question"].strip()
        if not (record["ok"] and back_agrees(question_en, back)):
            results[lang, i] = {"reason": "back_translation_differs", **results[lang, i]}
        else:
            stats[f"back_f1_sum_{lang}"] += hq.token_f1(hq.normalize_answer(question_en), hq.normalize_answer(back))

    # ---- assemble: kept only if fine in every language, then the first --keep of each split
    rows = {(lang, split): [] for lang in ["en", *LANGS] for split in SPLITS}
    dropped = []
    for i, (split, sample_id, sample) in enumerate(samples):
        reasons = {lang: results[lang, i]["reason"] for lang in LANGS if "reason" in results[lang, i]}
        if reasons:
            for lang, reason in reasons.items():
                stats[f"drop_{lang}_{reason}"] += 1
            dropped.append({
                "id": sample_id, "split": split, "question_en": sample["question"].strip(),
                **{f"reason_{lang}": reasons.get(lang, "") for lang in LANGS},
                "debug": json.dumps({lang: {k: v for k, v in results[lang, i].items() if k != "reason"} for lang in reasons}, ensure_ascii=False),
            })
            continue
        base = {"split": split, "id": sample_id, "db_id": sample["db_id"], "query": sample["query"]}
        rows["en", split].append({**base, "question": sample["question"].strip(), "_values": list(prepared[i][1].values())})
        for lang in LANGS:
            rows[lang, split].append({**base, "question": results[lang, i]["question"], "_back": results[lang, i]["back"],
                                      "_values": list(prepared[i][1].values())})

    passed = {split: len(rows["en", split]) for split in SPLITS}
    for key in rows:
        rows[key] = rows[key][:args.keep]
    kept = {split: len(rows["en", split]) for split in SPLITS}

    final = {lang: [row for split in SPLITS for row in rows[lang, split]] for lang in ["en", *LANGS]}
    problems = validate_final(final)
    for lang, lang_rows in final.items():
        hq.write_csv(OUT / lang / FINAL_NAME, lang_rows, FIELDS)
    write_parallel_view(final, OUT / "spider_parallel_view.csv")
    hq.write_csv(OUT / "spider_dropped.csv", dropped, ["id", "split", "question_en", *[f"reason_{lang}" for lang in LANGS], "debug"])

    meta = {
        "translator": hq.MODEL, "backend": args.backend, "decoding": "greedy",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {split: len(data[split]) for split in SPLITS}, "passed": passed, "kept": kept,
        "dropped": len(dropped), "timings_s": hq.TIMINGS, "stats": dict(sorted(stats.items())),
    }
    (OUT / "spider_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    report = build_report(meta, final, stats, problems)
    (OUT / "spider_report.md").write_text(report, encoding="utf-8")
    print("\n" + report)

    # ---- install
    drop_share = len(dropped) / len(samples) if samples else 1.0
    for split in SPLITS:
        if kept[split] < args.keep:
            print(f"NOTE: {kept[split]} {split} questions are used (wanted {args.keep}; the split has {len(data[split])} in the pool)")
    if problems:
        print(f"ERROR: {len(problems)} problems in the final data (see the report), NOT installed into data/:")
        for problem in problems[:20]:
            print("  -", problem)
    elif args.no_install or args.limit or args.backend == "echo":
        print(f"Not installed (test run or --no-install). Files: {OUT}/{{en,{','.join(LANGS)}}}/{FINAL_NAME}")
    elif drop_share > 0.25:
        print(f"WARNING: {drop_share:.0%} of the questions were dropped, this looks wrong. NOT installed into data/.")
    else:
        for lang, lang_rows in final.items():
            folder = hq.ROOT / "data" / lang
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.glob("spider_*.csv"):  # older formats: moved away, not deleted
                (OUT / "old_data" / lang).mkdir(parents=True, exist_ok=True)
                shutil.move(str(old), str(OUT / "old_data" / lang / old.name))
            hq.write_csv(folder / FINAL_NAME, lang_rows, FIELDS)
        print(f"Installed: {hq.ROOT / 'data'}/{{en,{','.join(LANGS)}}}/{FINAL_NAME} "
              f"({', '.join(f'{kept[s]} {s}' for s in SPLITS)} rows per language, all final checks passed). "
              f"Report: {OUT / 'spider_report.md'}")


def validate_final(final):
    """Strict checks of the final files together. Returns a list of problems (empty = everything is fine)."""
    langs = list(final)
    en_rows = final["en"]
    if any(len(final[lang]) != len(en_rows) for lang in langs):
        return [f"different number of rows: { {lang: len(rows) for lang, rows in final.items()} }"]
    problems = []
    if len({row["id"] for row in en_rows}) != len(en_rows):
        problems.append("duplicate ids")
    bad_text = ("{V",) + hq.PROMPT_PHRASES
    for n, rows in enumerate(zip(*(final[lang] for lang in langs))):
        en = rows[0]
        for lang, row in zip(langs, rows):
            where = f"row {n + 2} ({row['id']}, {lang})"
            for field in ("id", "split", "db_id", "query"):
                if row[field] != en[field]:
                    problems.append(f"{where}: {field} differs from EN")
            question = row["question"]
            if not question.strip() or "\n" in question:
                problems.append(f"{where}: bad question")
            if lang == "en":
                continue
            for value in row["_values"]:
                if value not in question:
                    problems.append(f"{where}: SQL value {value!r} missing in the question")
            if any(phrase.lower() in question.lower() for phrase in bad_text):
                problems.append(f"{where}: placeholder or prompt text left")
    return problems


def write_parallel_view(final, path):
    """EN | RU | SK side by side with the back-translations and the SQL (opens in Excel with correct letters)."""
    langs = list(final)
    fields = ["split", "id", "db_id", *[f"question_{l}" for l in langs], *[f"back_to_en_{l}" for l in LANGS], "kept_values", "query"]
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for rows in zip(*(final[l] for l in langs)):
            row = {"split": rows[0]["split"], "id": rows[0]["id"], "db_id": rows[0]["db_id"], "query": rows[0]["query"],
                   "kept_values": " | ".join(rows[0]["_values"])}
            for l, r in zip(langs, rows):
                row[f"question_{l}"] = r["question"]
                if l != "en":
                    row[f"back_to_en_{l}"] = r.get("_back", "")
            writer.writerow(row)


def build_report(meta, final, stats, problems):
    import random
    rng = random.Random(cfg.SEED)
    langs = list(LANGS)
    lines = [
        "# Spider translation report", "",
        f"Translator: `{meta['translator']}` ({meta['backend']}, greedy), created {meta['created']}.",
        "Only the questions are translated; SQL, schemas and database values are unchanged. "
        "SQL string values written in the question are kept exactly (placeholders during translation).", "",
        "## Questions", "",
        f"The first {args.keep} questions of each split (dataset order) that passed all checks in every language are used.", "",
        "| split | translated (pool) | passed all checks | used |", "|---|---|---|---|",
    ]
    for split in SPLITS:
        lines.append(f"| {split} | {meta['source'][split]} | {meta['passed'][split]} | {meta['kept'][split]} |")
    reasons = sorted({k.split("_", 2)[2] for k in stats if k.startswith("drop_")})
    lines += ["", "## Drop reasons in the pool (per language)", "", "| reason | " + " | ".join(langs) + " |", "|---|" + "---|" * len(langs)]
    for reason in reasons:
        lines.append(f"| {reason} | " + " | ".join(str(stats.get(f"drop_{l}_{reason}", 0)) for l in langs) + " |")
    if not reasons:
        lines.append("| none | " + " | ".join("0" for _ in langs) + " |")
    n_used = len(final["en"])
    with_values = sum(bool(r["_values"]) for r in final["en"])
    lines += ["", "## Checks on the used questions", "", "| check | " + " | ".join(langs) + " |", "|---|" + "---|" * len(langs)]
    lines.append(f"| questions with SQL values kept exactly ({with_values} of {n_used} have values) | " + " | ".join("100%" for _ in langs) + " |")
    mean_f1 = {}
    for l in langs:
        scores = [hq.token_f1(hq.normalize_answer(e["question"]), hq.normalize_answer(r.get("_back", ""))) for e, r in zip(final["en"], final[l])]
        mean_f1[l] = sum(scores) / len(scores) if scores else 0.0
    lines.append("| mean word-overlap F1 of the back-translation with the EN question | " + " | ".join(f"{mean_f1[l]:.2f}" for l in langs) + " |")
    retried = {l: sum(v for k, v in stats.items() if k.startswith("retry_") and k.endswith(f"_{l}") and "_attempt0_" not in k) for l in langs}
    lines.append("| questions fixed by a retry prompt | " + " | ".join(str(retried[l]) for l in langs) + " |")
    lines += ["", "## Final checks (all files together)", ""]
    if problems:
        lines += [f"**{len(problems)} problems, NOT installed:**", ""] + [f"- {p}" for p in problems[:50]]
    else:
        lines.append("All passed: same ids, db_id and SQL in the same order in every language, one-line questions, "
                     "every SQL value from the English question is in every translation, no placeholders or prompt text left.")
    lines += ["", "## Random examples", ""]
    pairs = list(zip(*(final[l] for l in ["en", *langs])))
    for rows in rng.sample(pairs, min(6, len(pairs))):
        lines.append(f"- **EN:** {rows[0]['question']}  ")
        for l, r in zip(langs, rows[1:]):
            lines.append(f"  **{l.upper()}:** {r['question']}  ")
        lines.append(f"  `{rows[0]['query']}`")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
