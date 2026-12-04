"""
Fast HotpotQA translation EN -> RU/SK (multilingual part of the thesis).

Why it is fast:
  * vLLM with continuous batching instead of HF generate on one sample at a time.
  * The work is split into 4 stages. Each stage sends ALL requests (all samples,
    both splits, both languages) to the model at once.
  * Every unique paragraph is translated once per language (paragraphs repeat).
  * Results are cached by prompt hash in a jsonl file. A crashed run continues
    where it stopped, and a test run (--limit) warms the cache for the full run.

Why the answers survive translation:
  * Before translation the English answer is wrapped in <ans>...</ans> inside
    its supporting sentence. The translated fragment between the tags is the
    answer: it is already in the right grammatical form and it is in the text.
  * If the tags are lost: standalone answer translation -> English answer ->
    LLM span extraction, each checked against the translated supporting text
    (exact substring or rapidfuzz >= 80). Otherwise the sample is dropped from
    ALL languages (EN included), so the comparison stays fair.

Stages:
  1. paragraphs (numbered lines) + paragraphs with the <ans> tags
  2. sentence-by-sentence fallback for paragraphs whose lines did not match
  3. questions + standalone answer translations
  4. answer span extraction (only where the checks above failed)

Usage (from this folder):
  python translate_hotpotqa.py --limit 20                 # quick test on GPU
  python translate_hotpotqa.py                            # full run (1000 + 1000)
  python translate_hotpotqa.py --backend echo --limit 20  # no GPU, pipeline check only
  python translate_hotpotqa.py --backend hf               # if vLLM is not available

Output (same CSV columns as translate/translate_hotpotQA.py):
  <out>/{en,ru,sk}/hotpotqa_{validation,train}.csv
  <out>/hotpotqa_dropped.csv   dropped samples with the reason and debug info
  <out>/hotpotqa_meta.json     translator, versions, counts, drop reasons
  <out>/cache/*.jsonl          raw model outputs (safe to delete to start over)
"""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import argparse, csv, hashlib, json, re, sys, time

from rapidfuzz import fuzz

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # inside a notebook
    ROOT = Path.cwd().resolve().parent
sys.path.insert(0, str(ROOT))
import config as cfg

parser = argparse.ArgumentParser(description="Translate HotpotQA into the languages from config.LANGS")
parser.add_argument("--backend", choices=["vllm", "hf", "echo"], default="vllm")
parser.add_argument("--n-samples", type=int, default=1000, help="samples per split (validation and train)")
parser.add_argument("--limit", type=int, default=None, help="use only the first N samples of each split (tests)")
parser.add_argument("--out", type=Path, default=ROOT / "data" / "translate_claude")
parser.add_argument("--chunk", type=int, default=4096, help="requests per model call; the cache is saved after each chunk")
parser.add_argument("--hf-batch", type=int, default=32, help="batch size for --backend hf")
parser.add_argument("--gpu-mem", type=float, default=0.90, help="vLLM gpu_memory_utilization")
parser.add_argument("--max-model-len", type=int, default=4096)
args, _ = parser.parse_known_args()

MODEL = cfg.TRANSLATOR
LANGS = {lang: s["name"] for lang, s in cfg.LANGS.items()}
YES_NO = {lang: {"yes": s["yes"], "no": s["no"]} for lang, s in cfg.LANGS.items()}
OPEN, CLOSE = "<ans>", "</ans>"
N = min(args.limit, args.n_samples) if args.limit else args.n_samples
SPLITS = {"validation": f"validation[:{N}]", "train": f"train[:{N}]"}
OUT = args.out
CACHE_FILE = OUT / "cache" / f"{args.backend}_{MODEL.replace('/', '__')}.jsonl"
FIELDS = ["id", "question", "answer", "answer_aliases", "type", "level", "supporting_titles",
          "supporting_sent_ids", "context_titles", "context_sentences"]


# ----------------------------------------------------------------------------- model

class Translator:
    """Greedy generation with vLLM (fast), HF transformers (fallback) or echo (no GPU, returns the source)."""

    def __init__(self, backend):
        self.backend = backend
        self.tok = None
        if backend == "vllm":
            from vllm import LLM, SamplingParams
            self.SamplingParams = SamplingParams
            self.llm = LLM(
                model=MODEL,
                dtype="bfloat16",
                seed=cfg.SEED,
                gpu_memory_utilization=args.gpu_mem,
                max_model_len=args.max_model_len,
                enable_prefix_caching=True,  # the instruction prefix is shared by all prompts
            )
            self.tok = self.llm.get_tokenizer()
        elif backend == "hf":
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(MODEL)
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            # one GPU only: device_map="auto" on several GPUs splits the layers and is slow
            self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval()
        self.stop_ids = self._stop_ids()

    def _stop_ids(self):
        # The chat template ends a turn with its own token (<|im_end|> for EuroLLM).
        # If it is not a stop token, the model keeps writing until max_tokens.
        if self.tok is None:
            return []
        ids = {self.tok.eos_token_id}
        for token in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>"):
            token_id = self.tok.convert_tokens_to_ids(token)
            if isinstance(token_id, int) and token_id != self.tok.unk_token_id:
                ids.add(token_id)
        ids.discard(None)
        return sorted(ids)

    def encode(self, prompt):
        ids = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
        )
        if not isinstance(ids, list):  # newer transformers return a BatchEncoding
            ids = ids["input_ids"]
        return list(ids)

    def generate(self, requests):
        """Returns [(text, finished)] in the same order; finished=False means it hit max_tokens."""
        if self.backend == "echo":
            return [(r["echo"], True) for r in requests]
        if self.backend == "vllm":
            return self._vllm(requests)
        return self._hf(requests)

    def _vllm(self, requests):
        results = [("", False)] * len(requests)
        index, prompts, params = [], [], []
        for i, r in enumerate(requests):
            ids = self.encode(r["prompt"])
            room = args.max_model_len - len(ids)
            if room < 16:  # prompt too long, counts as a failed translation
                continue
            index.append(i)
            prompts.append({"prompt_token_ids": ids})
            params.append(self.SamplingParams(
                temperature=0.0,
                max_tokens=min(r["max_tokens"], room),
                stop_token_ids=self.stop_ids,
                skip_special_tokens=True,
            ))
        if prompts:
            outputs = self.llm.generate(prompts, params, use_tqdm=True)
            for i, output in zip(index, outputs):
                completion = output.outputs[0]
                results[i] = (completion.text.strip(), completion.finish_reason != "length")
        return results

    def _hf(self, requests):
        torch = self.torch
        results = [("", False)] * len(requests)
        encoded = [self.encode(r["prompt"]) for r in requests]
        order = sorted(range(len(requests)), key=lambda i: len(encoded[i]))  # similar lengths -> less padding
        pad = self.tok.pad_token_id
        n_batches = -(-len(order) // args.hf_batch)
        for b in range(0, len(order), args.hf_batch):
            index = order[b:b + args.hf_batch]
            width = max(len(encoded[i]) for i in index)
            input_ids = torch.tensor([[pad] * (width - len(encoded[i])) + encoded[i] for i in index], device=self.model.device)
            mask = torch.tensor([[0] * (width - len(encoded[i])) + [1] * len(encoded[i]) for i in index], device=self.model.device)
            with torch.inference_mode():
                output = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=mask,
                    max_new_tokens=max(requests[i]["max_tokens"] for i in index),
                    do_sample=False,
                    eos_token_id=self.stop_ids,
                    pad_token_id=pad,
                )
            for i, row in zip(index, output[:, width:].tolist()):
                finished = any(t in self.stop_ids for t in row)
                results[i] = (self.tok.decode(row, skip_special_tokens=True).strip(), finished)
            print(f"  hf batch {b // args.hf_batch + 1}/{n_batches}", end="\r", flush=True)
        print()
        return results


class Cache:
    """Model outputs by prompt hash. Same prompt -> generated once, also across runs."""

    def __init__(self, path):
        self.path = path
        self.data = {}
        self.translator = None
        if path.exists():
            with open(path, encoding="utf-8") as file:
                for line in file:
                    try:
                        record = json.loads(line)
                        self.data[record["key"]] = record
                    except json.JSONDecodeError:  # half-written last line after a crash
                        pass

    def run(self, requests, name):
        todo = list({r["key"]: r for r in requests if r["key"] not in self.data}.values())
        print(f"[{name}] {len(requests)} requests, {len(todo)} not in cache")
        start = time.time()
        if todo:
            if self.translator is None:  # load the model only when something is missing
                self.translator = Translator(args.backend)
            with open(self.path, "a", encoding="utf-8") as file:
                for c in range(0, len(todo), args.chunk):
                    part = todo[c:c + args.chunk]
                    for r, (text, finished) in zip(part, self.translator.generate(part)):
                        record = {"key": r["key"], "text": text, "ok": finished}
                        self.data[r["key"]] = record
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    file.flush()
        TIMINGS[name] = round(time.time() - start, 1)
        print(f"[{name}] done in {TIMINGS[name]} s")
        return {r["key"]: self.data[r["key"]] for r in requests}


def request(prompt, max_tokens, echo):
    return {
        "key": hashlib.sha1(f"{MODEL}\n{prompt}".encode("utf-8")).hexdigest(),
        "prompt": prompt,
        "max_tokens": int(min(2048, max_tokens)),
        "echo": echo,
    }


# ----------------------------------------------------------------------------- prompts

def paragraph_prompt(lines, lang, marked=False):
    text = (
        f"Translate the text below from English into {LANGS[lang]}. "
        "Every line starts with a number in square brackets. Line [0] is the title. "
        "Return the same numbers in the same order, one translated line per number. "
        "Do not merge, split, skip or add lines. Do not add comments."
    )
    if marked:
        text += f" One fragment is wrapped in {OPEN} and {CLOSE}. Keep these two tags around the words that translate this fragment."
    return text + "\n\n" + numbered(lines)


def sentence_prompt(text, lang):
    return f"Translate the text from English into {LANGS[lang]}. Return only the translation.\n\n{text}"


def question_prompt(names, question, lang):
    return (
        f"Translate the question from English into {LANGS[lang]}. "
        "Use the given translations of names. Return only the translated question.\n\n"
        f"Names:\n{names}\n\nQuestion: {question}"
    )


def answer_prompt(names, question, answer, lang):
    return (
        f"Translate the answer to the question from English into {LANGS[lang]}. "
        "Use the given translations of names. Return only the translated answer.\n\n"
        f"Names:\n{names}\n\nQuestion: {question}\nAnswer: {answer}"
    )


def span_prompt(question, answer, support, lang):
    return (
        f"Find in the {LANGS[lang]} text the fragment that means the same as the English answer. "
        "Copy it exactly as it is written in the text. Return only the fragment.\n\n"
        f"English question: {question}\nEnglish answer: {answer}\n\n{LANGS[lang]} text:\n{support}"
    )


# ----------------------------------------------------------------------------- text helpers

LINE_RE = re.compile(r"^\s*\[(\d+)\]\s*(.*?)\s*$")


def numbered(lines):
    return "\n".join(f"[{n}] {line}" for n, line in lines.items())


def strip_tags(text):
    return re.sub(r" {2,}", " ", text.replace(OPEN, "").replace(CLOSE, "")).strip()


LABEL_RE = re.compile(
    r"^\s*(answer|translation|question|fragment|ответ|перевод|вопрос|фрагмент|odpoveď|odpoved|preklad|otázka|fragment)\s*:\s*",
    re.IGNORECASE,
)


def first_line(text):
    """First non-empty line without a label like 'Ответ:' or 'Preklad:' that models sometimes add."""
    line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return LABEL_RE.sub("", line).strip()


def plausible(source, target):
    """Cheap checks against broken outputs: empty, runaway generation, cut off, left in English."""
    source, target = strip_tags(source), strip_tags(target)
    if not target:
        return False
    if len(target) > 3 * len(source) + 40:
        return False
    if len(source) > 40 and len(target) < 0.3 * len(source):
        return False
    if args.backend != "echo" and len(source.split()) >= 4 and target.casefold() == source.casefold():
        return False
    return True


def paragraph_lines(title, sentences, mark=None):
    """{0: title, k+1: sentence k}; empty sentences are skipped; mark=(k, start, end) adds the <ans> tags."""
    lines = {0: title.strip()}
    for k, sentence in enumerate(sentences):
        sentence = sentence.strip()
        if not sentence:
            continue
        if mark and mark[0] == k:
            start, end = mark[1], mark[2]
            sentence = sentence[:start] + OPEN + sentence[start:end] + CLOSE + sentence[end:]
        lines[k + 1] = sentence
    return lines


def parse_paragraph(output, lines):
    """Strict: exactly the expected numbers, each once, no extra text, every line plausible."""
    found = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        match = LINE_RE.match(line)
        if not match or not match.group(2):
            return None
        number = int(match.group(1))
        if number in found:
            return None
        found[number] = match.group(2)
    if sorted(found) != sorted(lines):
        return None
    if not all(plausible(lines[n], found[n]) for n in lines):
        return None
    return found


def to_paragraph(found, n_sentences):
    return {
        "title": strip_tags(found[0]),
        "sentences": [strip_tags(found.get(k + 1, "")) for k in range(n_sentences)],
    }


def extract_marked(found, sent_idx, answer):
    """The answer is the text between the tags; the tags must stay in the same line, once."""
    joined = "\n".join(found.values())
    if joined.count(OPEN) != 1 or joined.count(CLOSE) != 1:
        return None
    line = found.get(sent_idx + 1, "")
    match = re.search(re.escape(OPEN) + r"(.*?)" + re.escape(CLOSE), line)
    if not match:
        return None
    span = match.group(1).strip(" ,;:\"'«»„“”")
    if span.endswith(".") and not answer.endswith("."):
        span = span[:-1].rstrip()
    if not span or len(span) > 3 * len(answer) + 20:
        return None
    if span not in strip_tags(line):
        return None
    return span


def locate_answer(sample):
    """(paragraph j, sentence k, start, end) of the English answer in a supporting sentence, else None."""
    answer = sample["answer"].strip()
    if not answer or answer.lower() in ("yes", "no"):
        return None
    titles, sentences = sample["context"]["title"], sample["context"]["sentences"]
    pattern = re.compile(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", re.IGNORECASE)
    facts = list(zip(sample["supporting_facts"]["title"], sample["supporting_facts"]["sent_id"]))
    candidates = facts + [
        (title, k)
        for title in dict.fromkeys(sample["supporting_facts"]["title"]) if title in titles
        for k in range(len(sentences[titles.index(title)]))
    ]
    for title, k in candidates:
        if title not in titles:
            continue
        j = titles.index(title)
        if not 0 <= k < len(sentences[j]) or not sentences[j][k].strip():
            continue
        match = pattern.search(sentences[j][k].strip())
        if match:
            return j, k, match.start(), match.end()
    return None


def find_answer(answer, text):
    """Exact (case-insensitive) substring, else the most similar word window with rapidfuzz >= 80."""
    answer = answer.strip(" \"'«»„“”")
    if not answer:
        return None
    start = text.lower().find(answer.lower())
    if start != -1:
        return text[start:start + len(answer)]
    words = list(re.finditer(r"\S+", text))
    n = len(answer.split())
    best, best_score = None, 0
    for size in {max(1, n - 1), n, n + 1}:
        for k in range(len(words) - size + 1):
            candidate = text[words[k].start():words[k + size - 1].end()].strip(".,;:!?()\"'«»„“”")
            score = fuzz.ratio(answer.lower(), candidate.lower())
            if score > best_score:
                best, best_score = candidate, score
    return best if best_score >= 80 else None


def sha1(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- pipeline

TIMINGS = {}


def load_samples():
    from datasets import load_dataset
    return {split: list(load_dataset("hotpotqa/hotpot_qa", "distractor", split=spec)) for split, spec in SPLITS.items()}


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    data = load_samples()
    samples = [(split, sample) for split, rows in data.items() for sample in rows]
    cache = Cache(CACHE_FILE)
    stats = Counter()

    # unique paragraphs: the same (title, sentences) is translated once per language
    paragraphs, sample_pids = {}, []
    for _, sample in samples:
        pids = []
        for title, sentences in zip(sample["context"]["title"], sample["context"]["sentences"]):
            pid = sha1(title + "\x1f" + "\x1e".join(sentences))
            paragraphs.setdefault(pid, (title, sentences))
            pids.append(pid)
        sample_pids.append(pids)
    marks = [locate_answer(sample) for _, sample in samples]
    stats["paragraphs_total"] = sum(len(p) for p in sample_pids)
    stats["paragraphs_unique"] = len(paragraphs)
    stats["answer_found_in_english_support"] = sum(m is not None for m in marks)

    # ---- stage 1: paragraphs + paragraphs with the answer tags
    requests, paragraph_keys, marked_keys = [], {}, {}
    for lang in LANGS:
        for pid, (title, sentences) in paragraphs.items():
            lines = paragraph_lines(title, sentences)
            r = request(paragraph_prompt(lines, lang), sum(map(len, lines.values())) + 16 * len(lines) + 64, numbered(lines))
            paragraph_keys[lang, pid] = (r["key"], lines)
            requests.append(r)
        for i, (_, sample) in enumerate(samples):
            if marks[i] is None:
                continue
            j, k, start, end = marks[i]
            lines = paragraph_lines(sample["context"]["title"][j], sample["context"]["sentences"][j], (k, start, end))
            r = request(paragraph_prompt(lines, lang, marked=True), sum(map(len, lines.values())) + 16 * len(lines) + 64, numbered(lines))
            marked_keys[lang, i] = (r["key"], lines)
            requests.append(r)
    outputs = cache.run(requests, "1/4 paragraphs")

    translated = {}
    for (lang, pid), (key, lines) in paragraph_keys.items():
        record = outputs[key]
        found = parse_paragraph(record["text"], lines) if record["ok"] else None
        translated[lang, pid] = to_paragraph(found, len(paragraphs[pid][1])) if found else None
        stats[f"paragraph_ok_{lang}"] += found is not None
    marked = {}
    for (lang, i), (key, lines) in marked_keys.items():
        record = outputs[key]
        found = parse_paragraph(record["text"], lines) if record["ok"] else None
        if found:
            j, k, _, _ = marks[i]
            span = extract_marked(found, k, samples[i][1]["answer"].strip())
            if span:
                marked[lang, i] = (to_paragraph(found, len(samples[i][1]["context"]["sentences"][j])), span)

    # ---- stage 2: sentence-by-sentence fallback
    requests, fallback = [], {}
    for (lang, pid), paragraph in translated.items():
        if paragraph is not None:
            continue
        title, sentences = paragraphs[pid]
        texts = [title.strip()] + [s.strip() for s in sentences]
        keys = []
        for text in texts:
            if not text:
                keys.append(None)
                continue
            r = request(sentence_prompt(text, lang), len(text) + 64, text)
            requests.append(r)
            keys.append(r["key"])
        fallback[lang, pid] = (texts, keys)
    outputs = cache.run(requests, "2/4 sentence fallback")
    for (lang, pid), (texts, keys) in fallback.items():
        parts = []
        for text, key in zip(texts, keys):
            if key is None:
                parts.append("")
                continue
            record = outputs[key]
            line = first_line(record["text"])
            parts.append(line if record["ok"] and plausible(text, line) else None)
        stats[f"paragraph_fallback_{lang}"] += 1
        if None not in parts:
            translated[lang, pid] = {"title": parts[0], "sentences": parts[1:]}
            stats[f"paragraph_fallback_ok_{lang}"] += 1

    # one translation per title, reused everywhere (context, supporting titles, question names)
    title_map = {lang: {} for lang in LANGS}
    for (lang, pid), paragraph in translated.items():
        if paragraph is not None:
            title_map[lang].setdefault(paragraphs[pid][0], paragraph["title"])

    contexts = {}  # (lang, i) -> dict, or a drop reason
    for lang in LANGS:
        for i, (_, sample) in enumerate(samples):
            titles = sample["context"]["title"]
            parts = [translated[lang, pid] for pid in sample_pids[i]]
            if any(p is None for p in parts):
                contexts[lang, i] = "paragraph_failed"
                continue
            names = {title: title_map[lang][title] for title in titles}
            if len(set(names[t] for t in titles)) != len(set(titles)):
                contexts[lang, i] = "title_collision"
                continue
            sentences = [p["sentences"] for p in parts]
            span = None
            if (lang, i) in marked:
                paragraph, span = marked[lang, i]
                sentences[marks[i][0]] = paragraph["sentences"]
            support_titles = list(dict.fromkeys(sample["supporting_facts"]["title"]))
            support = "\n\n".join(
                names[title] + "\n" + " ".join(s for s in sentences[titles.index(title)] if s)
                for title in support_titles if title in titles
            )
            contexts[lang, i] = {
                "names": names,
                "sentences": sentences,
                "marked_span": span,
                "support": support,
                "names_block": "\n".join(f"{t} -> {names[t]}" for t in support_titles if t in names),
            }

    # ---- stage 3: questions + standalone answers
    requests, question_keys, answer_keys = [], {}, {}
    for (lang, i), context in contexts.items():
        if isinstance(context, str):
            continue
        sample = samples[i][1]
        r = request(question_prompt(context["names_block"], sample["question"], lang), len(sample["question"]) + 64, sample["question"])
        question_keys[lang, i] = r["key"]
        requests.append(r)
        answer = sample["answer"].strip()
        if answer.lower() not in YES_NO[lang]:
            r = request(answer_prompt(context["names_block"], sample["question"], answer, lang), len(answer) + 48, answer)
            answer_keys[lang, i] = r["key"]
            requests.append(r)
    outputs = cache.run(requests, "3/4 questions and answers")

    results = {}  # (lang, i) -> dict, or a drop reason
    need_span = []
    for (lang, i), context in contexts.items():
        if isinstance(context, str):
            results[lang, i] = context
            continue
        sample = samples[i][1]
        record = outputs[question_keys[lang, i]]
        question = first_line(record["text"])
        if not (record["ok"] and plausible(sample["question"], question)):
            results[lang, i] = "bad_question"
            continue
        answer = sample["answer"].strip()
        result = {"question": question, "context": context, "standalone": None, "answer": None, "source": None}
        results[lang, i] = result
        if answer.lower() in YES_NO[lang]:
            result["answer"], result["source"] = YES_NO[lang][answer.lower()], "yes_no"
            continue
        record = outputs[answer_keys[lang, i]]
        standalone = first_line(record["text"]).strip(" \"'«»„“”")
        if record["ok"] and standalone and len(standalone) <= 3 * len(answer) + 20:
            result["standalone"] = standalone
        support = context["support"]
        if context["marked_span"] and context["marked_span"].lower() in support.lower():
            result["answer"], result["source"] = context["marked_span"], "tags"
        elif result["standalone"] and find_answer(result["standalone"], support):
            result["answer"], result["source"] = find_answer(result["standalone"], support), "standalone"
        elif find_answer(answer, support):
            result["answer"], result["source"] = find_answer(answer, support), "english"
        else:
            need_span.append((lang, i))

    # ---- stage 4: LLM span extraction, only where everything above failed
    requests, span_keys = [], {}
    for lang, i in need_span:
        sample = samples[i][1]
        r = request(span_prompt(sample["question"], sample["answer"].strip(), results[lang, i]["context"]["support"], lang), 96, sample["answer"].strip())
        span_keys[lang, i] = r["key"]
        requests.append(r)
    outputs = cache.run(requests, "4/4 answer spans")
    for lang, i in need_span:
        result = results[lang, i]
        record = outputs[span_keys[lang, i]]
        span = find_answer(first_line(record["text"]), result["context"]["support"]) if record["ok"] else None
        result["llm_span"] = first_line(record["text"])
        if span:
            result["answer"], result["source"] = span, "llm_span"
        else:
            results[lang, i] = {"reason": "answer_not_in_text", **result}

    # ---- assemble: a sample is kept only if it is fine in every language
    rows = {(lang, split): [] for lang in ["en", *LANGS] for split in SPLITS}
    dropped = []
    for i, (split, sample) in enumerate(samples):
        en = {
            "id": sample["id"],
            "question": sample["question"],
            "answer": sample["answer"],
            "answer_aliases": json.dumps([sample["answer"]], ensure_ascii=False),
            "type": sample["type"],
            "level": sample["level"],
            "supporting_titles": json.dumps(sample["supporting_facts"]["title"], ensure_ascii=False),
            "supporting_sent_ids": json.dumps(sample["supporting_facts"]["sent_id"]),
            "context_titles": json.dumps(sample["context"]["title"], ensure_ascii=False),
            "context_sentences": json.dumps(sample["context"]["sentences"], ensure_ascii=False),
        }
        reasons, lang_rows, debug = {}, {}, {}
        for lang in LANGS:
            result = results[lang, i]
            if isinstance(result, str):
                reasons[lang] = result
                continue
            if "reason" in result:
                reasons[lang] = result["reason"]
                debug[lang] = {
                    "question": result["question"],
                    "standalone": result["standalone"],
                    "llm_span": result.get("llm_span"),
                    "support": result["context"]["support"],
                }
                continue
            stats[f"answer_source_{lang}_{result['source']}"] += 1
            context = result["context"]
            aliases = [a for a in (result["answer"], result["standalone"], sample["answer"].strip()) if a]
            lang_rows[lang] = {
                **en,
                "question": result["question"],
                "answer": result["answer"],
                "answer_aliases": json.dumps(list(dict.fromkeys(aliases)), ensure_ascii=False),
                "supporting_titles": json.dumps([context["names"][t] for t in sample["supporting_facts"]["title"]], ensure_ascii=False),
                "context_titles": json.dumps([context["names"][t] for t in sample["context"]["title"]], ensure_ascii=False),
                "context_sentences": json.dumps(context["sentences"], ensure_ascii=False),
            }
        if reasons:
            for lang, reason in reasons.items():
                stats[f"drop_{lang}_{reason}"] += 1
            dropped.append({
                "id": sample["id"],
                "split": split,
                "answer_en": sample["answer"],
                **{f"reason_{lang}": reasons.get(lang, "") for lang in LANGS},
                "debug": json.dumps(debug, ensure_ascii=False),
            })
            continue
        rows["en", split].append(en)
        for lang in LANGS:
            rows[lang, split].append(lang_rows[lang])

    for (lang, split), lang_split_rows in rows.items():
        write_csv(OUT / lang / f"hotpotqa_{split}.csv", lang_split_rows, FIELDS)
    write_csv(OUT / "hotpotqa_dropped.csv", dropped,
              ["id", "split", "answer_en", *[f"reason_{lang}" for lang in LANGS], "debug"])

    versions = {}
    for package in ("vllm", "transformers", "torch", "datasets"):
        try:
            versions[package] = __import__(package).__version__
        except Exception:
            pass
    kept = {split: len(rows["en", split]) for split in SPLITS}
    meta = {
        "translator": MODEL,
        "backend": args.backend,
        "decoding": "greedy",
        "versions": versions,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "samples_per_split": N,
        "kept": kept,
        "dropped": len(dropped),
        "timings_s": TIMINGS,
        "stats": dict(sorted(stats.items())),
    }
    (OUT / "hotpotqa_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"kept": kept, "dropped": len(dropped), "timings_s": TIMINGS}, indent=2))
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
