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
  * The supporting sentence with the answer is also translated on its own, with
    the answer wrapped in <ans>...</ans>. The translated fragment between the
    tags is the answer: it is already in the right grammatical form, and this
    sentence replaces the same sentence in the translated paragraph.
    (Tags inside a whole numbered paragraph confused EuroLLM, a single sentence works better.)
  * If the tags are lost: standalone answer translation -> English answer ->
    LLM span extraction, each checked against the translated supporting text
    (exact substring or rapidfuzz >= 80). Otherwise the sample is dropped from
    ALL languages (EN included), so the comparison stays fair.

Stages:
  1. paragraphs (numbered lines) + answer sentences with the <ans> tags
  2. sentence-by-sentence fallback for paragraphs whose lines did not pass the checks
  3. questions + standalone answer translations
  4. answer span extraction (only where the checks above failed)
  5. answer check: every RU/SK answer is translated back to English and must match the English answer
     (wrong answers like 'Kurt Russell' -> 'Zázrak (film z roku 2004)' are dropped and replaced from the pool)
  Sentences and questions that fail the checks (left in English, Czech instead of Slovak,
  runaway output...) are retried automatically with up to 2 other prompts.

Checks on every translated line: not empty, not 3x longer / much shorter than the source,
not left in English (names and titles of works may stay), not Czech, not the prompt repeated.

Usage (from this folder):
  sbatch run_translate.sh                                 # full run as a PERUN job (recommended)
  python translate_hotpotqa.py                            # full run (pool 1500, keep 1000 per split) in srun
  python translate_hotpotqa.py --limit 20                 # quick test on GPU (not installed)
  python translate_hotpotqa.py --backend echo --limit 20  # no GPU, pipeline check only
  python translate_hotpotqa.py --backend hf               # if vLLM is not available

Output:
  data/{en,ru,sk}/hotpotQA.csv  final files for the experiments: one file per language, both splits
                               (column "split"), the same ids in the same order in every language.
                               Written only after a full run when all final checks pass (--no-install to skip).
                               Old data/{lang}/hotpotqa_*.csv files are moved to <out>/old_data/, not deleted.
  <out>/{en,ru,sk}/hotpotQA.csv the same files, always written
  <out>/hotpotqa_parallel_view.csv  EN | RU | SK side by side + answers translated back, for reading in Excel
  <out>/hotpotqa_report.md     counts, drop reasons, answer sources, quality checks, examples
  <out>/hotpotqa_dropped.csv   dropped samples with the reason and debug info
  <out>/hotpotqa_meta.json     translator, versions, counts, all statistics
  <out>/cache/*.jsonl          raw model outputs (safe to delete to start over)
"""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import argparse, csv, difflib, hashlib, json, re, shutil, string, sys, time, unicodedata

from rapidfuzz import fuzz

try:
    ROOT = Path(__file__).resolve().parents[3]
except NameError:  # inside a notebook
    ROOT = Path.cwd().resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config as cfg
DATA = cfg.MULTILINGUAL / "data"
OUTPUT = cfg.MULTILINGUAL / "translation" / "claude" / "output"

parser = argparse.ArgumentParser(description="Translate HotpotQA into the languages from config.LANGS")
parser.add_argument("--backend", choices=["vllm", "hf", "echo"], default="vllm")
parser.add_argument("--n-samples", type=int, default=1500, help="pool: first N samples of each split are translated")
parser.add_argument("--keep", type=int, default=1000, help="use the first K samples of each split that pass all checks")
parser.add_argument("--allow-llm-span", action="store_true",
                    help="also keep samples whose answer was found only by LLM span extraction (least reliable)")
parser.add_argument("--limit", type=int, default=None, help="use only the first N samples of each split (tests)")
parser.add_argument("--out", type=Path, default=OUTPUT)
parser.add_argument("--chunk", type=int, default=4096, help="requests per model call; the cache is saved after each chunk")
parser.add_argument("--hf-batch", type=int, default=32, help="batch size for --backend hf")
parser.add_argument("--gpu-mem", type=float, default=0.90, help="vLLM gpu_memory_utilization")
parser.add_argument("--max-model-len", type=int, default=4096)
parser.add_argument("--no-install", action="store_true", help="do not copy the final files to data/{en,ru,sk}/")
args, _ = parser.parse_known_args()

MODEL = cfg.TRANSLATOR
LANGS = {lang: s["name"] for lang, s in cfg.LANGS.items()}
YES_NO = {lang: {"yes": s["yes"], "no": s["no"]} for lang, s in cfg.LANGS.items()}
OPEN, CLOSE = "<ans>", "</ans>"
N = min(args.limit, args.n_samples) if args.limit else args.n_samples
SPLITS = {"validation": f"validation[:{N}]", "train": f"train[:{N}]"}
OUT = args.out
CACHE_FILE = OUT / "cache" / f"{args.backend}_{MODEL.replace('/', '__')}.jsonl"
FINAL_NAME = "hotpotQA.csv"  # data/{en,ru,sk}/hotpotQA.csv: both splits in one file, column "split"
FIELDS = ["id", "question", "answer", "answer_aliases", "type", "level", "supporting_titles",
          "supporting_sent_ids", "context_titles", "context_sentences"]


# ----------------------------------------------------------------------------- model

class Translator:
    """Greedy generation with vLLM (fast), HF transformers (fallback) or echo (no GPU, returns the source)."""

    def __init__(self, backend):
        self.backend = backend
        self.tok = None
        if backend in ("vllm", "hf") and sys.version_info < (3, 10):
            raise SystemExit(
                f"Python {sys.version.split()[0]} is too old for vLLM/transformers, use Python 3.10+ "
                "(see README: uv venv ~/venv-vllm --python 3.12)"
            )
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

def paragraph_prompt(lines, lang):
    return (
        f"Translate the text below from English into {LANGS[lang]}. "
        "Every line starts with a number in square brackets. Line [0] is the title. "
        "Return the same numbers in the same order, one translated line per number. "
        "Do not merge, split, skip or add lines. Do not add comments.\n\n"
        + numbered(lines)
    )


def tagged_prompt(sentence, lang):
    return (
        f"Translate the sentence from English into {LANGS[lang]}. "
        f"One fragment is wrapped in {OPEN} and {CLOSE}. "
        "Keep these two tags around the words that translate this fragment. "
        f"Return only the translated sentence.\n\n{sentence}"
    )


def sentence_prompts(text, lang):
    """Variant 0 is the normal prompt; the others are retries for outputs that failed the checks."""
    name = LANGS[lang]
    not_czech = ", not in Czech" if lang == "sk" else ""
    return [
        f"Translate the text from English into {name}. Return only the translation.\n\n{text}",
        f"Translate the text from English into {name}. Write the whole translation in {name} only, not in English{not_czech}. "
        f"Keep personal names and titles of works as they are. Return only the translation.\n\n{text}",
        f"You are a professional translator. Translate this English sentence into fluent {name}{not_czech}. "
        f"Output only the {name} sentence, nothing else.\n\nEnglish: {text}",
    ]


def question_prompts(names, question, lang):
    name = LANGS[lang]
    not_czech = ", not in Czech" if lang == "sk" else ""
    return [
        f"Translate the question from English into {name}. "
        "Use the given translations of names. Return only the translated question.\n\n"
        f"Names:\n{names}\n\nQuestion: {question}",
        f"Translate the whole question from English into {name}{not_czech}. Use the given translations of names, "
        "keep other names as they are. Return only the translated question, in one line.\n\n"
        f"Names:\n{names}\n\nQuestion: {question}",
        f"You are a professional translator. Translate this English question into fluent {name}{not_czech}. "
        f"Output only the {name} question, nothing else.\n\nEnglish: {question}",
    ]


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
    r"^\s*(answer|translation|question|fragment|russian|slovak|english|ответ|перевод|вопрос|фрагмент|русский|"
    r"odpoveď|odpoved|preklad|otázka|slovensky|slovenčina)\s*:\s*",
    re.IGNORECASE,
)


def first_line(text):
    """First non-empty line without a label like 'Ответ:' or 'Preklad:' that models sometimes add."""
    line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return LABEL_RE.sub("", line).strip()


# English function words. Words that are also Slovak words (a, on, to, by, je...) are not in the list.
EN_WORDS = {
    "the", "is", "was", "are", "were", "been", "has", "have", "had", "of", "in", "at", "for", "with",
    "from", "as", "and", "or", "which", "who", "that", "this", "it", "he", "she", "his", "her", "its",
    "their", "they", "also", "after", "known", "born", "located",
}


def english_words(text):
    # \w+ keeps 'súčasťou' as one word; [a-z]+ would cut it into 's', 'as', 'ou' and find 'as'
    return [word for word in re.findall(r"\w+", text.lower()) if word in EN_WORDS]


def untranslated(source, target, lang):
    """True if a normal English sentence came back in English (fully or cut).
    A translation may keep names and English titles ('Vo filme hrajú Michael Biehn, Nicolas Cage...',
    'The Hound of the Baskervilles je britský film...'), so the test is: almost all of the target is copied
    word for word from the source AND the English function words are still there."""
    if args.backend == "echo":
        return False
    source_function_words = english_words(source)
    if len(source_function_words) < 2:
        return False  # mostly names / numbers / non-English text, keeping it is fine
    if lang == "ru" and not re.search("[а-яА-ЯёЁ]", target):
        return True
    source_tokens = re.findall(r"\w+", source.lower())
    target_tokens = re.findall(r"\w+", target.lower())
    if not target_tokens:
        return False
    matcher = difflib.SequenceMatcher(None, source_tokens, target_tokens, autojunk=False)
    copied = sum(len(w) for block in matcher.get_matching_blocks() for w in target_tokens[block.b:block.b + block.size])
    copied_share = copied / sum(map(len, target_tokens))
    return copied_share >= 0.9 and len(english_words(target)) >= 0.7 * len(source_function_words)


PROMPT_PHRASES = ("translate the", "return only", "keep these two tags", "fragment is wrapped", "square brackets", "do not merge")
CZECH_WORDS = set("jsou byl byla bylo byli také který která které kteří nebo není při jako mezi podle jedná".split())
SLOVAK_WORDS = set("je sú bol bola bolo boli tiež ktorý ktorá ktoré ktorí alebo nie pri ako medzi podľa".split())


def wrong_language(target, lang):
    """EuroLLM sometimes answers in Czech instead of Slovak (~0.1% of sentences)."""
    if lang != "sk":
        return False
    words = re.findall(r"\w+", target.lower())
    czech = sum(w in CZECH_WORDS or ("ě" in w or "ů" in w) for w in words)
    return czech >= 2 and czech > sum(w in SLOVAK_WORDS for w in words)


def plausible(source, target, lang, is_title=False):
    """Cheap checks against broken outputs: empty, runaway generation, cut off, left in English,
    the prompt repeated instead of a translation, wrong language."""
    source, target = strip_tags(source), strip_tags(target)
    if not target:
        return False
    if any(phrase in target.lower() and phrase not in source.lower() for phrase in PROMPT_PHRASES):
        return False
    if wrong_language(target, lang):
        return False
    if len(target) > 3 * len(source) + 40:
        return False
    if len(source) > 40 and len(target) < 0.3 * len(source):
        return False
    if not is_title and untranslated(source, target, lang):
        return False
    return True


def clean(text):
    """One line: HotpotQA has a few sentences with line breaks inside, they break the numbered format."""
    return re.sub(r"\s*\n\s*", " ", text.strip())


def paragraph_lines(title, sentences):
    """{0: title, k+1: sentence k}; empty sentences are skipped."""
    lines = {0: clean(title)}
    for k, sentence in enumerate(sentences):
        if sentence.strip():
            lines[k + 1] = clean(sentence)
    return lines


def parse_paragraph(output, lines, lang):
    """Exactly the expected numbers, each once, every line plausible.
    A number alone on its line with the text on the next line ("[1]\\nText") is accepted; other extra text is not."""
    found, current = {}, None
    for line in output.splitlines():
        if not line.strip():
            continue
        match = LINE_RE.match(line)
        if match:
            current = int(match.group(1))
            if current in found:
                return None, "format"
            found[current] = match.group(2)
        elif current is not None and not found[current]:
            found[current] = line.strip()
        else:
            return None, "format"
    if sorted(found) != sorted(lines):
        return None, "format"
    if not all(plausible(lines[n], found[n], lang, is_title=n == 0) for n in lines):
        return None, "check"
    return found, "ok"


def to_paragraph(found, n_sentences):
    return {
        "title": strip_tags(found[0]),
        "sentences": [strip_tags(found.get(k + 1, "")) for k in range(n_sentences)],
    }


def extract_tagged(output, source, answer, lang):
    """(translated sentence without tags, answer span) or None. The tags must be there exactly once."""
    line = first_line(output)
    if line.count(OPEN) != 1 or line.count(CLOSE) != 1:
        return None
    match = re.search(re.escape(OPEN) + r"(.*?)" + re.escape(CLOSE), line)
    if not match:
        return None
    span = match.group(1).strip(" ,;:\"'«»„“”")
    if span.endswith(".") and not answer.endswith("."):
        span = span[:-1].rstrip()
    sentence = strip_tags(line)
    if not span or len(span) > 3 * len(answer) + 20 or span not in sentence:
        return None
    if not plausible(source, sentence, lang):
        return None
    return sentence, span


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
        match = pattern.search(clean(sentences[j][k]))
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


def short_enough(span, answer):
    """An answer span must stay short: a whole sentence instead of 'The United States of America' is wrong."""
    # a span across a line break is part of a title + part of a sentence, not an answer
    return bool(span) and "\n" not in span and len(span) <= 2 * len(answer) + 15


def alias_ok(standalone, answer, answer_en, support):
    """The standalone answer translation is an extra alias only if it is close to the answer from the text
    (e.g. another grammatical case: 'Clintonovou' / 'Clinton') or to the English answer (names).
    Being somewhere in the text is not enough: other names from the context are there too.
    A wrong translation as an alias would count wrong model answers as correct."""
    if not standalone or standalone == answer:
        return False
    return fuzz.ratio(standalone.lower(), answer.lower()) >= 60 or fuzz.ratio(standalone.lower(), answer_en.lower()) >= 60


QUOTE_PAIRS = (("«", "»"), ("(", ")"), ("[", "]"))
CURLY_QUOTES = "„“”"


def balanced(text, reference=""):
    """Quotes and brackets are closed. An odd number of '"' is fine if the English answer has it too (5'9")."""
    if text.count('"') % 2 and not reference.count('"') % 2:
        return False
    if sum(text.count(q) for q in CURLY_QUOTES) % 2:
        return False
    return all(text.count(o) == text.count(c) for o, c in QUOTE_PAIRS)


def polish_answer(span, text, answer_en):
    """Make the answer a clean span of the text:
    - add the quote/bracket that was cut off ('Billy Bob" Thornton' -> '"Billy Bob" Thornton'),
    - drop a disambiguation the English answer does not have ('Julius Caesar (film z roku 1953)' -> 'Julius Caesar')."""
    if not span:
        return span
    start = text.find(span)
    if start == -1:
        start = text.lower().find(span.lower())
    if start != -1 and not balanced(span, answer_en):
        end = start + len(span)
        for left, right in ((0, 1), (1, 0), (1, 1), (0, 2), (2, 0)):
            if start - left >= 0 and end + right <= len(text):
                candidate = text[start - left:end + right]
                if balanced(candidate, answer_en) and candidate == candidate.strip():
                    span = candidate
                    break
    if not balanced(span, answer_en):  # still open: cut the unclosed tail ('Beyond the Gates of Splendor (также')
        short = re.sub(r"\s*[(«„\"][^)»“\"]*$", "", span).strip(" ,;:—–-")
        if short and balanced(short, answer_en) and short.lower() in text.lower():
            span = short
    if "(" not in answer_en:
        short = re.sub(r"\s*\([^()]*\)$", "", span).strip()
        if short and short != span and short.lower() in text.lower():
            span = short
    # 'Хиты группы включают «Walk Like an Egyptian»' -> 'Walk Like an Egyptian' when that title is the English answer
    for quoted in re.findall(r"[«„\"]([^»“\"]+)[»“\"]", span):
        if quoted != span and fuzz.ratio(normalize_answer(quoted), normalize_answer(answer_en)) >= 85 and quoted.lower() in text.lower():
            span = quoted.strip()
            break
    return span


def answer_problem(answer, answer_en, context_text):
    """Format problems of a final answer (the same rules as the final check), or None."""
    if not answer or answer != answer.strip() or "\n" in answer:
        return "answer_bad_format"
    if answer.lower() not in context_text.lower():
        return "answer_not_in_text"
    if not balanced(answer, answer_en):
        return "answer_bad_format"
    return None


CYRILLIC = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                    ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t",
                     "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya"]))


def to_latin(text):
    """Rough transliteration + no diacritics, to compare names: 'Курт Рассел' -> 'kurt rassel', 'Tomlinová' -> 'tomlinova'."""
    text = "".join(CYRILLIC.get(ch, ch) for ch in text.lower())
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def normalize_answer(text):
    """SQuAD-style: lower case, no punctuation, no English articles."""
    text = to_latin(text)
    text = "".join(" " if ch in string.punctuation or ch in "«»„“”–—’‘" else ch for ch in text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(a, b):
    a, b = a.split(), b.split()
    common = sum((Counter(a) & Counter(b)).values())
    if not common:
        return 0.0
    precision, recall = common / len(b), common / len(a)
    return 2 * precision * recall / (precision + recall)


def answers_agree(answer_en, back_translation, answer):
    """Does the translated answer mean the English answer? Checked on the back-translation (EN) and,
    for names, on the transliterated answer itself. Wrong answers like 'Kurt Russell' -> 'Zázrak (film z roku 2004)'
    (back: 'Miracle (2004 film)') fail all tests."""
    en, back, latin = normalize_answer(answer_en), normalize_answer(back_translation), normalize_answer(answer)
    if not en:
        return True
    if token_f1(en, back) >= 0.5 or fuzz.token_set_ratio(en, back) >= 85:
        return True
    if fuzz.ratio(en, latin) >= 75 or fuzz.token_set_ratio(en, latin) >= 85:
        return True
    numbers_en = re.findall(r"\d+", en)
    numbers = re.findall(r"\d+", back + " " + latin)
    # '1970s' -> '70s', '2nd World War' ...: every English number must be there (or its last 2 digits)
    if numbers_en and all(any(n == m or (len(m) >= 2 and n.endswith(m)) for m in numbers) for n in numbers_en):
        return token_f1(re.sub(r"\d+", "", en), re.sub(r"\d+", "", back)) >= 0.3 or len(en.split()) <= 2
    return False


def too_long(answer_en, back_translation, answer):
    """'Harbour City — это крупный торговый центр в Тим-Ша-Цуи, Гонконг' for 'Tsim Sha Tsui, Hong Kong':
    many more words than the English answer and most of the back-translation is not the answer."""
    words_en, words = len(answer_en.split()), len(answer.split())
    if words < max(2 * words_en, words_en + 3):
        return False
    en, back = normalize_answer(answer_en).split(), normalize_answer(back_translation).split()
    if not back:
        return True
    precision = sum((Counter(en) & Counter(back)).values()) / len(back)
    return precision < 0.6


def sha1(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- pipeline

TIMINGS = {}


def translate_with_retries(cache, items, name, tag, stats):
    """items: {key: (prompt variants, source, lang, is_title, max_tokens)}.
    Variant 0 for everything, then the next variant only for outputs that failed the checks.
    Returns ({key: accepted text or None}, {key: last raw output})."""
    accepted = {key: None for key in items}
    last_output = {}
    pending = list(items)
    attempt = 0
    while pending:
        requests, request_keys = [], {}
        for key in pending:
            prompts, source, _, _, max_tokens = items[key]
            if attempt < len(prompts):
                r = request(prompts[attempt], max_tokens, source)
                requests.append(r)
                request_keys[key] = r["key"]
        if not requests:
            break
        outputs = cache.run(requests, name if attempt == 0 else f"{name} (retry {attempt})")
        still = []
        for key, request_key in request_keys.items():
            _, source, lang, is_title, _ = items[key]
            record = outputs[request_key]
            line = first_line(record["text"])
            last_output[key] = {"source": source, "output": record["text"][:500], "finished": record["ok"]}
            if record["ok"] and plausible(source, line, lang, is_title):
                accepted[key] = line
                stats[f"retry_{tag}_attempt{attempt}_{lang}"] += 1
            else:
                still.append(key)
        pending = still
        attempt += 1
    return accepted, last_output


def load_samples():
    from datasets import load_dataset
    return {split: list(load_dataset("hotpotqa/hotpot_qa", "distractor", split=spec)) for split, spec in SPLITS.items()}


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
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

    # ---- stage 1: paragraphs + answer sentences with the tags
    requests, paragraph_keys, tagged_keys = [], {}, {}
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
            sentence = clean(sample["context"]["sentences"][j][k])
            tagged = sentence[:start] + OPEN + sentence[start:end] + CLOSE + sentence[end:]
            r = request(tagged_prompt(tagged, lang), len(tagged) + 64, tagged)
            tagged_keys[lang, i] = (r["key"], sentence)
            requests.append(r)
    outputs = cache.run(requests, "1/5 paragraphs")

    translated = {}
    for (lang, pid), (key, lines) in paragraph_keys.items():
        record = outputs[key]
        found, status = parse_paragraph(record["text"], lines, lang) if record["ok"] else (None, "unfinished")
        translated[lang, pid] = to_paragraph(found, len(paragraphs[pid][1])) if found else None
        stats[f"paragraph_{status}_{lang}"] += 1
    tagged = {}
    for (lang, i), (key, sentence) in tagged_keys.items():
        record = outputs[key]
        result = extract_tagged(record["text"], sentence, samples[i][1]["answer"].strip(), lang) if record["ok"] else None
        if result:
            tagged[lang, i] = result
        stats[f"tags_kept_{lang}"] += result is not None

    # ---- stage 2: sentence-by-sentence fallback (with retries for sentences that fail the checks)
    items, fallback = {}, {}
    for (lang, pid), paragraph in translated.items():
        if paragraph is not None:
            continue
        title, sentences = paragraphs[pid]
        texts = [clean(title)] + [clean(x) for x in sentences]
        for n, text in enumerate(texts):
            if text:
                items[lang, text, n == 0] = (sentence_prompts(text, lang), text, lang, n == 0, len(text) + 64)
        fallback[lang, pid] = texts
    sentence_tr, sentence_debug = translate_with_retries(cache, items, "2/5 sentence fallback", "sentence", stats)
    failed_parts = {}  # (lang, pid) -> [{source, output}] for the debug column of hotpotqa_dropped.csv
    for (lang, pid), texts in fallback.items():
        parts = [sentence_tr[lang, text, n == 0] if text else "" for n, text in enumerate(texts)]
        stats[f"paragraph_fallback_{lang}"] += 1
        if None in parts:
            failed_parts[lang, pid] = [sentence_debug[lang, text, n == 0] for n, text in enumerate(texts) if text and parts[n] is None]
        else:
            translated[lang, pid] = {"title": parts[0], "sentences": parts[1:]}
            stats[f"paragraph_fallback_ok_{lang}"] += 1

    # one translation per title, reused everywhere (context, supporting titles, question names)
    title_map = {lang: {} for lang in LANGS}
    for (lang, pid), paragraph in translated.items():
        if paragraph is not None:
            title_map[lang].setdefault(paragraphs[pid][0], paragraph["title"])

    contexts = {}  # (lang, i) -> dict, or a drop reason
    drop_debug = {}  # (lang, i) -> what went wrong, for hotpotqa_dropped.csv
    for lang in LANGS:
        for i, (_, sample) in enumerate(samples):
            titles = sample["context"]["title"]
            parts = [translated[lang, pid] for pid in sample_pids[i]]
            if any(p is None for p in parts):
                contexts[lang, i] = "paragraph_failed"
                drop_debug[lang, i] = {"failed_sentences": [
                    part for pid in dict.fromkeys(sample_pids[i]) if translated[lang, pid] is None for part in failed_parts.get((lang, pid), [])
                ]}
                continue
            names = {title: title_map[lang][title] for title in titles}
            if len(set(names[t] for t in titles)) != len(set(titles)):
                contexts[lang, i] = "title_collision"
                continue
            sentences = [p["sentences"] for p in parts]
            span = None
            if (lang, i) in tagged:  # the answer sentence translated with the tags replaces the same sentence
                j, k, _, _ = marks[i]
                sentences[j] = list(sentences[j])
                sentences[j][k], span = tagged[lang, i]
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

    # ---- stage 3: questions (with retries) + standalone answers
    items = {
        (lang, i): (question_prompts(context["names_block"], samples[i][1]["question"], lang), samples[i][1]["question"], lang, False, len(samples[i][1]["question"]) + 64)
        for (lang, i), context in contexts.items() if not isinstance(context, str)
    }
    questions, question_debug = translate_with_retries(cache, items, "3/5 questions", "question", stats)
    requests, answer_keys = [], {}
    for (lang, i), context in contexts.items():
        if isinstance(context, str):
            continue
        sample = samples[i][1]
        answer = sample["answer"].strip()
        if answer.lower() not in YES_NO[lang]:
            r = request(answer_prompt(context["names_block"], sample["question"], answer, lang), len(answer) + 48, answer)
            answer_keys[lang, i] = r["key"]
            requests.append(r)
    outputs = cache.run(requests, "3/5 answers")

    results = {}  # (lang, i) -> dict, or a drop reason
    need_span = []
    for (lang, i), context in contexts.items():
        if isinstance(context, str):
            results[lang, i] = context
            continue
        sample = samples[i][1]
        question = questions[lang, i]
        if question is None:
            results[lang, i] = "bad_question"
            drop_debug[lang, i] = question_debug[lang, i]
            continue
        answer = sample["answer"].strip()
        result = {"question": question, "context": context, "standalone": None, "answer": None, "source": None}
        results[lang, i] = result
        if answer.lower() in YES_NO[lang]:
            result["answer"], result["source"] = YES_NO[lang][answer.lower()], "yes_no"
            continue
        record = outputs[answer_keys[lang, i]]
        standalone = first_line(record["text"]).strip(" \"'«»„“”")
        if record["ok"] and short_enough(standalone, answer):
            result["standalone"] = standalone
        support = context["support"]
        candidates = [
            ("tags", context["marked_span"] if context["marked_span"] and context["marked_span"].lower() in support.lower() else None),
            ("standalone", find_answer(result["standalone"], support) if result["standalone"] else None),
            ("english", find_answer(answer, support)),
        ]
        for source, span in candidates:
            if short_enough(span, answer):
                result["answer"], result["source"] = polish_answer(span, support, answer), source
                break
        else:
            need_span.append((lang, i))

    # ---- stage 4: LLM span extraction, only where everything above failed
    requests, span_keys = [], {}
    for lang, i in need_span:
        sample = samples[i][1]
        r = request(span_prompt(sample["question"], sample["answer"].strip(), results[lang, i]["context"]["support"], lang), 96, sample["answer"].strip())
        span_keys[lang, i] = r["key"]
        requests.append(r)
    outputs = cache.run(requests, "4/5 answer spans")
    for lang, i in need_span:
        result = results[lang, i]
        record = outputs[span_keys[lang, i]]
        span = find_answer(first_line(record["text"]), result["context"]["support"]) if record["ok"] else None
        result["llm_span"] = first_line(record["text"])
        if not short_enough(span, samples[i][1]["answer"].strip()):
            results[lang, i] = {"reason": "answer_not_in_text", **result}
        elif not args.allow_llm_span:  # the pool is bigger than needed, so keep only the reliable answers
            result["answer"] = span
            results[lang, i] = {"reason": "answer_unreliable", **result}
        else:
            result["answer"], result["source"] = polish_answer(span, result["context"]["support"], samples[i][1]["answer"].strip()), "llm_span"

    # ---- stage 5: every translated answer is translated back to English and compared with the original
    requests, back_keys = [], {}
    for (lang, i), result in results.items():
        if isinstance(result, dict) and "reason" not in result and result["source"] != "yes_no":
            prompt = f"Translate the {LANGS[lang]} text into English. Return only the translation.\n\n{result['answer']}"
            r = request(prompt, len(result["answer"]) + 48, samples[i][1]["answer"].strip())
            back_keys[lang, i] = r["key"]
            requests.append(r)
    outputs = cache.run(requests, "5/5 answer check (back-translation)")
    for (lang, i), key in back_keys.items():
        result = results[lang, i]
        record = outputs[key]
        result["back_translation"] = first_line(record["text"])
        answer_en = samples[i][1]["answer"].strip()
        if not (record["ok"] and answers_agree(answer_en, result["back_translation"], result["answer"])):
            results[lang, i] = {"reason": "answer_mismatch", **result}
            stats[f"answer_mismatch_{lang}_{result['source']}"] += 1
        elif too_long(answer_en, result["back_translation"], result["answer"]):
            results[lang, i] = {"reason": "answer_too_long", **result}
            stats[f"answer_mismatch_{lang}_{result['source']}"] += 1

    # ---- per-sample format check of the final answers (so one bad answer never blocks the whole output)
    for (lang, i), result in list(results.items()):
        if isinstance(result, dict) and "reason" not in result and result["source"] != "yes_no":
            context = result["context"]
            text = " ".join(list(context["names"].values()) + [x for p in context["sentences"] for x in p])
            problem = answer_problem(result["answer"], samples[i][1]["answer"].strip(), text)
            if problem:
                results[lang, i] = {"reason": problem, **result}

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
                if (lang, i) in drop_debug:
                    debug[lang] = drop_debug[lang, i]
                continue
            if "reason" in result:
                reasons[lang] = result["reason"]
                debug[lang] = {
                    "question": result["question"],
                    "answer": result.get("answer"),
                    "back_translation": result.get("back_translation"),
                    "standalone": result["standalone"],
                    "llm_span": result.get("llm_span"),
                    "support": result["context"]["support"],
                }
                continue
            context = result["context"]
            aliases = [result["answer"], sample["answer"].strip()]
            if alias_ok(result["standalone"], result["answer"], sample["answer"].strip(), result["context"]["support"]):
                aliases.insert(1, result["standalone"])
            lang_rows[lang] = {
                **en,
                "question": result["question"],
                "answer": result["answer"],
                "answer_aliases": json.dumps(list(dict.fromkeys(aliases)), ensure_ascii=False),
                "supporting_titles": json.dumps([context["names"][t] for t in sample["supporting_facts"]["title"]], ensure_ascii=False),
                "context_titles": json.dumps([context["names"][t] for t in sample["context"]["title"]], ensure_ascii=False),
                "context_sentences": json.dumps(context["sentences"], ensure_ascii=False),
                "_source": result["source"],  # only for the statistics, not written to the CSV
                "_back": result.get("back_translation", ""),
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

    # the first --keep samples (dataset order) that passed everything; the rest of the pool is not used
    passed = {split: len(rows["en", split]) for split in SPLITS}
    for key in rows:
        rows[key] = rows[key][:args.keep]
    for lang in LANGS:
        for split in SPLITS:
            for row in rows[lang, split]:
                stats[f"answer_source_{lang}_{row['_source']}"] += 1

    final = {lang: [{"split": split, **row} for split in SPLITS for row in rows[lang, split]] for lang in ["en", *LANGS]}
    problems = validate_final(final)
    for lang, lang_rows in final.items():
        write_csv(OUT / lang / FINAL_NAME, lang_rows, ["split", *FIELDS])
    write_parallel_view(rows, OUT / "hotpotqa_parallel_view.csv")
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
        "source": {split: len(data[split]) for split in SPLITS},
        "passed": passed,
        "kept": kept,
        "dropped": len(dropped),
        "timings_s": TIMINGS,
        "stats": dict(sorted(stats.items())),
    }
    (OUT / "hotpotqa_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    report = build_report(meta, rows, stats, problems)
    (OUT / "hotpotqa_report.md").write_text(report, encoding="utf-8")
    print("\n" + report)

    # ---- install: data/{en,ru,sk}/hotpotQA.csv, only if every final check passed
    total = len(samples)
    drop_share = len(dropped) / total if total else 1.0
    for split in SPLITS:
        if kept[split] < args.keep:
            print(f"NOTE: only {kept[split]} {split} samples passed (wanted {args.keep}), use a bigger --n-samples")
    if problems:
        print(f"ERROR: {len(problems)} problems in the final data (see the report), NOT installed into data/:")
        for problem in problems[:20]:
            print("  -", problem)
    elif args.no_install or args.limit or args.backend == "echo":
        print(f"Not installed (test run or --no-install). Files: {OUT}/{{en,{','.join(LANGS)}}}/{FINAL_NAME}")
    elif drop_share > 0.25:
        print(f"WARNING: {drop_share:.0%} of the samples were dropped, this looks wrong. NOT installed into data/. Files: {OUT}")
    else:
        for lang, lang_rows in final.items():
            folder = DATA / lang
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.glob("hotpotqa_*.csv"):  # older formats: moved away, not deleted
                (OUT / "old_data" / lang).mkdir(parents=True, exist_ok=True)
                shutil.move(str(old), str(OUT / "old_data" / lang / old.name))
            write_csv(folder / FINAL_NAME, lang_rows, ["split", *FIELDS])
        print(f"Installed: {DATA}/{{en,{','.join(LANGS)}}}/{FINAL_NAME} "
              f"({', '.join(f'{kept[split]} {split}' for split in SPLITS)} rows per language, all final checks passed). "
              f"Report: {OUT / 'hotpotqa_report.md'}")


def validate_final(final):
    """Strict checks of the final files together. Returns a list of problems (empty = everything is fine)."""
    problems = []
    langs = list(final)
    en_rows = final["en"]
    if any(len(final[lang]) != len(en_rows) for lang in langs):
        return [f"different number of rows: { {lang: len(rows) for lang, rows in final.items()} }"]
    if len({row["id"] for row in en_rows}) != len(en_rows):
        problems.append("duplicate ids")
    bad_text = (OPEN, CLOSE, *PROMPT_PHRASES)
    for n, rows in enumerate(zip(*(final[lang] for lang in langs))):
        en = rows[0]
        answer_en = en["answer"].strip()
        titles_en = json.loads(en["context_titles"])
        sentences_en = json.loads(en["context_sentences"])
        support_en = [titles_en.index(t) for t in json.loads(en["supporting_titles"])]
        for lang, row in zip(langs, rows):
            where = f"row {n + 2} ({row['id']}, {lang})"
            for field in ("id", "split", "type", "level", "supporting_sent_ids"):
                if row[field] != en[field]:
                    problems.append(f"{where}: {field} differs from EN")
            if lang == "en":
                continue
            titles = json.loads(row["context_titles"])
            sentences = json.loads(row["context_sentences"])
            if [len(p) for p in sentences] != [len(p) for p in sentences_en] or len(titles) != len(titles_en):
                problems.append(f"{where}: context structure differs from EN")
            supporting = json.loads(row["supporting_titles"])
            if [titles.index(t) if t in titles else -1 for t in supporting] != support_en:
                problems.append(f"{where}: supporting titles do not point to the same paragraphs as EN")
            question, answer = row["question"], row["answer"]
            aliases = json.loads(row["answer_aliases"])
            if not question.strip() or "\n" in question:
                problems.append(f"{where}: bad question")
            if not answer.strip() or "\n" in answer or answer != answer.strip():
                problems.append(f"{where}: bad answer {answer!r}")
            if not aliases or aliases[0] != answer or answer_en not in aliases or any("\n" in a or not a.strip() for a in aliases):
                problems.append(f"{where}: bad aliases {aliases}")
            is_yes_no = answer_en.lower() in ("yes", "no")
            if is_yes_no != (answer in YES_NO[lang].values()) or (is_yes_no and answer != YES_NO[lang][answer_en.lower()]):
                problems.append(f"{where}: yes/no answer does not match EN")
            context = " ".join(titles + [x for p in sentences for x in p]).lower()
            if not is_yes_no and answer.lower() not in context:
                problems.append(f"{where}: answer not in the context")
            if not balanced(answer, answer_en):
                problems.append(f"{where}: unbalanced quotes in answer {answer!r}")
            text = (question + answer + row["context_sentences"] + row["context_titles"]).lower()
            if any(phrase.lower() in text for phrase in bad_text):
                problems.append(f"{where}: tags or prompt text left")
    return problems


def write_parallel_view(rows, path):
    """One file to look at the translations side by side (opens in Excel with correct letters).
    Only for reading: the experiments use the files in data/{en,ru,sk}/."""
    langs = ["en", *LANGS]
    fields = ["split", "id", "type", "level", *[f"question_{l}" for l in langs], *[f"answer_{l}" for l in langs],
              *[f"answer_back_to_en_{l}" for l in LANGS], *[f"aliases_{l}" for l in LANGS], *[f"supporting_titles_{l}" for l in langs]]
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for split in SPLITS:
            for parallel in zip(*(rows[l, split] for l in langs)):
                row = {"split": split, "id": parallel[0]["id"], "type": parallel[0]["type"], "level": parallel[0]["level"]}
                for l, r in zip(langs, parallel):
                    row[f"question_{l}"] = r["question"]
                    row[f"answer_{l}"] = r["answer"]
                    row[f"supporting_titles_{l}"] = ", ".join(json.loads(r["supporting_titles"]))
                    if l != "en":
                        row[f"aliases_{l}"] = " | ".join(json.loads(r["answer_aliases"]))
                        row[f"answer_back_to_en_{l}"] = r.get("_back", "")
                writer.writerow(row)


def build_report(meta, rows, stats, problems):
    """Short markdown report for the thesis: counts, drop reasons, answer sources, simple quality checks, examples."""
    import random
    rng = random.Random(cfg.SEED)
    langs = list(LANGS)
    lines = [
        "# HotpotQA translation report", "",
        f"Translator: `{meta['translator']}` ({meta['backend']}, greedy), created {meta['created']}.",
        "A sample is kept only if it is translated well in every language, so EN/RU/SK contain the same samples.", "",
        "## Samples", "",
        f"The first {args.keep} samples of each split (dataset order) that passed all checks in every language are used.", "",
        "| split | translated (pool) | passed all checks | used |", "|---|---|---|---|",
    ]
    for split in SPLITS:
        lines.append(f"| {split} | {meta['source'][split]} | {meta['passed'][split]} | {meta['kept'][split]} |")
    reasons = sorted({k.split("_", 2)[2] for k in stats if k.startswith("drop_")})
    lines += ["", "## Drop reasons in the pool (per language, one sample can fail in both)", "",
              "| reason | " + " | ".join(langs) + " |", "|---|" + "---|" * len(langs)]
    for reason in reasons:
        lines.append(f"| {reason} | " + " | ".join(str(stats.get(f"drop_{lang}_{reason}", 0)) for lang in langs) + " |")
    sources = sorted({k.split("_", 3)[3] for k in stats if k.startswith("answer_source_")})
    lines += ["", "## Where the answers come from (used samples)", "",
              "| source | " + " | ".join(langs) + " |", "|---|" + "---|" * len(langs)]
    for source in sources:
        lines.append(f"| {source} | " + " | ".join(str(stats.get(f"answer_source_{lang}_{source}", 0)) for lang in langs) + " |")

    lines += ["", "## Quality checks on the kept data", "", "| check | " + " | ".join(langs) + " |", "|---|" + "---|" * len(langs)]
    checks = {lang: Counter() for lang in langs}
    for lang in langs:
        for split in SPLITS:
            for en, row in zip(rows["en", split], rows[lang, split]):
                checks[lang]["samples"] += 1
                context = " ".join(s for p in json.loads(row["context_sentences"]) for s in p).lower()
                if row["answer"].lower() in context or row["answer"] in YES_NO[lang].values():
                    checks[lang]["answer_in_context"] += 1
                for en_par, tr_par in zip(json.loads(en["context_sentences"]), json.loads(row["context_sentences"])):
                    for en_sentence, tr_sentence in zip(en_par, tr_par):
                        if not en_sentence.strip():
                            continue
                        checks[lang]["sentences"] += 1
                        ratio = len(tr_sentence) / max(1, len(en_sentence.strip()))
                        if not 0.5 <= ratio <= 2.0:
                            checks[lang]["length_outlier"] += 1
    def pct(lang, key, base):
        return f"{100 * checks[lang][key] / max(1, checks[lang][base]):.1f}%"
    lines.append("| answer found in the translated context (or yes/no) | " + " | ".join(pct(l, "answer_in_context", "samples") for l in langs) + " |")
    lines.append("| sentences with length ratio outside 0.5–2.0 vs EN | " + " | ".join(pct(l, "length_outlier", "sentences") for l in langs) + " |")
    retried = {l: sum(v for k, v in stats.items() if k.startswith("retry_") and k.endswith(f"_{l}") and "_attempt0_" not in k) for l in langs}
    lines.append("| sentences/questions fixed by a retry prompt | " + " | ".join(str(retried[l]) for l in langs) + " |")
    mismatch = {l: sum(v for k, v in stats.items() if k.startswith(f"answer_mismatch_{l}_")) for l in langs}
    lines.append("| answers that did not match EN after back-translation (dropped, replaced from the pool) | "
                 + " | ".join(str(mismatch[l]) for l in langs) + " |")
    lines += ["", "## Final checks (all files together)", ""]
    if problems:
        lines += [f"**{len(problems)} problems, NOT installed:**", ""] + [f"- {p}" for p in problems[:50]]
    else:
        lines.append("All passed: same ids and order in every language, same type/level/supporting facts, same number of "
                     "paragraphs and sentences, supporting titles point to the same paragraphs, every answer is in its "
                     "context, yes/no answers match, aliases contain the English answer, quotes are closed, no tags or "
                     "prompt text left.")
    lines += ["", "Not checked here: smaller meaning errors in the context sentences (manual review of a sample).", "",
              "## Random examples", ""]
    for lang in langs:
        pairs = [(en, row) for split in SPLITS for en, row in zip(rows["en", split], rows[lang, split])]
        for en, row in rng.sample(pairs, min(5, len(pairs))):
            lines.append(f"- **EN:** {en['question']} → *{en['answer']}*  ")
            lines.append(f"  **{lang.upper()}:** {row['question']} → *{row['answer']}*")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
