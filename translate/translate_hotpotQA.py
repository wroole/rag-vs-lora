from pathlib import Path
from datasets import load_dataset
import torch, gc, csv, json, re
from transformers import AutoTokenizer, AutoModelForCausalLM
from rapidfuzz import fuzz
import sys
sys.path.insert(0, str(Path("..").resolve()))
import config as cfg

MODEL = cfg.TRANSLATOR
n_samples = 1000
data = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"validation[:{n_samples}]")
corpus_data = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"train[:{n_samples}]")
splits = {"validation": data, "train": corpus_data}
langs = {lang: settings["name"] for lang, settings in cfg.LANGS.items()}
yes_no = {lang: {"yes": settings["yes"], "no": settings["no"]} for lang, settings in cfg.LANGS.items()}
max_tokens = 1024
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")
result_dir = Path("../data")
for lang in ["en", *langs]:
    (result_dir / lang).mkdir(exist_ok=True, parents=True)
dropped_output = result_dir / "hotpotqa_dropped.csv"

def load_model(model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    model.eval()
    model.config.use_cache = True
    return model, tokenizer

@torch.inference_mode()
def generate_answers(model, tokenizer, prompts):
    inputs = tokenizer.apply_chat_template(
        [[{"role": "user", "content": prompt}] for prompt in prompts],
        tokenize=True,
        add_generation_prompt=True,
        padding=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    input_length = inputs["input_ids"].shape[1]
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.0,
        pad_token_id=tokenizer.pad_token_id
    )
    generated_tokens = outputs[:, input_length:]

    return [text.strip() for text in tokenizer.batch_decode(
        generated_tokens,
        skip_special_tokens=True,
    )]

def save_results_to_csv(results, output):
    is_new = not output.exists()
    with open(output, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        if is_new:
            writer.writeheader()
        writer.writerows(results)

def build_prompt(task, text, lang):
    instructions = {
        "paragraph": (
            f"Translate the text below from English into {langs[lang]}. "
            "Every line starts with a number in square brackets. Line [0] is the title. "
            "Return the same numbers in the same order, one translated line per number. "
            "Do not merge, split, skip or add lines. Do not add comments.\n\n"
        ),
        "sentence": f"Translate the text from English into {langs[lang]}. Return only the translation.\n\n",
        "question": (
            f"Translate the question from English into {langs[lang]}. "
            "Use the given translations of names. Return only the translated question.\n\n"
        ),
        "answer": (
            f"Find in the {langs[lang]} text the fragment that means the same as the English answer. "
            "Copy it exactly as it is written in the text. Return only the fragment.\n\n"
        ),
    }
    return instructions[task] + text

def parse_paragraph(text, sentences):
    found = {}
    for line in text.splitlines():
        match = re.match(r"^\s*\[(\d+)\]\s*(.*)$", line)
        if match and match.group(2).strip():
            found[int(match.group(1))] = match.group(2).strip()
    expected = [0] + [i + 1 for i, sentence in enumerate(sentences) if sentence.strip()]
    if sorted(found) != expected:
        return None
    return {"title": found[0], "sentences": [found.get(i + 1, "") for i in range(len(sentences))]}

def find_answer(answer, text):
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
            candidate = text[words[k].start():words[k + size - 1].end()].strip(".,;:!?()\"'«»„“")
            score = fuzz.ratio(answer.lower(), candidate.lower())
            if score > best_score:
                best, best_score = candidate, score
    return best if best_score >= 80 else None

model, tokenizer = load_model(MODEL)
for split, split_data in splits.items():
    for i, sample in enumerate(split_data):
        rows = {"en": {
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
        }}
        reasons = {}
        for lang in langs:
            titles = sample["context"]["title"]
            sentences = sample["context"]["sentences"]
            sources = [
                "\n".join([f"[0] {title}"] + [f"[{k + 1}] {s.strip()}" for k, s in enumerate(paragraph) if s.strip()])
                for title, paragraph in zip(titles, sentences)
            ]
            translations = generate_answers(model, tokenizer, [build_prompt("paragraph", text, lang) for text in sources])
            context = [parse_paragraph(text, paragraph) for text, paragraph in zip(translations, sentences)]
            for j, paragraph in enumerate(context):
                if paragraph is None:
                    texts = [titles[j]] + [s.strip() for s in sentences[j]]
                    nonempty = [text for text in texts if text]
                    parts = dict(zip(nonempty, generate_answers(model, tokenizer, [build_prompt("sentence", text, lang) for text in nonempty])))
                    texts = [parts[text].split("\n")[0] if text else "" for text in texts]
                    context[j] = {"title": texts[0], "sentences": texts[1:]}

            title_map = {title: paragraph["title"] for title, paragraph in zip(titles, context)}
            support_titles = list(dict.fromkeys(sample["supporting_facts"]["title"]))
            support = "\n\n".join(
                title_map[title] + "\n" + " ".join(context[titles.index(title)]["sentences"])
                for title in support_titles
            )
            names = "\n".join(f"{title} -> {title_map[title]}" for title in support_titles)
            question = generate_answers(model, tokenizer, [build_prompt(
                "question",
                f"Names:\n{names}\n\nQuestion: {sample['question']}",
                lang,
            )])[0].split("\n")[0].strip()

            answer = sample["answer"].strip()
            if answer.lower() in yes_no[lang]:
                aliases = [yes_no[lang][answer.lower()]]
            else:
                span = generate_answers(model, tokenizer, [build_prompt(
                    "answer",
                    f"English question: {sample['question']}\n"
                    f"English answer: {answer}\n\n"
                    f"{langs[lang]} text:\n{support}",
                    lang,
                )])[0].split("\n")[0].strip(" \"'«»„“")
                span = find_answer(span, support)
                aliases = [span, answer] if span else []

            if len(set(title_map.values())) != len(titles):
                reasons[lang] = "title_collision"
            elif not question:
                reasons[lang] = "empty_question"
            elif not aliases:
                reasons[lang] = "answer_not_in_text"
            else:
                rows[lang] = {
                    "id": sample["id"],
                    "question": question,
                    "answer": aliases[0],
                    "answer_aliases": json.dumps(list(dict.fromkeys(aliases)), ensure_ascii=False),
                    "type": sample["type"],
                    "level": sample["level"],
                    "supporting_titles": json.dumps([title_map[title] for title in sample["supporting_facts"]["title"]], ensure_ascii=False),
                    "supporting_sent_ids": json.dumps(sample["supporting_facts"]["sent_id"]),
                    "context_titles": json.dumps([paragraph["title"] for paragraph in context], ensure_ascii=False),
                    "context_sentences": json.dumps([paragraph["sentences"] for paragraph in context], ensure_ascii=False),
                }
        if reasons:
            save_results_to_csv([{
                "id": sample["id"],
                "split": split,
                **{f"reason_{lang}": reasons.get(lang, "") for lang in langs},
            }], dropped_output)
        else:
            for lang in [*langs, "en"]:
                save_results_to_csv([rows[lang]], result_dir / lang / f"hotpotqa_{split}.csv")
        print(f"{split} | {i + 1}/{len(split_data)} | {reasons or 'ok'}", end="\r")
del model
gc.collect()
torch.cuda.empty_cache()
