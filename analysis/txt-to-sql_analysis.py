#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import re, sqlite3
from pathlib import Path
from contextlib import closing
from collections import Counter
from huggingface_hub import hf_hub_download


# In[ ]:


def sql_tokens(text):
    return re.findall(r"\w+|[^\w\s]", text.strip().removesuffix(";").lower())
def exact_match_score(prediction, correct_answer):
    return sql_tokens(prediction) == sql_tokens(correct_answer)
def f1_score(prediction, correct_answer):
    pred_tokens = sql_tokens(prediction)
    correct_tokens = sql_tokens(correct_answer)
    common = Counter(pred_tokens) & Counter(correct_tokens)
    matches = sum(common.values())
    if matches == 0:
        return 0.0
    precision = matches / len(pred_tokens)
    recall = matches / len(correct_tokens)
    return 2 * (precision * recall) / (precision + recall)
def clean_sql(text):
    text = text.strip()
    match = re.fullmatch(r"```(?:sql|sqlite)?\s*\n(.*?)\n```", text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        text = match.group(1).strip()
    return re.sub(r"^SQL\s*:\s*", "", text, flags=re.IGNORECASE,).strip()
def check_sql(query, db_id):
    db_path = hf_hub_download(repo_id="target-benchmark/spider-corpus", repo_type="dataset", filename=f"validation_database/{db_id}/{db_id}.sqlite")
    with closing(sqlite3.connect(Path(db_path).as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("PRAGMA query_only = ON")
        try:
            with closing(conn.cursor()) as cursor:
                cursor.execute(query)
                if cursor.description is None:
                    return False
                cursor.fetchall()
                return True
        except sqlite3.Error:
            return False


# In[ ]:


path = "../results/4b/txt-to-sql"
df = pd.read_csv(f"{path}/answers.csv", keep_default_na=False)
groups = ["model", "variant", "use_rag"]
df["prediction_sql"] = df["prediction"].map(clean_sql)
df["em"] = df.apply(
    lambda row: int(
        exact_match_score(row["prediction_sql"], row["correct_answer"])
    ),
    axis=1,
)

df["f1"] = df.apply(
    lambda row: f1_score(
        row["prediction_sql"], row["correct_answer"]
    ),
    axis=1,
)

df["sql_valid"] = df.apply(
    lambda row: check_sql(row["prediction_sql"], row["db_id"]),
    axis=1,
)
summary = (
    df.groupby(groups)[["em", "f1", "sql_valid"]]
    .mean()
    .mul(100)
    .round(2)
)
summary["answer_time_ms"] = (df.groupby(groups)["answer_time_ms"].mean().round(2))
summary["peak_vram_mib"] = (df.groupby(groups)["peak_memory_mb"].max().round(2))
summary["questions"] = df.groupby(groups).size()
summary = summary.reset_index()
summary = summary.sort_values(by=["f1"], ascending=False)
summary


# In[ ]:


summary.to_csv(
    path + "/metrics_summary_clean.csv",
    index=False,
    encoding="utf-8-sig",
)

