# Multilingual experiments

I tested Gemma 3 and Qwen3.5 in 4B and 27B sizes on English, Russian, and Slovak. As in Part 2, I compared four settings: Base, Base + RAG, LoRA, and LoRA + RAG.

## Translation and data preparation

I used EuroLLM-9B-Instruct to translate English examples into Russian and Slovak. For HotpotQA, I translated the questions, answers, and document text. I checked that translated answers matched the supporting text. For Spider, I translated the questions and kept the original SQL queries, database schemas, and values.

I kept the same example IDs in all three languages. If a translation failed the checks, I left that example out of all three versions. The final datasets contain 1,000 training and 1,000 validation examples per language for HotpotQA, and 1,000 training and 967 validation examples per language for Spider.

### How this English version differs from Part 2

The English text comes from the original datasets. In this part, I kept the English examples that match the selected Russian and Slovak translations. This lets me test the same questions in all three languages.

| Experiment | English data in Part 2 and Part 3 |
| --- | --- |
| Document retrieval and regular QA | Both parts use 1,000 HotpotQA validation questions. They share 797 questions. The rest of the Part 3 set comes from the selection made during translation and filtering. |
| Supporting documents and known answers | Part 2 uses HotpotQA validation questions. Part 3 uses the training questions selected for the multilingual dataset. |
| Text-to-SQL | Part 2 uses 1,034 Spider validation questions. Part 3 keeps 967 of those questions in all three language versions. |

See the [translation code](translation/) and [aligned datasets](data/).

## How to read the tables

Each cell shows three values in this order: **EN / RU / SK**. The first is English, the second is Russian, and the third is Slovak.

- **Answer F1** measures how many words overlap between the answer and the reference. It gives partial credit.
- **Answer EM** counts exact matches with the reference in the question’s language after applying the scoring rules.
- **Answer F1 with English** uses the higher F1 score from two comparisons: one with the reference in the question’s language and one with the English reference.
- **Answer EM with English** also accepts an exact match with the original English reference.

The scores for English questions stay the same when the English reference is included. Generation time is averaged per answer and excludes search and indexing. GPU memory is peak PyTorch allocation in MiB.

## Retrieval quality across languages

Before comparing the answers, I tested how well EmbeddingGemma finds the right documents in English, Russian, and Slovak. I checked the top 1, 3, and 5 results for 1,000 questions per language.

Recall is the share of supporting documents that the search found, averaged across questions. All support is the percentage of questions for which it found every supporting document.

| Search collection | Language | Recall@5 (%) | All support@5 (%) |
| --- | --- | ---: | ---: |
| All documents | English | 87.20 | 75.4 |
| All documents | Russian | 82.60 | 67.4 |
| All documents | Slovak | 79.95 | 62.3 |
| Supporting documents only | English | 96.25 | 92.5 |
| Supporting documents only | Russian | 91.45 | 83.5 |
| Supporting documents only | Slovak | 90.50 | 81.4 |

![Retrieval quality by language and corpus](results/chart/rag_quality.png)

When the collection contained the exact question and its reference answer, the correct pair ranked first for 100% of questions in all three languages.

In the full document collection, search found all supporting documents more often in Russian than in Slovak. The models still scored higher on Slovak answers in the response evaluation. This shows why I measured search quality and answer quality separately.

[Retrieval notebook](experiments/rag_experiment.ipynb) · [Full retrieval results](results/rag/metrics_summary.csv)

## 1. Document retrieval

**Purpose.** I tested whether RAG helps when useful documents are mixed with unrelated ones. In the pilot, each question had its own set of 10 documents. Here, I combined the documents from 1,000 HotpotQA validation questions into one collection. For each question, I used EmbeddingGemma to find the five most relevant documents.

**Example use.** A support assistant searches manuals and help articles to answer a customer’s question.


**Answer F1 · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 20.74 / 7.81 / 11.48 | 8.70 / 5.39 / 5.51 | 32.55 / 19.40 / 24.96 | 19.11 / 12.90 / 20.01 |
| Base + RAG | 54.58 / 20.04 / 31.62 | 46.60 / 16.33 / 22.41 | 62.80 / 40.12 / 45.42 | 64.69 / 35.42 / 43.54 |
| LoRA | 23.23 / 9.80 / 10.30 | 18.15 / 5.00 / 11.22 | 31.75 / 18.44 / 23.89 | 19.95 / 17.37 / 22.15 |
| LoRA + RAG | 57.02 / 31.57 / 38.56 | 60.02 / 20.68 / 34.47 | 60.04 / 37.08 / 43.93 | 65.41 / 39.34 / 44.64 |

![Document retrieval F1 by model, setting, and language](results/chart/documents_chart.png)

**Results.** RAG improved F1 in all 24 matched comparisons. At `k=5`, retrieval found all supporting documents for 75.4% of English questions, 67.4% of Russian questions, and 62.3% of Slovak questions. With LoRA + RAG, Qwen3.5 27B scored 5.39 F1 points higher than 4B in English. Generation time rose from 311 to 479 ms, and peak GPU memory rose from 3,665 to 18,322 MiB. In Russian and Slovak, Gemma 3 4B scored higher than Qwen3.5 4B in the same setting.

<details>
<summary>Detailed metrics</summary>

**Answer EM (%) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 15.80 / 6.50 / 9.80 | 7.50 / 5.30 / 5.40 | 25.90 / 15.00 / 18.90 | 16.10 / 11.10 / 16.30 |
| Base + RAG | 43.30 / 16.00 / 24.20 | 39.10 / 13.90 / 18.50 | 51.70 / 31.40 / 35.40 | 52.70 / 27.00 / 33.50 |
| LoRA | 17.20 / 8.00 / 9.00 | 14.10 / 5.00 / 9.30 | 24.40 / 14.10 / 18.10 | 16.00 / 13.30 / 16.90 |
| LoRA + RAG | 45.50 / 22.80 / 28.80 | 48.60 / 17.40 / 26.70 | 49.40 / 28.50 / 33.90 | 53.40 / 29.30 / 34.60 |

**Answer EM with English (%) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 15.80 / 6.90 / 10.20 | 7.50 / 5.30 / 5.40 | 25.90 / 16.10 / 20.10 | 16.10 / 11.60 / 16.90 |
| Base + RAG | 43.30 / 16.70 / 25.70 | 39.10 / 13.90 / 19.50 | 51.70 / 32.60 / 38.10 | 52.70 / 28.30 / 35.50 |
| LoRA | 17.20 / 8.40 / 9.50 | 14.10 / 5.00 / 9.70 | 24.40 / 15.10 / 19.20 | 16.00 / 13.60 / 17.90 |
| LoRA + RAG | 45.50 / 23.90 / 30.90 | 48.60 / 17.50 / 28.30 | 49.40 / 29.40 / 36.70 | 53.40 / 30.70 / 36.70 |

**Answer F1 with English · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 20.74 / 8.12 / 12.02 | 8.70 / 5.39 / 5.57 | 32.55 / 20.47 / 26.60 | 19.11 / 13.42 / 20.67 |
| Base + RAG | 54.58 / 20.80 / 33.14 | 46.60 / 16.33 / 23.45 | 62.80 / 41.30 / 48.35 | 64.69 / 36.71 / 45.91 |
| LoRA | 23.23 / 10.13 / 10.79 | 18.15 / 5.00 / 12.00 | 31.75 / 19.44 / 25.29 | 19.95 / 17.71 / 23.13 |
| LoRA + RAG | 57.02 / 32.65 / 41.00 | 60.02 / 20.79 / 36.54 | 60.04 / 37.72 / 47.17 | 65.41 / 40.70 / 47.37 |

**Generation time (ms) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 94 / 123 / 120 | 137 / 131 / 144 | 192 / 313 / 287 | 252 / 266 / 282 |
| Base + RAG | 148 / 179 / 143 | 206 / 189 / 195 | 276 / 391 / 353 | 335 / 403 / 391 |
| LoRA | 191 / 241 / 184 | 313 / 210 / 437 | 276 / 513 / 489 | 625 / 578 / 570 |
| LoRA + RAG | 179 / 287 / 291 | 311 / 296 / 369 | 378 / 563 / 547 | 479 / 645 / 612 |

**Peak GPU memory (MiB) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 3,184 / 3,189 / 3,196 | 3,292 / 3,308 / 3,316 | 15,859 / 15,873 / 15,894 | 17,467 / 17,474 / 17,481 |
| Base + RAG | 3,523 / 3,654 / 3,779 | 3,523 / 3,637 / 3,733 | 16,916 / 17,321 / 17,690 | 17,772 / 17,917 / 18,079 |
| LoRA | 3,298 / 3,303 / 3,309 | 3,416 / 3,432 / 3,440 | 16,310 / 16,325 / 16,345 | 17,921 / 17,928 / 17,932 |
| LoRA + RAG | 3,745 / 3,934 / 4,105 | 3,665 / 3,782 / 3,888 | 17,470 / 17,994 / 18,477 | 18,322 / 18,537 / 18,737 |

</details>

[Experiment notebook](experiments/documents_experiment.ipynb) · [Retrieval results](results/rag/metrics_summary.csv)

## 2. Supporting document retrieval

**Purpose.** I tested what happens when the collection contains only documents marked as useful for answering the questions. This was a control experiment. I built the collection from the evaluation questions and trained the LoRA adapters on those same questions.

**Example use.** A support assistant searches the company’s manuals and help articles for the customer’s product model. This helps it find the right instructions and avoid using documents about other products or companies.

**Answer F1 · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 23.44 / 7.34 / 10.09 | 10.15 / 5.12 / 6.06 | 38.78 / 20.66 / 27.01 | 21.48 / 15.32 / 21.72 |
| Base + RAG | 71.51 / 25.06 / 38.84 | 64.12 / 21.60 / 30.61 | 80.84 / 50.97 / 60.54 | 81.49 / 49.33 / 58.46 |
| LoRA | 26.85 / 11.07 / 10.08 | 19.31 / 5.00 / 11.77 | 37.33 / 21.77 / 27.69 | 25.50 / 20.84 / 26.01 |
| LoRA + RAG | 71.18 / 40.72 / 52.39 | 79.15 / 26.16 / 46.27 | 77.96 / 48.36 / 58.01 | 81.77 / 51.90 / 60.15 |

![Supporting document retrieval F1 by model, setting, and language](results/chart/correct_documents_chart.png)

**Results.** RAG improved F1 in all 24 matched comparisons. The average gain was 35.11 points for 4B and 37.97 for 27B. With Qwen3.5 LoRA + RAG in English, F1 rose from 79.15 at 4B to 81.77 at 27B. Generation time rose from 317 to 491 ms, and memory rose from 3,569 to 18,132 MiB. This control uses a filtered document collection and a different set of questions from the first experiment.

<details>
<summary>Detailed metrics</summary>

**Answer EM (%) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 18.90 / 6.30 / 9.00 | 9.10 / 5.00 / 5.80 | 32.50 / 16.40 / 22.00 | 18.50 / 12.80 / 18.40 |
| Base + RAG | 64.80 / 21.50 / 34.00 | 58.90 / 18.10 / 27.10 | 74.30 / 42.80 / 53.00 | 74.40 / 39.80 / 49.60 |
| LoRA | 21.60 / 8.90 / 9.10 | 15.60 / 5.00 / 9.90 | 31.80 / 17.00 / 22.60 | 22.00 / 16.80 / 21.50 |
| LoRA + RAG | 62.80 / 32.40 / 44.10 | 72.90 / 21.10 / 38.80 | 70.30 / 39.50 / 50.10 | 74.50 / 41.80 / 52.00 |

**Answer EM with English (%) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 18.90 / 6.40 / 9.50 | 9.10 / 5.00 / 5.90 | 32.50 / 17.20 / 24.10 | 18.50 / 13.30 / 20.00 |
| Base + RAG | 64.80 / 21.90 / 36.60 | 58.90 / 18.40 / 28.30 | 74.30 / 44.00 / 56.60 | 74.40 / 40.90 / 52.80 |
| LoRA | 21.60 / 9.10 / 9.60 | 15.60 / 5.00 / 10.40 | 31.80 / 17.60 / 24.60 | 22.00 / 17.40 / 23.30 |
| LoRA + RAG | 62.80 / 33.20 / 47.20 | 72.90 / 21.30 / 41.40 | 70.30 / 40.60 / 54.00 | 74.50 / 43.00 / 55.20 |

**Answer F1 with English · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 23.44 / 7.44 / 10.58 | 10.15 / 5.12 / 6.30 | 38.78 / 21.50 / 29.24 | 21.48 / 15.76 / 23.25 |
| Base + RAG | 71.51 / 25.42 / 41.46 | 64.12 / 21.77 / 31.79 | 80.84 / 52.20 / 63.94 | 81.49 / 50.41 / 61.42 |
| LoRA | 26.85 / 11.32 / 10.57 | 19.31 / 5.00 / 12.31 | 37.33 / 22.43 / 30.10 | 25.50 / 21.37 / 27.86 |
| LoRA + RAG | 71.18 / 41.54 / 55.50 | 79.15 / 26.29 / 48.84 | 77.96 / 49.39 / 61.67 | 81.77 / 53.04 / 63.07 |

**Generation time (ms) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 101 / 107 / 127 | 136 / 136 / 144 | 200 / 319 / 297 | 248 / 282 / 333 |
| Base + RAG | 142 / 150 / 140 | 214 / 193 / 186 | 275 / 380 / 335 | 330 / 400 / 364 |
| LoRA | 182 / 251 / 190 | 320 / 216 / 451 | 291 / 506 / 505 | 566 / 641 / 564 |
| LoRA + RAG | 181 / 289 / 248 | 317 / 324 / 381 | 397 / 564 / 537 | 491 / 646 / 607 |

**Peak GPU memory (MiB) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 3,201 / 3,211 / 3,208 | 3,315 / 3,317 / 3,316 | 15,910 / 15,944 / 15,937 | 17,483 / 17,492 / 17,491 |
| Base + RAG | 3,408 / 3,503 / 3,498 | 3,435 / 3,516 / 3,513 | 16,542 / 16,857 / 16,837 | 17,664 / 17,763 / 17,756 |
| LoRA | 3,314 / 3,324 / 3,323 | 3,439 / 3,439 / 3,439 | 16,361 / 16,396 / 16,389 | 17,937 / 17,945 / 17,945 |
| LoRA + RAG | 3,570 / 3,716 / 3,707 | 3,569 / 3,656 / 3,654 | 16,993 / 17,387 / 17,368 | 18,132 / 18,314 / 18,299 |

</details>

[Experiment notebook](experiments/correct_documents_experiment.ipynb)

## 3. Known question–answer retrieval

**Purpose.** I tested whether the model could find and use a known answer. The collection contained each evaluation question and its correct answer. I trained the LoRA adapters on the same question–answer pairs.

**Example use.** An FAQ assistant finds and returns an approved answer to a question already covered in the FAQ.

**Answer F1 · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 23.44 / 7.34 / 10.09 | 10.15 / 5.12 / 6.06 | 38.78 / 20.66 / 27.01 | 21.48 / 15.32 / 21.72 |
| Base + RAG | 97.50 / 20.82 / 66.41 | 40.42 / 19.59 / 57.05 | 99.70 / 97.09 / 97.79 | 99.35 / 86.94 / 93.49 |
| LoRA | 77.25 / 53.32 / 64.65 | 77.42 / 61.29 / 67.49 | 96.24 / 89.86 / 93.39 | 91.47 / 76.71 / 83.03 |
| LoRA + RAG | 94.08 / 95.72 / 94.27 | 99.66 / 95.86 / 98.68 | 99.93 / 96.58 / 99.16 | 99.52 / 97.24 / 99.52 |

![Known-answer F1 by model, setting, and language](results/chart/correct_qa_chart.png)

**Results.** In the retrieval check, the exact question–answer pair ranked first for every question in all three languages. Gemma 3 4B Base + RAG still often answered `yes` to Russian questions that needed a specific answer. Its F1 was 20.82, compared with 97.09 for Gemma 3 27B in the same setting. With LoRA + RAG, the average gain from 4B to 27B was 2.28 F1 points. For Qwen3.5 in Russian, F1 rose from 95.86 to 97.24, generation time from 385 to 603 ms, and memory from 3,478 to 18,031 MiB.

<details>
<summary>Detailed metrics</summary>

**Answer EM (%) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 18.90 / 6.30 / 9.00 | 9.10 / 5.00 / 5.80 | 32.50 / 16.40 / 22.00 | 18.50 / 12.80 / 18.40 |
| Base + RAG | 96.80 / 20.00 / 63.80 | 39.90 / 19.00 / 55.80 | 99.10 / 95.20 / 97.10 | 98.40 / 83.60 / 91.80 |
| LoRA | 73.00 / 48.10 / 60.40 | 73.80 / 56.20 / 63.00 | 95.30 / 87.90 / 92.00 | 89.30 / 72.90 / 79.80 |
| LoRA + RAG | 92.70 / 94.40 / 92.80 | 99.50 / 94.90 / 98.00 | 99.90 / 95.40 / 99.00 | 99.00 / 96.50 / 99.00 |

**Answer EM with English (%) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 18.90 / 6.40 / 9.50 | 9.10 / 5.00 / 5.90 | 32.50 / 17.20 / 24.10 | 18.50 / 13.30 / 20.00 |
| Base + RAG | 96.80 / 20.00 / 64.50 | 39.90 / 19.00 / 56.40 | 99.10 / 95.20 / 97.90 | 98.40 / 83.70 / 94.00 |
| LoRA | 73.00 / 48.60 / 61.30 | 73.80 / 56.50 / 64.20 | 95.30 / 88.00 / 92.30 | 89.30 / 73.10 / 80.00 |
| LoRA + RAG | 92.70 / 94.90 / 93.40 | 99.50 / 95.30 / 98.20 | 99.90 / 95.70 / 99.20 | 99.00 / 97.10 / 99.00 |

**Answer F1 with English · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 23.44 / 7.44 / 10.58 | 10.15 / 5.12 / 6.30 | 38.78 / 21.50 / 29.24 | 21.48 / 15.76 / 23.25 |
| Base + RAG | 97.50 / 20.84 / 67.12 | 40.42 / 19.59 / 57.68 | 99.70 / 97.09 / 98.71 | 99.35 / 87.04 / 95.63 |
| LoRA | 77.25 / 54.02 / 65.69 | 77.42 / 61.67 / 68.77 | 96.24 / 89.98 / 93.70 | 91.47 / 77.00 / 83.31 |
| LoRA + RAG | 94.08 / 96.03 / 94.97 | 99.66 / 96.23 / 98.94 | 99.93 / 96.83 / 99.36 | 99.52 / 97.85 / 99.52 |

**Generation time (ms) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 102 / 107 / 117 | 132 / 131 / 138 | 197 / 310 / 288 | 243 / 279 / 325 |
| Base + RAG | 127 / 92 / 125 | 166 / 146 / 179 | 235 / 311 / 286 | 287 / 346 / 298 |
| LoRA | 187 / 248 / 212 | 312 / 386 / 341 | 355 / 483 / 390 | 475 / 604 / 508 |
| LoRA + RAG | 189 / 244 / 208 | 313 / 385 / 336 | 372 / 487 / 420 | 475 / 603 / 516 |

**Peak GPU memory (MiB) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 3,201 / 3,211 / 3,208 | 3,315 / 3,316 / 3,315 | 15,910 / 15,943 / 15,937 | 17,483 / 17,492 / 17,492 |
| Base + RAG | 3,280 / 3,307 / 3,330 | 3,342 / 3,353 / 3,366 | 16,126 / 16,215 / 16,275 | 17,546 / 17,576 / 17,588 |
| LoRA | 3,314 / 3,324 / 3,323 | 3,439 / 3,439 / 3,439 | 16,361 / 16,395 / 16,388 | 17,937 / 17,945 / 17,945 |
| LoRA + RAG | 3,386 / 3,426 / 3,456 | 3,461 / 3,478 / 3,497 | 16,578 / 16,668 / 16,728 | 18,001 / 18,031 / 18,045 |

</details>

[Experiment notebook](experiments/correct_qa_experiment.ipynb) · [Retrieval results](results/rag/metrics_summary.csv)

## 4. Question–answer retrieval for new questions

**Purpose.** I tested whether similar question–answer pairs help the model answer new questions. I used 1,000 training questions to train LoRA and build the search collection. I then tested the models on 1,000 separate validation questions.

**Example use.** A help-desk assistant searches past cases for examples that may help solve a new problem.

**Answer F1 · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 20.74 / 7.81 / 11.48 | 8.70 / 5.39 / 5.51 | 32.55 / 19.40 / 24.96 | 19.11 / 12.90 / 20.01 |
| Base + RAG | 16.16 / 6.56 / 9.22 | 9.62 / 7.82 / 9.54 | 26.04 / 16.18 / 22.86 | 13.48 / 8.11 / 12.86 |
| LoRA | 25.98 / 15.76 / 18.50 | 27.48 / 16.81 / 18.68 | 36.44 / 22.51 / 28.93 | 35.25 / 21.89 / 26.39 |
| LoRA + RAG | 26.97 / 14.44 / 18.65 | 27.04 / 16.96 / 17.56 | 36.64 / 22.33 / 28.66 | 35.62 / 23.44 / 26.89 |

![New-question F1 by model, setting, and language](results/chart/qa_chart.png)

**Results.** LoRA improved F1 in all 24 matched comparisons. RAG helped in 10 of 24 comparisons. On average, it lowered F1 by 0.19 points for 4B and 2.27 for 27B. For base Qwen3.5 27B in English, RAG increased the share of `unknown` answers from 32.3% to 81.8%. For Slovak Gemma 3 with LoRA, moving from 4B to 27B raised F1 from 18.50 to 28.93. Generation time rose from 205 to 408 ms, and memory rose from 3,309 to 16,345 MiB.

<details>
<summary>Detailed metrics</summary>

**Answer EM (%) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 15.80 / 6.50 / 9.80 | 7.50 / 5.30 / 5.40 | 25.90 / 15.00 / 18.90 | 16.10 / 11.10 / 16.30 |
| Base + RAG | 11.40 / 6.00 / 7.50 | 8.10 / 7.10 / 8.20 | 20.50 / 12.20 / 16.50 | 12.00 / 7.40 / 10.60 |
| LoRA | 18.10 / 11.70 / 13.10 | 18.90 / 11.70 / 12.50 | 26.60 / 16.80 / 21.60 | 26.50 / 16.50 / 19.30 |
| LoRA + RAG | 19.00 / 10.70 / 13.50 | 19.60 / 12.10 / 13.00 | 26.20 / 17.40 / 21.10 | 26.30 / 17.80 / 19.70 |

**Answer EM with English (%) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 15.80 / 6.90 / 10.20 | 7.50 / 5.30 / 5.40 | 25.90 / 16.10 / 20.10 | 16.10 / 11.60 / 16.90 |
| Base + RAG | 11.40 / 6.20 / 7.70 | 8.10 / 7.30 / 8.40 | 20.50 / 12.80 / 17.70 | 12.00 / 7.70 / 11.60 |
| LoRA | 18.10 / 13.00 / 14.30 | 18.90 / 12.80 / 13.50 | 26.60 / 18.60 / 23.50 | 26.50 / 17.90 / 21.10 |
| LoRA + RAG | 19.00 / 11.80 / 14.40 | 19.60 / 13.30 / 13.90 | 26.20 / 19.00 / 23.00 | 26.30 / 19.30 / 21.40 |

**Answer F1 with English · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 20.74 / 8.12 / 12.02 | 8.70 / 5.39 / 5.57 | 32.55 / 20.47 / 26.60 | 19.11 / 13.42 / 20.67 |
| Base + RAG | 16.16 / 6.76 / 9.42 | 9.62 / 7.97 / 9.91 | 26.04 / 17.12 / 24.26 | 13.48 / 8.41 / 13.80 |
| LoRA | 25.98 / 17.17 / 20.07 | 27.48 / 18.03 / 19.96 | 36.44 / 24.56 / 31.21 | 35.25 / 23.40 / 28.33 |
| LoRA + RAG | 26.97 / 15.60 / 20.09 | 27.04 / 18.31 / 18.76 | 36.64 / 24.47 / 30.98 | 35.62 / 25.14 / 29.10 |

**Generation time (ms) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 98 / 107 / 122 | 137 / 129 / 142 | 199 / 330 / 307 | 256 / 269 / 283 |
| Base + RAG | 102 / 112 / 114 | 143 / 159 / 195 | 193 / 329 / 295 | 168 / 251 / 248 |
| LoRA | 191 / 251 / 205 | 309 / 388 / 354 | 378 / 503 / 408 | 475 / 609 / 507 |
| LoRA + RAG | 192 / 249 / 205 | 343 / 395 / 328 | 384 / 509 / 427 | 483 / 602 / 522 |

**Peak GPU memory (MiB) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 3,184 / 3,189 / 3,196 | 3,292 / 3,311 / 3,315 | 15,859 / 15,874 / 15,894 | 17,467 / 17,474 / 17,480 |
| Base + RAG | 3,247 / 3,285 / 3,296 | 3,333 / 3,344 / 3,350 | 16,070 / 16,147 / 16,186 | 17,542 / 17,551 / 17,571 |
| LoRA | 3,298 / 3,303 / 3,309 | 3,416 / 3,435 / 3,439 | 16,310 / 16,325 / 16,345 | 17,922 / 17,929 / 17,933 |
| LoRA + RAG | 3,361 / 3,393 / 3,408 | 3,455 / 3,463 / 3,473 | 16,524 / 16,597 / 16,635 | 18,001 / 18,009 / 18,028 |

</details>

[Experiment notebook](experiments/qa_experiment.ipynb)

## 5. Text-to-SQL

**Purpose.** I tested whether solved examples help a model write SQL on Spider. The model received an English question and the database schema. With RAG, it also received the five most similar question–SQL pairs from the training split.

**Example use.** A reporting assistant turns “Which products had the most orders last month?” into a SQL query.

**SQL exact match (%) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 3.93 / 4.14 / 11.89 | 15.41 / 9.72 / 12.62 | 3.10 / 1.34 / 28.96 | 27.20 / 25.54 / 24.72 |
| Base + RAG | 4.45 / 1.86 / 6.93 | 29.27 / 23.16 / 22.85 | 39.09 / 36.81 / 38.16 | 36.40 / 34.54 / 34.54 |
| LoRA | 38.47 / 32.57 / 35.06 | 46.23 / 44.47 / 43.23 | 47.36 / 44.47 / 46.85 | 48.19 / 49.02 / 48.09 |
| LoRA + RAG | 37.95 / 31.95 / 31.75 | 43.54 / 42.50 / 39.81 | 47.98 / 43.74 / 45.81 | 51.19 / 49.74 / 49.22 |

![SQL exact match by model, setting, and language](results/chart/txt-to-sql_chart.png)

**Results.** LoRA improved SQL exact match in all 24 matched comparisons. For Qwen3.5 with LoRA, RAG lowered exact match in all three languages at 4B. At 27B, it raised exact match by 3.00 points in English, 0.72 in Russian, and 1.14 in Slovak. In English, Qwen3.5 LoRA + RAG took 1.48 seconds and used 3,932 MiB at 4B, compared with 2.91 seconds and 18,843 MiB at 27B.

SQL exact match checks the tokens in the raw model output against the reference SQL. Executable SQL checks whether the query runs. A query can run and still return the wrong result. The same SQL reference is used for all three languages, so there is one SQL exact match score per run.

<details>
<summary>Detailed metrics</summary>

**Executable SQL (%) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 6.72 / 10.65 / 40.95 | 94.62 / 92.66 / 92.66 | 3.93 / 4.45 / 93.80 | 99.69 / 98.97 / 99.38 |
| Base + RAG | 8.58 / 2.59 / 11.48 | 87.69 / 84.59 / 83.66 | 97.00 / 95.45 / 97.21 | 97.93 / 96.79 / 97.62 |
| LoRA | 86.04 / 83.56 / 82.01 | 91.93 / 92.24 / 92.24 | 96.48 / 96.79 / 96.79 | 96.59 / 96.38 / 98.04 |
| LoRA + RAG | 82.42 / 80.14 / 80.87 | 88.93 / 88.42 / 89.25 | 97.21 / 96.59 / 95.86 | 98.24 / 97.41 / 97.93 |

**Generation time (s) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 0.85 / 0.77 / 0.76 | 0.95 / 0.99 / 0.91 | 1.99 / 2.11 / 1.72 | 1.60 / 1.55 / 1.52 |
| Base + RAG | 1.00 / 0.97 / 0.99 | 0.88 / 0.83 / 0.83 | 1.77 / 1.79 / 1.76 | 1.66 / 1.64 / 1.63 |
| LoRA | 1.28 / 1.26 / 1.34 | 1.44 / 1.31 / 1.35 | 2.53 / 2.50 / 2.50 | 2.77 / 2.81 / 2.80 |
| LoRA + RAG | 1.36 / 1.54 / 1.52 | 1.48 / 1.35 / 1.40 | 2.85 / 2.80 / 2.88 | 2.91 / 2.96 / 2.97 |

**Peak GPU memory (MiB) · EN / RU / SK**

| Setting | Gemma 3 4B | Qwen3.5 4B | Gemma 3 27B | Qwen3.5 27B |
| --- | ---: | ---: | ---: | ---: |
| Base | 3,339 / 3,342 / 3,346 | 3,355 / 3,359 / 3,359 | 16,306 / 16,315 / 16,330 | 17,584 / 17,584 / 17,584 |
| Base + RAG | 3,958 / 3,968 / 4,010 | 3,774 / 3,818 / 3,828 | 18,170 / 18,219 / 18,341 | 18,163 / 18,229 / 18,244 |
| LoRA | 3,464 / 3,470 / 3,475 | 3,483 / 3,489 / 3,489 | 16,754 / 16,765 / 16,780 | 18,039 / 18,042 / 18,042 |
| LoRA + RAG | 4,334 / 4,352 / 4,408 | 3,932 / 3,979 / 3,992 | 19,101 / 19,165 / 19,321 | 18,843 / 18,923 / 18,948 |

</details>

[Experiment notebook](experiments/txt-to-sql_experiment.ipynb)

## Files

- [Translation code](translation/) and [datasets](data/)
- [Training notebooks](train/) and [analysis notebooks](analysis/)
- [Full 4B results](results/4b/)
- [Full 27B results](results/27b/)