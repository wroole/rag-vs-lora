# Pilot experiments

I used HotpotQA to build and test the RAG pipeline. I compared base models with LoRA models and chose the retrieval settings for the next experiments.

## 1. First RAG runs

I started with 100 questions from the HotpotQA validation set. I compared answers with and without RAG. For each question, I used Nomic Embed Text to find the three most relevant documents in the given context.

See the [first retrieval experiment](experiments/data_experiment.ipynb).

## 2. Base and LoRA comparison

I then fine-tuned Gemma 3 and Qwen 3.5 with LoRA. I tested four settings: Base, Base + RAG, LoRA, and LoRA + RAG. I used 100 questions and tested both 4B and 27B models.

See the [base and LoRA comparison](experiments/base_experiment.ipynb).

## 3. Retrieval settings and LoRA checkpoints

I then used 1,000 questions from the HotpotQA validation set.

- [Retrieval](experiments/rag_experiment.ipynb). For each question, Nomic ranked the 10 documents given with it. The average F1 was 44.61 with the top 2 documents, 52.37 with the top 3, and 59.79 with the top 5. When I gave the model the reference supporting documents, the average F1 was 77.29.
- [LoRA](experiments/lora_experiment.ipynb). I tested different ranks, learning rates, and checkpoints without retrieval. For Gemma 4B, the best result was at step 600 (ranks `8` and `32` tied, LR `1e-4`). For Qwen 4B, it was at step 400 (rank `32`, LR `1e-4`). For Gemma 27B, it was at step 200 (rank `8`, LR `2e-4`). For Qwen 27B, it was at step 600 (rank `8`, LR `5e-5`).

## 4. Embedding model comparison

I tested how well Nomic Embed Text, Qwen3-Embedding, and EmbeddingGemma found the supporting documents. With five retrieved documents, EmbeddingGemma found all the supporting documents for 84.8% of questions. Qwen3-Embedding did this for 73.6%, and Nomic for 64.3%.

See the [embedding experiment](experiments/embedding_experiment.ipynb) and the [results for 1,000 questions](results/embedding/metrics_summary.csv).

## 5. Answer generation with EmbeddingGemma

Finally, I checked if better retrieval also improved the answers. I used EmbeddingGemma to retrieve five documents and tested both base and LoRA models at 4B and 27B. For the LoRA models, I used the checkpoints I had chosen earlier.

I compared the results with the Nomic runs that also used five documents. Answer F1 improved in all eight comparisons. The gains were between 3.36 and 11.05 percentage points.

See the [generation experiment](experiments/models_newembedding_experiment.ipynb) and its [results](results/models_newembedding/metrics_summary.csv).

This folder also contains the [training notebooks](train/), [analysis notebooks](analysis/), and [saved results](results/).