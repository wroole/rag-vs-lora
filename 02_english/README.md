# English experiments

I tested Gemma 3 and Qwen3.5 in 4B and 27B sizes on English HotpotQA and Spider. I compared four settings: Base, Base + RAG, LoRA, and LoRA + RAG.

Each row shows the model with the higher F1 or SQL exact match for that size and setting. The lead is the difference between the two models’ scores. The time column shows the average time to generate one answer. It excludes search and indexing. GPU memory is the peak memory allocated by PyTorch, in MiB.

## 1. Document retrieval

**Purpose.** I tested whether RAG helps when useful documents are mixed with unrelated ones. In the pilot, each question had its own set of 10 documents. Here, I combined the documents from 1,000 HotpotQA validation questions into one collection. For each question, I used EmbeddingGemma to find the five most relevant documents.

**Example use.** A support assistant searches manuals and help articles to answer a customer’s question.

<table>
<tr><th>Setting</th><th>Size</th><th>Best model</th><th>F1</th><th>Time (ms)</th><th>GPU memory (MiB)</th><th>F1 lead (pts)</th></tr>
<tr><td rowspan="2">Base</td><td>4B</td><td>Gemma 3</td><td>19.97</td><td>100</td><td>3,185</td><td>+12.33</td></tr>
<tr><td>27B</td><td>Gemma 3</td><td>31.08</td><td>191</td><td>15,862</td><td>+13.96</td></tr>
<tr><td colspan="7"><hr></td></tr>
<tr><td rowspan="2">Base + RAG</td><td>4B</td><td>Gemma 3</td><td>51.54</td><td>155</td><td>3,490</td><td>+5.07</td></tr>
<tr><td>27B</td><td>Qwen3.5</td><td>62.98</td><td>346</td><td>17,744</td><td>+2.03</td></tr>
<tr><td colspan="7"><hr></td></tr>
<tr><td rowspan="2">LoRA</td><td>4B</td><td>Gemma 3</td><td>24.75</td><td>204</td><td>3,299</td><td>+6.57</td></tr>
<tr><td>27B</td><td>Gemma 3</td><td>31.07</td><td>302</td><td>16,314</td><td>+6.17</td></tr>
<tr><td colspan="7"><hr></td></tr>
<tr><td rowspan="2">LoRA + RAG</td><td>4B</td><td>Qwen3.5</td><td>58.67</td><td>335</td><td>3,950</td><td>+5.33</td></tr>
<tr><td>27B</td><td>Qwen3.5</td><td>63.02</td><td>510</td><td>18,725</td><td>+4.83</td></tr>
</table>

**Results.** RAG improved F1 in all eight comparisons with the same model, size, and LoRA setting. The average gain was about 35 at both sizes. For Qwen3.5 27B with RAG, adding LoRA raised F1 by only 0.04 points. Generation time increased from 346 to 510 ms, and peak GPU memory increased from 17,744 to 18,725 MiB.

[Experiment notebook](experiments/documents_experiment.ipynb)

## 2. Supporting document retrieval

**Purpose.** I tested what happens when the collection contains only documents marked as useful for answering the questions. This was a control experiment. I built the collection from the evaluation questions and trained the LoRA adapters on those same questions.

**Example use.** A support assistant searches the company’s manuals and help articles for the customer’s product model. This helps it find the right instructions and avoid using documents about other products or companies.

<table>
<tr><th>Setting</th><th>Size</th><th>Best model</th><th>F1</th><th>Time (ms)</th><th>GPU memory (MiB)</th><th>F1 lead (pts)</th></tr>
<tr><td rowspan="2">Base</td><td>4B</td><td>Gemma 3</td><td>19.97</td><td>98</td><td>3,185</td><td>+12.33</td></tr>
<tr><td>27B</td><td>Gemma 3</td><td>31.08</td><td>199</td><td>15,862</td><td>+13.96</td></tr>
<tr><td colspan="7"><hr></td></tr>
<tr><td rowspan="2">Base + RAG</td><td>4B</td><td>Gemma 3</td><td>58.82</td><td>119</td><td>3,395</td><td>+4.75</td></tr>
<tr><td>27B</td><td>Qwen3.5</td><td>72.20</td><td>358</td><td>17,658</td><td>+3.29</td></tr>
<tr><td colspan="7"><hr></td></tr>
<tr><td rowspan="2">LoRA</td><td>4B</td><td>Gemma 3</td><td>23.80</td><td>215</td><td>3,299</td><td>+8.31</td></tr>
<tr><td>27B</td><td>Gemma 3</td><td>32.80</td><td>314</td><td>16,314</td><td>+9.28</td></tr>
<tr><td colspan="7"><hr></td></tr>
<tr><td rowspan="2">LoRA + RAG</td><td>4B</td><td>Qwen3.5</td><td>66.32</td><td>324</td><td>3,813</td><td>+4.87</td></tr>
<tr><td>27B</td><td>Qwen3.5</td><td>72.65</td><td>534</td><td>18,570</td><td>+5.35</td></tr>
</table>

**Results.** RAG improved F1 in all eight matched comparisons. The average gain was 43.44  for 4B and 44.14 for 27B. Qwen3.5 LoRA + RAG scored higher than in the first experiment at both sizes. Two things changed: the collection contained only supporting documents, and LoRA was trained on the evaluation questions.

[Experiment notebook](experiments/correct_documents_experiment.ipynb)

## 3. Known question–answer retrieval

**Purpose.** I tested whether the model could find and use a known answer. The collection contained each evaluation question and its correct answer. I trained the LoRA adapters on the same question–answer pairs.

**Example use.** An FAQ assistant finds and returns an approved answer to a question already covered in the FAQ.

<table>
<tr><th>Setting</th><th>Size</th><th>Best model</th><th>F1</th><th>Time (ms)</th><th>GPU memory (MiB)</th><th>F1 lead (pts)</th></tr>
<tr><td rowspan="2">Base</td><td>4B</td><td>Gemma 3</td><td>19.97</td><td>98</td><td>3,185</td><td>+12.33</td></tr>
<tr><td>27B</td><td>Gemma 3</td><td>31.08</td><td>191</td><td>15,862</td><td>+13.96</td></tr>
<tr><td colspan="7"><hr></td></tr>
<tr><td rowspan="2">Base + RAG</td><td>4B</td><td>Gemma 3</td><td>97.04</td><td>129</td><td>3,230</td><td>+54.67</td></tr>
<tr><td>27B</td><td>Gemma 3</td><td>98.82</td><td>234</td><td>16,038</td><td>+0.31</td></tr>
<tr><td colspan="7"><hr></td></tr>
<tr><td rowspan="2">LoRA</td><td>4B</td><td>Qwen3.5</td><td>85.27</td><td>333</td><td>3,543</td><td>+14.18</td></tr>
<tr><td>27B</td><td>Gemma 3</td><td>93.69</td><td>369</td><td>16,314</td><td>+0.55</td></tr>
<tr><td colspan="7"><hr></td></tr>
<tr><td rowspan="2">LoRA + RAG</td><td>4B</td><td>Qwen3.5</td><td>99.02</td><td>335</td><td>3,588</td><td>+0.87</td></tr>
<tr><td>27B</td><td>Qwen3.5</td><td>99.69</td><td>488</td><td>18,451</td><td>+0.21</td></tr>
</table>

**Results.** Adding RAG to Qwen3.5 4B LoRA raised F1 from 85.27 to 99.02, with little change in time or memory. In the same LoRA + RAG setting, the 27B model gained another 0.67 F1 points and used about five times as much GPU memory. These scores show how well the models used answers already in the collection.

With Base + RAG, Gemma 3 4B scored 54.67 F1 points higher than Qwen3.5 4B. Qwen often answered yes when the question needed a specific answer. This is a yes-answer bias. With LoRA and without RAG, Qwen scored 14.18 F1 points higher than Gemma. Both adapters were trained and tested on the same questions. This is called train–test overlap, and it was intentional in this control experiment.

[Experiment notebook](experiments/correct_qa_experiment.ipynb)

## 4. Question–answer retrieval for new questions

**Purpose.** I tested whether similar question–answer pairs help the model answer new questions. I used 1,000 training questions to train LoRA and build the search collection. I then tested the models on 1,000 separate validation questions.

**Example use.** A help-desk assistant searches past cases for examples that may help solve a new problem.

<table>
<tr><th>Setting</th><th>Size</th><th>Best model</th><th>F1</th><th>Time (ms)</th><th>GPU memory (MiB)</th><th>F1 lead (pts)</th></tr>
<tr><td rowspan="2">Base</td><td>4B</td><td>Gemma 3</td><td>19.97</td><td>98</td><td>3,185</td><td>+12.33</td></tr>
<tr><td>27B</td><td>Gemma 3</td><td>31.08</td><td>197</td><td>15,862</td><td>+13.96</td></tr>
<tr><td colspan="7"><hr></td></tr>
<tr><td rowspan="2">Base + RAG</td><td>4B</td><td>Gemma 3</td><td>15.81</td><td>105</td><td>3,258</td><td>+7.55</td></tr>
<tr><td>27B</td><td>Gemma 3</td><td>25.02</td><td>182</td><td>16,093</td><td>+13.40</td></tr>
<tr><td colspan="7"><hr></td></tr>
<tr><td rowspan="2">LoRA</td><td>4B</td><td>Qwen3.5</td><td>24.97</td><td>340</td><td>3,543</td><td>+0.50</td></tr>
<tr><td>27B</td><td>Gemma 3</td><td>36.22</td><td>362</td><td>16,314</td><td>+2.04</td></tr>
<tr><td colspan="7"><hr></td></tr>
<tr><td rowspan="2">LoRA + RAG</td><td>4B</td><td>Qwen3.5</td><td>25.17</td><td>367</td><td>3,618</td><td>+1.63</td></tr>
<tr><td>27B</td><td>Gemma 3</td><td>35.64</td><td>369</td><td>16,545</td><td>+0.52</td></tr>
</table>

**Results.** LoRA improved F1 in all eight matched comparisons. RAG helped in some settings and hurt in others. On average, it lowered F1 by 1.07 points for 4B and 2.80 for 27B. For Gemma 3 27B LoRA, adding RAG lowered F1 from 36.22 to 35.64 and increased generation time from 362 to 369 ms. For base Qwen3.5 27B, the share of `unknown` answers rose from 32.6% to 83.3% with RAG.

[Experiment notebook](experiments/qa_experiment.ipynb)

## 5. Text-to-SQL

**Purpose.** I tested whether solved examples help a model write SQL on Spider. The model received an English question and the database schema. With RAG, it also received the five most similar question–SQL pairs from the training split.

**Example use.** A reporting assistant turns “Which products had the most orders last month?” into a SQL query.

<table>
<tr><th>Setting</th><th>Size</th><th>Best model</th><th>SQL EM (%)</th><th>Executable SQL (%)</th><th>Time (s)</th><th>GPU memory (MiB)</th><th>SQL EM lead (pts)</th></tr>
<tr><td rowspan="2">Base</td><td>4B</td><td>Qwen3.5</td><td>16.44</td><td>94.78</td><td>0.91</td><td>3,355</td><td>+12.18</td></tr>
<tr><td>27B</td><td>Qwen3.5</td><td>28.53</td><td>99.71</td><td>1.56</td><td>17,579</td><td>+25.24</td></tr>
<tr><td colspan="8"><hr></td></tr>
<tr><td rowspan="2">Base + RAG</td><td>4B</td><td>Qwen3.5</td><td>30.37</td><td>86.75</td><td>0.85</td><td>3,771</td><td>+24.57</td></tr>
<tr><td>27B</td><td>Gemma 3</td><td>39.75</td><td>96.71</td><td>1.83</td><td>18,168</td><td>+2.23</td></tr>
<tr><td colspan="8"><hr></td></tr>
<tr><td rowspan="2">LoRA</td><td>4B</td><td>Qwen3.5</td><td>47.00</td><td>90.52</td><td>1.40</td><td>3,480</td><td>+8.61</td></tr>
<tr><td>27B</td><td>Qwen3.5</td><td>53.09</td><td>97.29</td><td>2.71</td><td>18,041</td><td>+2.99</td></tr>
<tr><td colspan="8"><hr></td></tr>
<tr><td rowspan="2">LoRA + RAG</td><td>4B</td><td>Qwen3.5</td><td>45.55</td><td>89.85</td><td>1.41</td><td>3,931</td><td>+7.83</td></tr>
<tr><td>27B</td><td>Qwen3.5</td><td>51.28</td><td>97.14</td><td>2.94</td><td>18,841</td><td>+4.34</td></tr>
</table>

**Results.** For base Qwen3.5 4B, RAG raised SQL exact match by 13.93 points, while the share of queries that could run fell by 8.03 points. For Qwen3.5 LoRA without RAG, moving from 4B to 27B improved both scores. Generation took almost twice as long and used about five times as much GPU memory.

SQL EM checks whether the generated SQL tokens exactly match the reference. Executable SQL checks whether the query runs. A query can run and still return the wrong result. The table uses raw model answers. A [separate 4B summary](results/4b/txt-to-sql/metrics_summary_clean.csv) shows the scores after cleaning the SQL output.

[Experiment notebook](experiments/txt-to-sql_experiment.ipynb)

## Files

- [Training notebooks](train/)
- [Analysis notebooks](analysis/)
- [Full 4B results](results/4b/)
- [Full 27B results](results/27b/)