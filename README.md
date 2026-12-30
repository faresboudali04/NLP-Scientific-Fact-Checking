# Scientific Fact-Checking and Hallucination Detection

**Can we tell whether an English claim agrees with the evidence retrieved for it?** This Streamlit prototype searches 5,183 SciFact abstracts, highlights candidate sentences and predicts support, contradiction or insufficient evidence (NEI). It checks one claim at a time. It cannot detect who generated the text, establish scientific truth or provide medical advice.

## Team and responsibilities

| Team member | Assigned focus | Oral defense |
|---|---|---|
| Farès Boudali | Project framing, data quality, split design and repository coordination | Slides 1–3 and demo introduction |
| Heidi Belfekih | BM25 retrieval, feature engineering and model comparison | Slides 4–6 and evidence inspection |
| Raphael Cumont | Evaluation, error analysis and Streamlit demonstration | Slides 7–10 and live prediction |

All three members prepare the entire pipeline for individual questions. These are assigned roles. The Git history records actual code contributions. ChatGPT/Codex assisted with implementation, execution, testing, analysis and documentation.

## Run locally

Use 64-bit Python 3.12 and a fresh environment. From the repository root in Windows PowerShell, run the following. First use needs internet for public data and the frozen model (about 442 MB). No API key, paid inference service or GPU is needed.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python data/download.py
& $python -m src.core
& $python -m src.train
& $python -m unittest discover -s tests
& $python -m tests.demo_check
& $python -m streamlit run app/demo.py
```

On Linux use python3.12 -m venv .venv, activate it with source .venv/bin/activate and use python for the remaining commands. For CPU-only Linux, install torch==2.8.0 from https://download.pytorch.org/whl/cpu first. Reopen the app with the final command after setup. Run locally generated joblib files only. For an offline rehearsal, cache the model first. Alternatively pass the same local SciBERT directory to both Python modules as their first argument and set SCIBERT_DIR for the app and experiment notebook.

## What to inspect

- [Data audit](notebooks/01_EDA.ipynb) and [experiments](notebooks/02_Experiments.ipynb) contain executed outputs. Run in order after building the cache. The second notebook refits and evaluates both heads.
- [Retrieval and encoder](src/core.py) builds a local index and saves ranks and embeddings. [Training](src/train.py) writes split assignments, validation search, model choice, metrics, confusion matrices and test predictions to [reports](reports/). Rebuild both stages if data, retrieval or features change.
- [Streamlit](app/demo.py) shows the validation winner and optionally compares both. A blank input is rejected. Zero lexical matches trigger abstention before inference. The test claims all returned candidates.
- [Defense slides](reports/Defense.pdf) and [demo backup](reports/SciFact_Demo.mp4) support the oral presentation.

## Data and design

AI2 collected expert-written claims about cited research and annotated supporting or contradicting abstracts with sentence evidence. The downloader verifies the release SHA-256. We collapse evidence to one verdict per claim. No labelled evidence becomes NEI. None of the 1,109 labelled claims has conflicting polarities. A missing annotation does not prove that no evidence exists. Forty-seven claims have multiple evidence documents. The task here differs from official joint document and rationale scoring.

The official test labels are hidden. We reserve all 300 labelled development claims as a **local test**. Original training and development share 181 cited papers and two normalized claim texts. Join records through shared citations or identical token sequences. Exclude all 278 training rows connected to development, then split remaining groups with seed 42. The index includes all abstracts as required for open retrieval. Split separation applies to cited papers, not every possible search result.

| Partition | Support | Contradict | NEI | Total |
|---|---:|---:|---:|---:|
| Train |181|85|158|424|
| Validation |35|16|56|107|
| Local test |124|64|112|300|

Training claims average 12.9 tokens versus 211.8 per abstract. We retrieve before classification to reduce irrelevant text. BM25 uses k1=1.5, b=0.75, unique query terms, title and abstract, English stop-word filtering with negation exceptions. Rank five documents. Within each, maximize the sum of IDFs for distinct matching terms, breaking ties by sentence order. Only the first document's selected sentence enters either model. Highlighting indicates lexical relevance, not a verified rationale.

Both models see identical pairs and five shared features (query coverage, negation in each text, negation mismatch, top BM25 score). The sparse model concatenates unigram and bigram TF-IDF vectors and their elementwise product. The frozen uncased SciBERT encoder jointly processes the pair, truncates at 128 subwords and averages non-padding states including special tokens. A frozen encoder limits training cost on 424 examples but lacks task-specific adaptation. Each representation feeds class-balanced logistic regression. Fit IDF and scalers only on training pairs. Inspect [validation](reports/validation.csv) for the five C values. The highest validation macro F1 determines the default before test scoring.

## Results

| Model | C | Validation F1 | Macro P | Macro R | Macro F1 | Accuracy | Median ms | Approx. MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR |10|.463|.494|.491|.480|.550|2.50|1.38|
| Frozen SciBERT + LR |1|.431|.384|.383|.383|.417|400.45|439.71|

Macro F1 weights each class equally. A constant support prediction would score 41.3% accuracy and .195 macro F1. The paired 500-resample interval for SciBERT minus TF-IDF macro F1 is approximately [−.166, −.035]. Related claims can share papers, so this is descriptive. Warm timings cover retrieval and single-claim prediction for the first 50 test inputs after one warm-up, on a shared Xeon 8573C CPU with four PyTorch threads. Timings vary with load. Size counts serialized heads and features plus encoder parameter bytes, excluding shared index, runtime and tokenizer. The sparse model wins here and has inspectable token weights. This does not establish that it beats fine-tuned Transformers.

Among 188 claims with evidence, mean document Recall@1 was .707, Recall@5 .867 and MRR@5 .786. Recall measures the fraction of target documents found per query. Reciprocal rank rewards early hits. Only 73/188 first sentences matched an annotated rationale sentence. Recovering a paper and identifying decisive evidence are distinct problems.

| Class | TF-IDF P / R / F1 | SciBERT P / R / F1 |
|---|---|---|
| Support | .574 / .629 / .600 | .463 / .500 / .481 |
| Contradict | .333 / .156 / .213 | .213 / .203 / .208 |
| NEI | .575 / .688 / .626 | .476 / .446 / .461 |

## What failed

- **Claims 51 and 53** retrieve the same sentence about ALDH1 and poor prognosis. TF-IDF supports both better and poorer outcomes. Shared disease vocabulary overwhelms the direction change even with a correct sentence.
- **Claim 232** predicts support despite NEI. The sentence discusses trachoma as a serious cause. The claim adds cataract and a stronger ranking as the primary cause. Matching a subset does not establish the whole statement.
- **Claim 589** predicts contradiction despite support. The claim and evidence both deny increased risk. Different negation wording and qualifiers can mislead lexical cues.

Only 10/64 contradictions were detected. Of the rest, 31 became support and 23 NEI. Do not rely on these predictions for decisions. English biomedical coverage, incomplete labels, class imbalance, truncation and reliance on one sentence restrict generalization. Next, evaluate multiple sentences per paper and train a polarity-aware entailment model. Use a fresh held-out set for further model selection.

## Sources

- Wadden et al., [Fact or Fiction? Verifying Scientific Claims](https://aclanthology.org/2020.emnlp-main.609/), [data and task](https://github.com/allenai/scifact). Original data and abstracts retain their respective terms.
- Beltagy et al., [SciBERT](https://aclanthology.org/D19-1371/), [weights](https://huggingface.co/allenai/scibert_scivocab_uncased/tree/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1).
- Robertson and Zaragoza, [BM25](https://doi.org/10.1561/1500000019). Course framing from Marion Schaeffer, Aivancity, NLP lectures 1–3 and labs 1–10.
- [scikit-learn](https://scikit-learn.org/), [Transformers](https://huggingface.co/docs/transformers/), [PyTorch](https://pytorch.org/), [Streamlit](https://docs.streamlit.io/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [pandas](https://pandas.pydata.org/), [joblib](https://joblib.readthedocs.io/), [Jupyter](https://jupyter.org/).
