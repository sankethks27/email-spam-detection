# Phase 21 • Project 11 — Email Spam Detection

## Project Results

### Email Spam Detection

![Spam Detection Dashboard](reports/email_spam_detection_overview.png)

## Streamlit Live Application

https://sanketh-email-spam-detection.streamlit.app/

**Real email text | Python | Natural Language Processing | TF-IDF | Classification | Machine Learning**

Build an offline retrospective spam classifier that prioritizes avoiding false-positive flags on legitimate email. The project uses the actual published Enron-1 email-text CSV, not generated messages or SMS data.

## Quick start (Windows PowerShell)
Extract the ZIP and open PowerShell inside the extracted Email_Spam_Detection_Project_11 folder. Install Python 3.12 if needed.
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```
Open notebooks/Email_Spam_Detection.ipynb and choose Run → Run All Cells. Invoke the virtual environment's Python directly to avoid “jupyter is not recognized” or script activation issues. The already-executed HTML in reports/Email_Spam_Detection.html opens without Python or Jupyter. No separate dataset download, API key, mailbox permission or live email access is needed; package installation needs internet if dependencies are absent.

### Reproduce and predict offline
```powershell
.\.venv\Scripts\python.exe run_project.py
.\.venv\Scripts\python.exe -m src.predict
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.build_notebook --execute
```
Use a CSV with text column and optional unique row_id, or a UTF-8 plain-text file:
```powershell
.\.venv\Scripts\python.exe -m src.predict --input data/processed/prediction_input_example.csv --output reports/example_scores.csv
.\.venv\Scripts\python.exe -m src.predict --text-file path/to/message.txt --output reports/single_score.csv
```
CLI only prints score, threshold and historical classifier flag; it does not render, send, click, delete, or access mail. Model outputs are signed SVM margins, not probabilities. Do not load untrusted joblib artifacts. For macOS/Linux use python3.12 -m venv .venv and .venv/bin/python. The supplied executed notebook was run in-process via IPython in the Linux builder; native Windows/Jupyter kernel launch was not independently tested.

## Data source
- Venkatesh Garnepudi, [Spam Mails Dataset](https://www.kaggle.com/datasets/venky73/spam-mails-dataset), original Kaggle ZIP downloaded directly. CC0 listed by the [dataset-card mirror](https://huggingface.co/datasets/haoxianc/venky73_spam-mails-dataset); message authors may retain rights.
- Underlying: V. Metsis, I. Androutsopoulos and G. Paliouras, “Spam Filtering with Naive Bayes – Which Naive Bayes?”, CEAS 2006. Original documentation included. Kaggle CSV is already preprocessed email text, not original MIME or attachments.
- 5,171 source records, 3,672 ham and 1,499 spam, 4 source columns, no missing cells, 178 exact repeat occurrences beyond first. After cleaning: drop 16 empty normalized records, 163 eligible exact repeats, 320 additional normalized duplicates, 0 conflicting labels. Total 4,672 retained (3,217 ham; 1,455 spam).
- 4,262 groups (253 multi-message groups); exact normalized duplicate removal plus label-independent approximate cosine grouping. Development 3,738 (1,164 spam), test 934 (291 spam), five fixed grouped CV folds; no group overlap.
- The full original archive and CSV are included for local educational research. Treat texts as inert. May contain personal details, offensive content, malicious URLs or other sensitive material; do not follow links, contact senders, transmit mail, render HTML or publicly republish individual messages. Normalization is not full anonymization.

## Actual results (934-record grouped holdout)
Linear SVM, C=1, word 1–2 and character 3–5 TF-IDF (60,000 sparse features); mean grouped CV AP .9950.
| Metric | OOF-tuned threshold | Default threshold |
|---|---:|---:|
| Signed margin cutoff | 0.07838 | 0 |
| Accuracy | 98.50% | 98.72% |
| Balanced accuracy | 97.78% | 98.31% |
| Precision | 99.29% | 98.61% |
| Recall | 95.88% | 97.25% |
| F1 | .9755 | .9792 |
| Correct ham | 641 | 639 |
| Incorrectly flagged ham | 2 | 4 |
| Missed spam | 12 | 8 |
| Detected spam | 279 | 283 |

Threshold-free test AP .9980 and ROC-AUC .9990. Majority accuracy 68.84% with 0 spam recall. The cutoff maximizes development OOF recall subject to 98% precision, not test performance; it reduces false-positive ham flags at the cost of missed spam. Actual test precision is not guaranteed on future data. A margin of .07838 is not a probability.

## Package
- data/original: unchanged Kaggle ZIP and CSV, original Enron-Spam source readme.
- data/processed: normalized unique text, fixed development/test split,10 real holdout scoring records with labels omitted.
- data/source_manifest.json and ATTRIBUTION.md: full provenance and hashes.
- notebooks: run-all executed notebook (12 code cells, 14 visuals).
- src: text preprocessing, grouping, modeling, plotting, scoring and notebook builder.
- models: fitted normalizer/TF-IDF/SVM pipeline, metadata and checksum.
- reports: executed HTML report; metrics, validation predictions, test predictions and errors, group and row lineage, threshold sweep, uncertainty, figures and findings.
- tests: automated integrity and reproducibility checks.
- DATA_DICTIONARY, METHODOLOGY, LEARNING_AND_PORTFOLIO: source and derived fields, model design and learning roadmap.

## Limitations
Historic, already preprocessed Enron-1 data may be easier than modern inboxes due to source/domain patterns and sampled classes. Approximate lexical groups cannot establish campaign, sender, thread, or temporal independence. Score margins are not calibrated, precision depends on prevalence, and no current external, multilingual, attachment, phishing or adversarial testing was done. Short emails have noticeably more errors on this sample. No deployment, automatic deletion, live filtering or email transmission. A real security workflow needs new validation, monitoring, privacy controls and user-review quarantine.
