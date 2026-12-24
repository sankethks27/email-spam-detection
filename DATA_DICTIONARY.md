# Email Spam Detection — data dictionary
Original source: unchanged Kaggle spam_ham_dataset.csv, 5,171 rows, 4 fields. The CSV contains already-processed historical message text. It does not provide authenticated sender, date, recipient, threading, attachment or link-reputation metadata.

| Source field | Type | Definition |
|---|---|---|
| Unnamed: 0 | Integer | Unique source CSV index; not an email or person identifier. Mapped to source_id. |
| label | String | ham = legitimate non-spam email, spam = unwanted email as labeled by the research dataset. |
| text | String | Original CSV text, including subject content and message body where supplied, sometimes with quoted material. Not raw MIME. |
| label_num | Integer | 0 = ham, 1 = spam; mapped without changing labels to is_spam. |

## Derived fields
| Field | Definition |
|---|---|
| row_id | One-based original CSV row number, not a person ID. |
| source_id | Original CSV source index. |
| is_spam / actual_spam | Positive class 1 = spam, negative class 0 = ham. |
| normalized_text | Heuristically cleaned local plain text; Unicode, lowercasing, common headers/tags removed, detectable email/URL/numeric/phone patterns replaced and whitespace collapsed. Not anonymized. |
| raw_chars | Character count of source text. |
| clean_chars | Character count after normalization. |
| word_count | Count of whitespace-separated items in normalized text. Not linguistically exact words. |
| disposition | retained, exact_text_duplicate, normalized_text_duplicate, empty_after_cleaning or conflicting_normalized_labels. |
| similarity_group | Connected-component ID from label-independent cosine grouping on hashed word unigrams/bigrams. No group overlap in split. Not a sender or thread ID. |
| split | development or test; absent for excluded rows. |
| cv_fold | OOF validation fold 0–4 on development; -1 on test, absent excluded. |
| spam_score | Raw signed SVM decision margin (selected model), not calibrated probability. |
| predicted_spam / predicted_label | Score at or above OOF-selected threshold gives 1/spam, otherwise 0/ham. |
| default_flag | Margin at or above default 0. |
| outcome | TN correct ham, FP ham incorrectly flagged, FN missed spam, TP correctly flagged spam. |
| length_band | 0–25, 26–100, 101–300 or 301+ normalized whitespace items. |
| AP | Average precision computed from ranking of positive class scores. Prior baseline = source test sample prevalence for constant scores. |
| ROC-AUC | Ranking measure; random/uninformative baseline .5. |
| precision | TP/(TP+FP); share of flagged messages that were spam. |
| recall | TP/(TP+FN); share of true spam detected. |
| FPR | FP/(FP+TN); share of legitimate mail incorrectly flagged. |
| coefficient | For LinearSVC, signed per-feature effect on margin conditional on all features; not causal. Generic words only are reported. |
| threshold and eligible | Development OOF cutoff and whether cutoff meets 98% precision constraint. |
| bootstrap CI | Illustrative within-class row resampling interval conditional on fixed model/threshold; no external or cluster-adjusted inference. |

## Processing
Normalized split CSVs exclude the original raw text; actual source texts can be retrieved by row_id from original CSV for reproducibility. Prediction example contains ten actual texts from test, no outcome fields. All derived labels are from source; none fabricated. No source text is rendered in HTML notebook output. Raw and normalized datasets may still contain personal details or unsafe links; treat as inert local educational material.
