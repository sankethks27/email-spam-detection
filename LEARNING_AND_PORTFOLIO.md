# Learning and portfolio guide
## Skills
Real-text data ingestion; dataset provenance and labels; pandas validation; NLP regex and Unicode normalization; duplicate and near-duplicate clustering; sparse TF-IDF; word and character n-grams; Naive Bayes, Logistic Regression and Linear SVM; grouped validation; threshold selection; precision–recall, ROC-AUC and confusion metrics; error analysis; uncertainty; serialization and tests.

## Learning path
1. Inspect source manifest, source schema and raw metadata without rendering messages. Explain why an educational CSV is not original email format.
2. Run preparation. Reconcile all 5,171 source rows and reasons for exclusion. Why could duplicate messages inflate random-split performance?
3. Examine word counts and predefined terms in the development charts; describe one domain-specific association and its limitation.
4. Compute IDF for a generic word from development document frequency; observe the sparse shape. Compare word and character n-grams.
5. Execute grouped cross-validation; rank by average precision and identify baseline spam prevalence.
6. Recompute the threshold's OOF precision and recall; explain why precision constraint protects ham and why SVM scores are not probabilities.
7. Compare tuned and default confusion matrices. Calculate false-positive rate with the correct ham denominator.
8. Inspect short-message error slice and bootstrap intervals without tuning on test.
9. Run offline scoring on the ten supplied held-out rows. Verify scores and tests.
10. Write an honest portfolio summary: domain-specific sample, grouping methodology, achieved benchmark and what modern validation would require.

## Resume example
Built reproducible NLP spam classification on 5,171 real Enron-1 email records using duplicate-aware grouped validation, word and character TF-IDF and Linear SVM. Selected an out-of-fold precision-constrained threshold; achieved 98.50% accuracy, 99.29% precision and 95.88% recall on 934 historical grouped holdout records, with two false-positive ham flags.

## Interview questions
- Why not train a classifier directly on email strings?
- Explain TF, IDF, sparse representation, word bigrams and character grams.
- Why is fitting TF-IDF before evaluation leakage? Why is label-independent split grouping different?
- How does MultinomialNB differ from ComplementNB? Why compare linear SVM and Logistic Regression?
- Why rank by AP instead of majority accuracy? What is the constant-score baseline?
- Why tune the cutoff using OOF predictions, and what is the harm of a false positive?
- Why is an SVM margin not a probability? How does class prevalence affect precision?
- Why does high historical AUC not guarantee modern phishing/spam detection?
- What are the limits of coefficient interpretation and row bootstrap intervals?
- What monitoring, privacy protections and review safeguards would a real filter need?

## Responsible extensions
Use lawfully collected modern de-identified examples, temporal/campaign splits, independent validation including multilingual text and metadata, safer MIME parsers and separate link/attachment scanning, review/quarantine instead of automatic deletion, drift monitoring and qualified security review. Do not send historical emails to a live server, open embedded links, or publish personal text.
