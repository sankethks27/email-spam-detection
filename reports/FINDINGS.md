# Email Spam Detection: findings
## Data audit
5,171 actual Enron-1 CSV records (3,672 ham, 1,499 spam); no missing cells and 178 exact repeat occurrences. After empty and duplicate filtering, 4,672 retained (3,217 ham; 1,455 spam), 4,262 groups. First grouped test fold 934 (643 ham, 291 spam); development 3,738 (1,164 spam). Approximate lexical grouping contains similar texts but cannot prove sender/thread/campaign or temporal independence.

## Selected model and result
Mean 5-fold validation AP: Linear SVM word+char .99498 (SD .00520), Logistic Regression word+char .99387, Linear SVM word .99207. Close validation scores do not establish statistically significant superiority. Refit selected SVM on development (60,000 word/char TF-IDF features), threshold signed margin .07838378 selected exclusively on pooled OOF precision >=.98 with max recall. OOF precision 98.02%, recall 97.77%.

934 test emails: AP .99797, ROC-AUC .99901. Tuned accuracy 98.50%, balanced accuracy 97.78%, precision 99.29%, recall 95.88%, F1 .97552; TN=641, FP=2, FN=12, TP=279. Ham false-positive rate 0.31% (2/643). Default margin 0 gives 98.72% accuracy, 98.61% precision, 97.25% recall, 4 ham incorrectly flagged and 8 spam missed. The higher cutoff reduces incorrect ham flags by two while missing four more spam, an explicit educational trade-off. Majority accuracy 68.84%, recall 0.
## Error slices and uncertainty
0–25 normalized whitespace items: 84 messages, 38 spam, 46 ham; precision 94.29%, recall 86.84%, accuracy 91.67%. Both false positives occur in this short slice; five missed spam. Longer bands have higher recall here. This is descriptive, not justification to tune on holdout.
1000 within-class row bootstrap illustrative 95% intervals: AP [.99601,.99945]; AUC [.99796,.99974]; precision [.98220,1.0]; recall [.93471,.97938]. They condition on fixed model/cutoff and do not include group correlation, training variation or domain shift.
Generic vocabulary weights reflect context; source-specific business and industry terms may distinguish Enron ham from spam, limiting cross-domain generalization. No real email outputs shown.
## Scope
High historical metrics do not demonstrate today's security, phishing or malware detection. Source is preprocessed historic and sampled. No raw MIME, attachment content, trustworthy sender identities or temporal metadata; no independent external or current test. A signed SVM margin is not a calibrated probability. No automatic deletion, transmission, link access or mailbox integration. Review/quarantine and fresh validation required for a real deployment.
