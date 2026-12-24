"""Create, execute and export the project notebook with genuine outputs."""
import argparse,os
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from .prepare import ROOT

def create_notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[
md("""# Project 11 — Email Spam Detection
## Real email text, NLP, word and character TF-IDF, and supervised classification

**Problem:** Identify historical unwanted email while minimizing the number of legitimate emails incorrectly flagged. We will compare text classifiers, tune a conservative cutoff on development predictions and evaluate on a duplicate-aware held-out set.

**Dataset:** Venkatesh Garnepudi, [Spam Mails Dataset](https://www.kaggle.com/datasets/venky73/spam-mails-dataset), derived from Enron-Spam's Enron-1 subset (Metsis, Androutsopoulos & Paliouras, CEAS 2006). The original Kaggle download contains 5,171 actual historical labeled email texts (3,672 ham and 1,499 spam). The data-card mirror lists [CC0](https://huggingface.co/datasets/haoxianc/venky73_spam-mails-dataset); individual messages may retain original authors' rights. The CSV is already preprocessed text, not raw MIME messages.

**Safety and scope:** Historical mail may contain personal information, malicious links or offensive text. We process it as inert text, never follow links, send messages, render HTML, print raw contents or automatically delete mail. Model results are retrospective educational evidence, not a modern security product."""),
md("""## 1. Environment and project root
Use the included dataset and pinned dependencies. Root discovery supports starting in the project folder or notebooks folder."""),
code("""from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from IPython.display import display,Image,Markdown
root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/prepare.py').exists())
sys.path.insert(0,str(root))
from src.prepare import prepare,ID,GROUP,TARGET
from src.text import normalize_text,normalize_many
from src.model import fit_and_save,word_vectorizer,threshold_search
from src.visualize import main as make_charts
from src.predict import load_trusted_model,predict_rows
def report(n):return pd.read_csv(root/'reports'/n)
def chart(n):display(Image(filename=str(root/'reports/figures'/n),width=1050))
print('Python',sys.version.split()[0])
print('Source: original Enron-1 Kaggle archive, no fabricated rows')"""),
md("""## 2. Source inspection and label integrity
The original fields are the source index, ham/spam label, message text and numeric label. Class 1 means spam, class 0 means ham. Keep the full downloaded archive and CSV unchanged. Inspect only metadata and aggregate lengths, not raw email contents."""),
code("""raw,clean,dev,test,quality=prepare()
display(pd.DataFrame({'column':raw.columns,'dtype':raw.dtypes.astype(str).to_numpy(),'missing':raw.isna().sum().to_numpy()}))
display(raw[['Unnamed: 0','label','label_num']].assign(raw_chars=raw.text.str.len()).head())
display(raw.label.value_counts().rename('records').to_frame())
display(pd.Series(quality).to_frame('value'))"""),
md("""## 3. NLP normalization and quality checks
We lower-case using Unicode normalization, decode HTML entities as text, remove common quoted header lines and simple HTML tags, mask recognizable email addresses, URLs, phone-like sequences and digits, and collapse whitespace. Keep punctuation for character n-grams; retain the subject content but not the Subject prefix. These heuristics are imperfect: the corpus is already tokenized, messages may still contain names, identifiers, header artifacts or obfuscated links, and some legitimate content is lost. We do not claim privacy anonymization or complete HTML sanitization; raw and clean texts are not rendered.

Drop all exact or normalization-induced duplicate texts after removing empty or conflicting-normalized-label records; keep the first eligible source row. The overall exact duplicate number and removal count differ when empty or conflicting texts are handled first. No invented data. Every row has a lineage disposition."""),
code("""display(report('cleaning_summary.csv'))
print('Raw duplicate occurrences (beyond first):',quality['source_text_exact_duplicate_rows'])
print('Records retained:',quality['retained_rows'])
print('Before/after length statistics only:')
display(pd.DataFrame({'raw_chars':clean.raw_chars,'clean_chars':clean.clean_chars,'word_count':clean.word_count}).describe().round(2))
assert clean.normalized_text.is_unique and clean.normalized_text.ne('').all()"""),
md("""## 4. Group-aware holdout and cross-validation
Exact duplicates are removed first. Approximate near-duplicate grouping uses **unfitted HashingVectorizer** binary word unigrams/bigrams, 2^18 dimensions and cosine ≥ .90. Connect all similar pairs transitively. This is a deterministic split-design audit using all unlabeled normalized texts, not a fitted classifier feature vocabulary. The label is not used for similarity. Stratified grouped first-fold holdout (seed 42) separates groups, then five development folds (seed 17) retain group separation. Hash collisions, lexical changes, unseen thread/sender/campaign metadata, temporal ordering and source bias can still limit independence. No test rows are used to fit or tune the classifier."""),
code("""display(report('split_summary.csv'))
display(report('cv_split_summary.csv'))
display(report('similar_message_groups.csv').emails.describe().to_frame('group size'))
assert not set(dev[GROUP])&set(test[GROUP])
assert dev.groupby(GROUP).cv_fold.nunique().eq(1).all()
assert not set(dev[ID])&set(test[ID])
print('Similarity groups do not cross partitions or development folds.')"""),
md("""## 5. Exploratory analysis on development only
Compare length distributions and occurrence of a predeclared set of generic terms. Source mail is sampled and historically specific; text associations such as industry-related vocabulary can reflect Enron's mailbox context, not universally reliable spam signals. Do not publish raw text or the entire vocabulary."""),
code("""display(dev.groupby('label')[['raw_chars','clean_chars','word_count']].agg(['count','mean','median','std']).round(2))
# Aggregate term presence from development only; no raw text output.
generic=['free','offer','money','meeting','contract','gas','urltoken','emailtoken','numtoken']
display(pd.DataFrame({lab:{w:round(g.normalized_text.str.contains(r'\b'+w+r'\b').mean(),4) for w in generic} for lab,g in dev.groupby('label')}))"""),
md("""## 6. How TF-IDF works
Represent each document by a sparse vector of term weights. With scikit-learn smoothing, IDF(t) = ln((1+n)/(1+df(t))) + 1, where n is development training document count and df(t) documents containing term t. Sublinear term frequency = 1+ln(count) for positive counts. Multiply TF by IDF, then L2-normalize each document vector. Word unigrams and bigrams capture lexical patterns; char_wb 3–5 grams within padded word boundaries capture subword patterns and misspellings. Features absent or too rare in training are omitted; unseen test tokens do not expand the vocabulary. Word features are capped at 25,000 (min_df=2) and character features at 35,000 (min_df=3). Each representation is fit independently within the training portion of each CV fold.

The following descriptive demonstration fits only on all development texts; it does not enter model selection or holdout evaluation. Show IDF and document frequency for preselected generic terms only."""),
code("""demo=word_vectorizer()
demo_matrix=demo.fit_transform(dev.normalized_text)
summary=[]
for term in ['free','offer','meeting','contract','money','urltoken','emailtoken','numtoken']:
    if term in demo.vocabulary_:
        j=demo.vocabulary_[term];df=demo_matrix[:,j].getnnz();idf=demo.idf_[j]
        summary.append({'term':term,'document_frequency':df,'idf':idf,'formula_check':np.log((1+len(dev))/(1+df))+1})
display(pd.DataFrame(summary).round(4))
print('Sparse word TF-IDF dimensions:',demo_matrix.shape,'Nonzero entries:',demo_matrix.nnz)
print('Density:',round(demo_matrix.nnz/(demo_matrix.shape[0]*demo_matrix.shape[1]),5))
del demo,demo_matrix"""),
md("""## 7. Train and compare ten configurations
Prior-only baseline; two Multinomial Naive Bayes models; Complement Naive Bayes; two word TF-IDF Logistic Regression configurations; word TF-IDF Linear SVM; three word+character variants (ComplementNB, Logistic Regression, Linear SVM). The fold-local normalized sparse matrices are reused across candidate classifiers in the same fold only. The most predictive model is selected by highest mean development AP (alphabetical tie-break); AP summarizes precision across recall, and its baseline is sample spam prevalence. ROC-AUC is a threshold-independent ranking measure. Scores from SVM margins and probability-output models are compared by rank metrics, not interpreted as equivalent probabilities. Test evaluation follows locked model/cutoff selection."""),
code("""comparison,folds,pred,importance,metrics,sweep,ci=fit_and_save(dev,test)
make_charts()
display(comparison.round(5))
display(report('cv_vocabulary_sizes.csv'))
chart('01_data_and_grouped_split.png')
chart('02_development_length_distributions.png')
chart('03_development_generic_term_presence.png')
chart('04_similarity_group_sizes.png')
chart('05_validation_model_comparison.png')
chart('06_fold_local_vocabulary_sizes.png')"""),
md("""## 8. Choose a spam threshold without using test labels
A false positive flags legitimate mail, which may be costly. The educational rule chooses a threshold from pooled out-of-fold training scores by maximizing recall subject to at least 98% precision (ties: higher precision, then higher cutoff). If no feasible cutoff exists, use maximum F1 (ties: precision, threshold). The default SVM threshold is zero; its score is a signed margin, not a calibrated probability. A cutoff of 0.078 is **not** a 7.8% probability. The chosen precision target applies to development OOF predictions and does not guarantee future precision."""),
code("""display(sweep[sweep.selected].round(5))
display(pd.Series(metrics['oof_tuned']).to_frame('OOF tuned').round(5))
print('Development OOF precision constraint met:',metrics['oof_precision_constraint_met'])
print('Score semantics:',metrics['score_type'])
chart('07_oof_precision_recall_threshold.png')"""),
md("""## 9. Final holdout evaluation 
Fit the selected TF-IDF pipeline and classifier on all development records and compare the preregistered OOF cutoff, default cutoff and majority baseline on the grouped holdout. TP = spam correctly flagged; FP = ham incorrectly flagged; FN = missed spam; TN = correctly unflagged ham. Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 is their harmonic mean. Specificity = TN/(TN+FP); balanced accuracy averages recall and specificity. Score metrics use only ranking, not the cutoff."""),
code("""display(pd.DataFrame([metrics['test_scores'],metrics['baseline_test_scores']],index=['Selected','Prior baseline']).round(5))
display(pd.DataFrame(metrics['test_decisions']).T.round(5))
display(report('classification_report.csv').round(5))
chart('08_holdout_precision_recall_roc.png')
chart('09_holdout_confusion_comparison.png')
chart('10_holdout_score_distribution.png')"""),
md("""## 10. Error analysis, model inspection and uncertainty
Inspect held-out errors by ID and length only, without exposing message contents. Evaluate predeclared length bands and check denominators. The shorter-message subgroup has more errors on this holdout; avoid deriving new thresholds from these test results.
A small generic term list shows signed Linear SVM word coefficients, not the largest overall vocabulary terms or causal influences. Coefficient magnitude depends on representation/scaling and other features. Some seemingly promotional words may have negative weights in this domain.
Illustrative 95% intervals use 1,000 within-class **row** bootstrap resamples with fixed trained model and cutoff; they do not account for correlated groups, training uncertainty, historical sampling, changes in spam prevalence or modern semantic attacks."""),
code("""display(report('test_errors.csv')[[ID,'actual_spam','predicted_spam','word_count','spam_score','outcome']].round(4))
display(report('test_length_slices.csv').round(4))
display(importance.round(4))
display(ci.round(5))
chart('11_holdout_message_length_slices.png')
chart('12_generic_word_coefficients.png')
chart('13_bootstrap_holdout_intervals.png')"""),
md("""## 11. Save and reuse the fitted pipeline
The joblib bundle contains deterministic normalization, both fitted TF-IDF vocabularies and the selected classifier. Metadata includes score semantics, OOF threshold, source schema, SHA-256 and training library version. Load trusted joblib files only because serialization can execute code. The example includes 10 actual test emails (labels removed), not samples generated for this project. We display only ID, score, flag and observed label."""),
code("""model,meta=load_trusted_model()
example=pd.read_csv(root/'data/processed/prediction_input_example.csv',keep_default_na=False)
scored=predict_rows(example,model,meta)
scored.to_csv(root/'reports/prediction_output_example.csv',index=False,float_format='%.15g')
display(scored.merge(pred[[ID,'actual_spam']],on=ID).round(5))
stored=pred.set_index(ID).loc[scored[ID]]
np.testing.assert_allclose(scored.spam_score,stored.spam_score,atol=1e-10)
assert np.array_equal(scored.predicted_spam,stored.predicted_spam)
print('Persisted pipeline scores match original test predictions.')"""),
md("""## 12. Executive summary and verification
The decision margin was fixed using OOF development scores and prioritizes few false positives. The higher cutoff reduces incorrect ham flags at the cost of more missed spam. No automatic deletion, live email handling or production guarantee is provided."""),
code("""d=metrics['test_decisions']['selected_tuned'];default=metrics['test_decisions']['selected_default']
display(Markdown(f'''
- Selected model: **{metrics['selected_model']}**, CV AP **{metrics['mean_cv_average_precision']:.4f}**.
- **{len(dev):,} development records**, **{len(test):,} held-out records** from **{quality['source_rows']:,} source emails**.
- Test AP **{metrics['test_scores']['average_precision']:.4f}**, ROC-AUC **{metrics['test_scores']['roc_auc']:.4f}**.
- At margin **{d['threshold']:.5f}**, accuracy **{d['accuracy']:.2%}**, precision **{d['precision']:.2%}**, recall **{d['recall']:.2%}**, F1 **{d['f1']:.4f}**.
- Correctly flagged **{d['tp']} of {metrics['test_spam']}** spam messages; **{d['fp']}** legitimate messages incorrectly flagged, **{d['fn']}** spam missed.
- Default cutoff would flag {default['fp']} ham incorrectly and miss {default['fn']} spam. The choice reflects an educational precision/recall trade-off.
'''))
display(Image(filename=str(root/'reports/email_spam_detection_overview.png'),width=1100))
assert len(raw)==5171 and len(clean)==len(dev)+len(test)==4672
assert len(pred)==934 and pred[ID].is_unique
assert set(dev[GROUP]).isdisjoint(test[GROUP])
assert pred.outcome.value_counts().to_dict()=={'TN':d['tn'],'TP':d['tp'],'FP':d['fp'],'FN':d['fn']}
assert comparison.selected.sum()==1 and sweep.selected.sum()==1
print('Notebook reconciliation checks: PASS')"""),
md("""## 13. Limitations and responsible extensions
- Enron-1 is historical preprocessed text from a specific research collection; underlying spam and ham are not representative of today's inboxes. Class share is sample share, not a universal spam rate. No reliable dates, message threading or sender identities.
- Exact and approximate lexical grouping reduces one source of evaluation optimism but cannot guarantee campaign, sender, thread or temporal independence.
- Normalization is heuristic; no HTML execution, attachments, live headers, authentication, DNS, URL reputation or external validation. It is not phishing/malware detection or a system that should automatically delete messages.
- Model scores are signed SVM margins, not calibrated probabilities. Precision depends on class prevalence. The threshold was chosen for an illustrative development objective, not optimized for operational cost.
- A future product would require current consented/de-identified data, temporal and cross-domain validation, monitoring for drift, stronger error investigation, a user-review quarantine, privacy/security controls and no autonomous execution of message content.

See README, DATA_DICTIONARY, METHODOLOGY, LEARNING_AND_PORTFOLIO, findings, original data, source manifest and tests.""")
    ]
    return nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','file_extension':'.py','mimetype':'text/x-python'}})
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--execute",action="store_true");ap.add_argument("--kernel",default="python3");ap.add_argument("--in-process",action="store_true")
    args=ap.parse_args();n=create_notebook()
    if args.execute:
        if args.in_process:
            shell=InteractiveShell.instance();cwd=Path.cwd();os.chdir(ROOT)
            try:
                index=0
                for c in n.cells:
                    if c.cell_type!="code":continue
                    index+=1;print(f"Executing cell {index}",flush=True)
                    with capture_output(stdout=True,stderr=True,display=True) as captured:
                        r=shell.run_cell(c.source,store_history=True)
                    if not r.success:raise RuntimeError(f"Cell {index} failed: {captured.stdout} {captured.stderr}") from (r.error_before_exec or r.error_in_exec)
                    c.execution_count=index;c.outputs=[]
                    if captured.stdout:c.outputs.append(nbf.v4.new_output("stream",name="stdout",text=captured.stdout))
                    if captured.stderr:c.outputs.append(nbf.v4.new_output("stream",name="stderr",text=captured.stderr))
                    for rich in captured.outputs:c.outputs.append(nbf.v4.new_output("display_data",data=rich.data,metadata=rich.metadata or {}))
            finally:os.chdir(cwd)
            n.metadata["execution_method"]="In-process IPython shell; genuine saved cell outputs; external kernel sockets unavailable in builder."
        else:
            n=NotebookClient(n,timeout=600,kernel_name=args.kernel,resources={"metadata":{"path":str(ROOT)}}).execute()
            n.metadata["execution_method"]="External Jupyter kernel via nbclient"
        n.metadata["kernelspec"]={"display_name":"Python 3","language":"python","name":"python3"}
        assert all(o.get("output_type")!="error" for c in n.cells if c.cell_type=="code" for o in c.outputs)
    target=ROOT/"notebooks/Email_Spam_Detection.ipynb";target.parent.mkdir(exist_ok=True)
    nbf.validate(n);nbf.write(n,target)
    if args.execute:
        html,_=HTMLExporter(template_name="lab").from_notebook_node(n,resources={"metadata":{"name":"Email_Spam_Detection"}})
        (ROOT/"reports/Email_Spam_Detection.html").write_text(html,encoding="utf-8")
    print(f"Saved {len(n.cells)} cells, executed {sum(bool(c.get('execution_count')) for c in n.cells if c.cell_type=='code')} code cells.")
if __name__=="__main__":main()
