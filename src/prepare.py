"""Load original Kaggle CSV and construct duplicate-aware fixed splits."""
from pathlib import Path
from zipfile import ZipFile
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from .text import normalize_many
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data/processed';REPORTS=ROOT/'reports';MODELS=ROOT/'models'
ARCHIVE=ROOT/'data/original/spam-mails-dataset.zip';RAW=ROOT/'data/original/spam_ham_dataset.csv'
ID='row_id';TARGET='is_spam';GROUP='similarity_group';SEED=42;CV_SEED=17
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def groups_for_text(texts):
    """Independent of labels, approximate cosine >= .90 on hashed binary word 1/2-grams.
    Connected components group near duplicates; no fitted vocabulary used for prediction."""
    n=len(texts);parent=np.arange(n)
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def connect(i,j):
        a,b=root(i),root(j)
        if a!=b:parent[max(a,b)]=min(a,b)
    x=HashingVectorizer(n_features=2**18,ngram_range=(1,2),binary=True,alternate_sign=False,norm='l2',
        token_pattern=r'(?u)\b\w+\b',lowercase=False,dtype=np.float32).transform(texts)
    edges=0
    for a in range(0,n,160):
        z=(x[a:a+160]@x.T).tocoo()
        keep=(z.data>=.9)&(z.col>z.row+a)
        for i,j in zip(z.row[keep]+a,z.col[keep]):connect(int(i),int(j))
        edges+=int(keep.sum())
    return np.array([root(i) for i in range(n)]),edges
def prepare():
    for p in [DATA,REPORTS,MODELS]:p.mkdir(exist_ok=True,parents=True)
    raw=pd.read_csv(RAW,keep_default_na=False)
    assert list(raw.columns)==['Unnamed: 0','label','text','label_num']
    assert raw.label.isin(['ham','spam']).all() and raw.label.map({'ham':0,'spam':1}).eq(raw.label_num).all()
    d=raw.rename(columns={'Unnamed: 0':'source_id','label_num':TARGET}).copy()
    d.insert(0,ID,np.arange(1,len(d)+1))
    d['normalized_text']=normalize_many(d.text)
    d['raw_chars']=d.text.str.len();d['clean_chars']=d.normalized_text.str.len();d['word_count']=d.normalized_text.str.split().str.len()
    # Same normalized text may have conflicting labels. Drop all ambiguous examples.
    conflicts=set(d.groupby('normalized_text')[TARGET].nunique().loc[lambda s:s>1].index)
    d['disposition']='retained'
    d.loc[d.normalized_text.eq(''),'disposition']='empty_after_cleaning'
    d.loc[d.normalized_text.isin(conflicts),'disposition']='conflicting_normalized_labels'
    mask=d.disposition.eq('retained')
    d.loc[mask & d.loc[mask,'text'].duplicated().reindex(d.index,fill_value=False),'disposition']='exact_text_duplicate'
    mask=d.disposition.eq('retained')
    d.loc[mask & d.loc[mask,'normalized_text'].duplicated().reindex(d.index,fill_value=False),'disposition']='normalized_text_duplicate'
    good=d[d.disposition.eq('retained')].copy().reset_index(drop=True)
    g,edges=groups_for_text(good.normalized_text.tolist())
    good[GROUP]=g
    sg=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    tr,te=next(sg.split(good,good[TARGET],g))
    dev=good.iloc[tr].copy().reset_index(drop=True);test=good.iloc[te].copy().reset_index(drop=True)
    assert set(dev[GROUP]).isdisjoint(test[GROUP])
    dev['cv_fold']=-1
    for f,(_,v) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=CV_SEED).split(dev,dev[TARGET],dev[GROUP])):
        dev.loc[v,'cv_fold']=f
    test['cv_fold']=-1
    dev['split']='development';test['split']='test'
    clean=pd.concat([dev,test]).sort_values(ID).reset_index(drop=True)
    # Export normalized texts with lineage, never render or hyperlink original messages.
    cols=[ID,'source_id',GROUP,'label',TARGET,'raw_chars','clean_chars','word_count','normalized_text','split','cv_fold']
    clean[cols].to_csv(DATA/'cleaned_emails.csv',index=False)
    dev[cols].to_csv(DATA/'development_emails.csv',index=False);test[cols].to_csv(DATA/'test_emails.csv',index=False)
    d[[ID,'source_id','label',TARGET,'disposition','raw_chars','clean_chars','word_count']].merge(clean[[ID,GROUP,'split','cv_fold']],on=ID,how='left').to_csv(REPORTS/'row_lineage.csv',index=False)
    # Actual frozen holdout texts; no fabricated messages/labels. Example has no target.
    example=pd.concat([test[test[TARGET]==i].sort_values(ID).head(5) for i in [0,1]]).sort_values(ID)
    example[[ID,'text']].to_csv(DATA/'prediction_input_example.csv',index=False)
    splits=pd.DataFrame([{'split':name,'emails':len(a),'ham':int(a[TARGET].eq(0).sum()),'spam':int(a[TARGET].sum()),'spam_share':a[TARGET].mean(),'groups':a[GROUP].nunique()} for name,a in [('development',dev),('test',test)]])
    splits.to_csv(REPORTS/'split_summary.csv',index=False)
    folds=dev.groupby('cv_fold')[TARGET].agg(validation_rows='size',spam='sum').reset_index();folds['train_rows']=len(dev)-folds.validation_rows;folds.to_csv(REPORTS/'cv_split_summary.csv',index=False)
    groups=clean.groupby(GROUP).agg(emails=(ID,'size'),spam=(TARGET,'sum'),labels=(TARGET,'nunique'),partitions=('split','nunique')).reset_index()
    groups.to_csv(REPORTS/'similar_message_groups.csv',index=False)
    d.groupby(['disposition','label']).size().unstack(fill_value=0).reset_index().to_csv(REPORTS/'cleaning_summary.csv',index=False)
    dev.groupby('label')[['raw_chars','clean_chars','word_count']].agg(['count','mean','median','min','max','std']).to_csv(REPORTS/'development_length_summary.csv')
    quality={'source_rows':len(raw),'source_columns':raw.shape[1],'source_ham':int(raw.label_num.eq(0).sum()),'source_spam':int(raw.label_num.sum()),
      'source_text_exact_duplicate_rows':int(raw.text.duplicated().sum()),'source_missing_cells':int(raw.eq('').sum().sum()),
      'retained_rows':len(good),'retained_ham':int(good[TARGET].eq(0).sum()),'retained_spam':int(good[TARGET].sum()),
      'disposition':d.disposition.value_counts().to_dict(),'conflicting_normalized_texts':len(conflicts),
      'near_duplicate_edges':edges,'similarity_groups':int(groups.shape[0]),'multi_message_groups':int(groups.emails.gt(1).sum()),'mixed_label_groups':int(groups.labels.gt(1).sum()),
      'max_group_size':int(groups.emails.max()),'development_rows':len(dev),'test_rows':len(test),'development_spam':int(dev[TARGET].sum()),'test_spam':int(test[TARGET].sum()),'group_overlap':0,
      'source_zip_sha256':sha(ARCHIVE),'source_csv_sha256':sha(RAW),'notes':'Actual Enron-1 email text as supplied by Kaggle; source already preprocessed. No dates/threads/senders or deployment prevalence. Approximate lexical grouping is not full thread, sender or campaign deduplication.'}
    (REPORTS/'data_quality.json').write_text(json.dumps(quality,indent=2)+'\n')
    manifest={'dataset':'Spam Mails Dataset (Enron-1 CSV)','publisher':'Venkatesh Garnepudi (venky73)','dataset_url':'https://www.kaggle.com/datasets/venky73/spam-mails-dataset',
      'download_url':'https://www.kaggle.com/api/v1/datasets/download/venky73/spam-mails-dataset','license_as_listed':'CC0 1.0 (mirror listing); original email authors may retain rights',
      'license_evidence':'https://huggingface.co/datasets/haoxianc/venky73_spam-mails-dataset','original_research':'Metsis, V., Androutsopoulos, I., Paliouras, G. (2006). Spam Filtering with Naive Bayes - Which Naive Bayes? CEAS 2006.',
      'original_readme':'https://www2.aueb.gr/users/ion/data/enron-spam/readme.txt','archive_sha256':quality['source_zip_sha256'],'csv_sha256':quality['source_csv_sha256'],
      'source_file':'original/spam_ham_dataset.csv','archive':'original/spam-mails-dataset.zip','original_rows':len(raw),
      'transformations':'Original archive and CSV unchanged. Reproducible local normalization, duplicate and conflict handling, similarity grouping, fixed split and downstream analysis. No synthetic records.',
      'warning':'Historical real messages may contain personal information, offensive content, and malicious links. Treat as inert text; do not click, contact, transmit or test in a live mail system.'}
    (ROOT/'data/source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(quality,indent=2),flush=True)
    return raw,clean,dev,test,quality
if __name__=='__main__':prepare()
