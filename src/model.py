"""Grouped cross-validation, threshold tuning, final test and persisted text pipeline."""
import json
import numpy as np
import pandas as pd
from scipy.sparse import hstack
import sklearn,joblib
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB,ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (average_precision_score,roc_auc_score,precision_recall_curve,roc_curve,
    confusion_matrix,accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,classification_report)
from .prepare import prepare,ROOT,REPORTS,MODELS,ID,GROUP,TARGET,SEED,sha
from .text import normalize_many
CANDIDATES=[
 ('Prior baseline','word','prior',{}),
 ('Multinomial NB (word, alpha=.1)','word','mnb',{'alpha':.1}),
 ('Multinomial NB (word, alpha=.5)','word','mnb',{'alpha':.5}),
 ('Complement NB (word, alpha=.2)','word','cnb',{'alpha':.2}),
 ('Logistic regression (word, C=1)','word','lr',{'C':1}),
 ('Logistic regression (word, C=4)','word','lr',{'C':4}),
 ('Linear SVM (word, C=1)','word','svm',{'C':1}),
 ('Complement NB (word+char, alpha=.2)','hybrid','cnb',{'alpha':.2}),
 ('Logistic regression (word+char, C=4)','hybrid','lr',{'C':4}),
 ('Linear SVM (word+char, C=1)','hybrid','svm',{'C':1}),
]
PRECISION_TARGET=.98
def word_vectorizer():return TfidfVectorizer(analyzer='word',ngram_range=(1,2),token_pattern=r'(?u)\b\w\w+\b',lowercase=False,min_df=2,max_features=25000,sublinear_tf=True,norm='l2',dtype=np.float64)
def char_vectorizer():return TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),lowercase=False,min_df=3,max_features=35000,sublinear_tf=True,norm='l2',dtype=np.float64)
def features(kind):return word_vectorizer() if kind=='word' else FeatureUnion([('word',word_vectorizer()),('character',char_vectorizer())])
def classifier(kind,params):
    if kind=='prior':return DummyClassifier(strategy='prior')
    if kind=='mnb':return MultinomialNB(**params)
    if kind=='cnb':return ComplementNB(**params)
    if kind=='lr':return LogisticRegression(**params,solver='liblinear',max_iter=2000,random_state=SEED)
    if kind=='svm':return LinearSVC(**params,random_state=SEED,max_iter=5000)
    raise ValueError(kind)
def score(model,x):return model.predict_proba(x)[:,1] if hasattr(model,'predict_proba') else model.decision_function(x)
def decision(y,s,t):
    y=np.asarray(y);p=(np.asarray(s)>=t).astype(int);tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return {'threshold':float(t),'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),
        'precision':float(precision_score(y,p,zero_division=0)),'recall':float(recall_score(y,p,zero_division=0)),'f1':float(f1_score(y,p,zero_division=0)),
        'specificity':float(tn/(tn+fp)),'fpr':float(fp/(tn+fp)),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'flagged':int(p.sum())}
def threshold_search(y,s):
    y=np.asarray(y);s=np.asarray(s)
    # One threshold per distinct OOF score; cumulative counts sorted descending, ties included together.
    order=np.argsort(-s,kind='mergesort');ys=y[order];ss=s[order]
    last=np.r_[np.where(ss[:-1]!=ss[1:])[0],len(ss)-1]
    tp=np.cumsum(ys)[last];flags=last+1;fp=flags-tp;fn=y.sum()-tp;tn=len(y)-y.sum()-fp
    precision=tp/flags;recall=tp/y.sum();f1=np.divide(2*precision*recall,precision+recall,out=np.zeros_like(precision),where=(precision+recall)>0)
    d=pd.DataFrame({'threshold':ss[last],'flagged':flags,'tp':tp,'fp':fp,'tn':tn,'fn':fn,'precision':precision,'recall':recall,'f1':f1,
        'accuracy':(tp+tn)/len(y),'eligible':precision>=PRECISION_TARGET})
    eligible=d[d.eligible]
    chosen=(eligible.sort_values(['recall','precision','threshold'],ascending=False).iloc[0] if len(eligible) else d.sort_values(['f1','precision','threshold'],ascending=False).iloc[0])
    t=float(chosen.threshold);d['selected']=d.threshold.eq(t)
    return d,t,bool(len(eligible))
def s_metrics(y,s):return {'average_precision':float(average_precision_score(y,s)),'roc_auc':float(roc_auc_score(y,s))}
def safe_feature_summary(model):
    # Predeclared nonidentifying, ordinary exemplar terms; do not publish full vocabulary or raw messages.
    generic=['free','offer','money','discount','click','unsubscribe','order','credit','sale','limited','cash','price','deal','urltoken','emailtoken','numtoken',
       'meeting','schedule','report','contract','gas','project','invoice','attached','thanks','please','team','review','office','business','account','email','message','online']
    feat=model.named_steps['features'];clf=model.named_steps['classifier']
    if isinstance(feat,FeatureUnion):
        vector=feat.transformer_list[0][1]
    else:vector=feat
    vocab=vector.vocabulary_
    if hasattr(clf,'coef_'):weights=clf.coef_[0];interpret='signed linear decision coefficient'
    elif isinstance(clf,MultinomialNB):weights=clf.feature_log_prob_[1]-clf.feature_log_prob_[0];interpret='spam minus ham feature log probability'
    elif isinstance(clf,ComplementNB):weights=clf.feature_log_prob_[1]-clf.feature_log_prob_[0];interpret='spam minus ham complement-class weight'
    else:weights=np.zeros(len(vocab));interpret='prior baseline has no text effect'
    rows=[{'term':w,'word_feature_index':vocab[w],'weight':float(weights[vocab[w]]),'meaning':interpret} for w in generic if w in vocab]
    return pd.DataFrame(rows).sort_values('weight',ascending=False)
def fit_and_save(dev,test):
    folds=[];pred=[];vocab=[]
    # One fold-local vectorizer per representation, reused for candidates only within that fold.
    for f in range(5):
        a=dev.cv_fold.ne(f);b=~a
        assert set(dev.loc[a,GROUP]).isdisjoint(dev.loc[b,GROUP])
        tx=dev.loc[a,'normalized_text'];vx=dev.loc[b,'normalized_text'];ty=dev.loc[a,TARGET];vy=dev.loc[b,TARGET]
        word=word_vectorizer();char=char_vectorizer()
        wx=word.fit_transform(tx);wv=word.transform(vx);cx=char.fit_transform(tx);cv=char.transform(vx)
        X={'word':(wx,wv),'hybrid':(hstack([wx,cx],format='csr'),hstack([wv,cv],format='csr'))}
        vocab.append({'fold':f,'train_rows':len(tx),'validation_rows':len(vx),'word_features':wx.shape[1],'character_features':cx.shape[1],'union_features':wx.shape[1]+cx.shape[1]})
        for name,rep,kind,params in CANDIDATES:
            xt,xv=X[rep];clf=classifier(kind,params);clf.fit(xt,ty);s=score(clf,xv)
            folds.append({'model':name,'representation':rep,'algorithm':kind,'fold':f,'train_rows':len(tx),'validation_rows':len(vx),**s_metrics(vy,s)})
            pred.extend({'model':name,'fold':f,ID:int(i),GROUP:int(g),'actual_spam':int(y),'score':float(sc)} for i,g,y,sc in zip(dev.loc[b,ID],dev.loc[b,GROUP],vy,s))
        print(f'Completed fold {f+1}/5',flush=True)
    folds=pd.DataFrame(folds);oof=pd.DataFrame(pred)
    folds.to_csv(REPORTS/'cv_fold_metrics.csv',index=False,float_format='%.12f');oof.to_csv(REPORTS/'oof_predictions.csv',index=False,float_format='%.15g')
    pd.DataFrame(vocab).to_csv(REPORTS/'cv_vocabulary_sizes.csv',index=False)
    comp=folds.groupby(['model','representation','algorithm']).agg(mean_cv_ap=('average_precision','mean'),sd_cv_ap=('average_precision','std'),mean_cv_roc_auc=('roc_auc','mean')).reset_index().sort_values(['mean_cv_ap','model'],ascending=[False,True]).reset_index(drop=True)
    best=comp.iloc[0];name=best.model;rep=best.representation;kind=best.algorithm
    params=next(v[3] for v in CANDIDATES if v[0]==name)
    comp['selected']=comp.model.eq(name);comp.to_csv(REPORTS/'model_comparison.csv',index=False,float_format='%.12f')
    selected=oof[oof.model.eq(name)].copy()
    sweep,t,target_met=threshold_search(selected.actual_spam,selected.score)
    sweep.to_csv(REPORTS/'oof_threshold_search.csv',index=False,float_format='%.15g')
    oof_default=0. if kind=='svm' else .5
    model=Pipeline([('normalize',FunctionTransformer(normalize_many,validate=False)),('features',features(rep)),('classifier',classifier(kind,params))])
    model.fit(dev.text,dev[TARGET]);s=score(model,test.text);y=test[TARGET].to_numpy()
    default=decision(y,s,oof_default);tuned=decision(y,s,t);prior=np.full(len(test),dev[TARGET].mean());baseline=decision(y,prior,.5)
    decisions={'selected_tuned':tuned,'selected_default':default,'majority_baseline':baseline}
    p=test[[ID,'source_id',GROUP,'label','raw_chars','clean_chars','word_count']].copy()
    p['actual_spam']=y;p['spam_score']=s;p['predicted_spam']=(s>=t).astype(int)
    p['default_flag']=(s>=oof_default).astype(int)
    p['outcome']=np.select([(y==0)&(p.predicted_spam==0),(y==0)&(p.predicted_spam==1),(y==1)&(p.predicted_spam==0)],['TN','FP','FN'],default='TP')
    p.to_csv(REPORTS/'test_predictions.csv',index=False,float_format='%.15g')
    pd.DataFrame(decisions).T.rename_axis('variant').reset_index().to_csv(REPORTS/'test_decision_comparison.csv',index=False,float_format='%.12f')
    pd.DataFrame(classification_report(y,p.predicted_spam,labels=[0,1],target_names=['ham','spam'],zero_division=0,output_dict=True)).T.to_csv(REPORTS/'classification_report.csv')
    pr,rc,pt=precision_recall_curve(y,s);pd.DataFrame({'precision':pr,'recall':rc,'threshold':np.r_[pt,np.nan]}).to_csv(REPORTS/'test_pr_curve.csv',index=False)
    fpr,tpr,rt=roc_curve(y,s);pd.DataFrame({'fpr':fpr,'tpr':tpr,'threshold':rt}).to_csv(REPORTS/'test_roc_curve.csv',index=False)
    # Test errors contain lineage and metrics only, not raw text (review offline if needed).
    p[p.outcome.isin(['FP','FN'])].sort_values(['outcome','spam_score'],ascending=[True,False]).to_csv(REPORTS/'test_errors.csv',index=False,float_format='%.15g')
    p['length_band']=pd.cut(p.word_count,[-1,25,100,300,np.inf],labels=['0–25','26–100','101–300','301+'])
    slices=[]
    for label,a in p.groupby('length_band',observed=True):
        yp=a.actual_spam.to_numpy();sp=a.spam_score.to_numpy();flag=a.predicted_spam.to_numpy()
        tn,fp,fn,tp=confusion_matrix(yp,flag,labels=[0,1]).ravel()
        slices.append({'length_band':str(label),'emails':len(a),'spam':int(yp.sum()),'ham':int(len(a)-yp.sum()),'tn':tn,'fp':fp,'fn':fn,'tp':tp,
          'precision':tp/(tp+fp) if tp+fp else np.nan,'recall':tp/(tp+fn) if tp+fn else np.nan,
          'fpr':fp/(fp+tn) if fp+tn else np.nan,'accuracy':(tp+tn)/len(a),'ap':average_precision_score(yp,sp) if 0<yp.sum()<len(a) else np.nan})
    pd.DataFrame(slices).to_csv(REPORTS/'test_length_slices.csv',index=False,float_format='%.12f')
    importance=safe_feature_summary(model);importance.to_csv(REPORTS/'generic_word_weights.csv',index=False,float_format='%.12f')
    # Fixed model, within-class bootstrap for score metrics, not deployment generalization.
    rng=np.random.default_rng(SEED+10);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);res=[]
    for _ in range(1000):
        inds=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
        yy=y[inds];ss=s[inds];f=(ss>=t)
        res.append([average_precision_score(yy,ss),roc_auc_score(yy,ss),precision_score(yy,f,zero_division=0),recall_score(yy,f,zero_division=0)])
    point=[average_precision_score(y,s),roc_auc_score(y,s),tuned['precision'],tuned['recall']]
    ci=pd.DataFrame({'metric':['average_precision','roc_auc','precision','recall'],'estimate':point,'ci_low':np.quantile(res,.025,axis=0),'ci_high':np.quantile(res,.975,axis=0),'replicates':1000})
    ci.to_csv(REPORTS/'test_bootstrap_intervals.csv',index=False,float_format='%.12f')
    mat=model.named_steps['features'].transform([dev.normalized_text.iloc[0]])
    metrics={'selected_model':name,'algorithm':kind,'representation':rep,'parameters':params,'feature_count':mat.shape[1],
        'mean_cv_average_precision':float(best.mean_cv_ap),'sd_cv_average_precision':float(best.sd_cv_ap),
        'selection_rule':'highest mean 5-fold grouped development AP; alphabetical tie-break',
        'precision_target':PRECISION_TARGET,'oof_precision_constraint_met':target_met,'selected_threshold':t,'default_threshold':oof_default,
        'threshold_rule':'maximize pooled OOF recall subject to precision >= .98; tie higher precision, then higher threshold; fallback max F1 if no feasible threshold',
        'score_type':'raw signed SVM decision margin (not probability)' if kind=='svm' else 'raw model predict_proba score (not calibrated probability)',
        'development_rows':len(dev),'test_rows':len(test),'test_spam':int(y.sum()),'test_spam_share':float(y.mean()),
        'oof_tuned':decision(selected.actual_spam,selected.score,t),'test_scores':s_metrics(y,s),'baseline_test_scores':s_metrics(y,prior),'test_decisions':decisions,
        'limitations':'Historical Enron-1 subset; preprocessed text, incomplete metadata and temporal/identity/near-duplicate isolation; no modern external or adversarial validation. Threshold only illustrative. Do not automatically delete or send emails; use a review/quarantine workflow in a future separately validated system.'}
    (REPORTS/'model_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    path=MODELS/'spam_tfidf_pipeline.joblib';joblib.dump(model,path,compress=3)
    meta={'artifact':path.name,'sha256':sha(path),'sklearn_version':sklearn.__version__,'numpy_version':np.__version__,'raw_input':'text (plain inert email text)','selected_model':name,'score_type':metrics['score_type'],'threshold':t,'default_threshold':oof_default,'positive_label':1,'labels':{'0':'ham','1':'spam'},'feature_count':int(mat.shape[1]),'warning':'Trusted joblib only. No network access, live mail, links, deletion or execution of message contents.'}
    (MODELS/'model_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(comp.to_string(index=False),flush=True);print(json.dumps(metrics,indent=2),flush=True)
    return comp,folds,p,importance,metrics,sweep,ci
def main():
    _,_,dev,test,_=prepare();fit_and_save(dev,test)
if __name__=='__main__':main()
