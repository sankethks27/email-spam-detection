"""Render offline figures using only aggregate counts and generic vocabulary."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import FancyBboxPatch
from .prepare import DATA,REPORTS,TARGET
FIG=REPORTS/'figures'
INK='#173747';MUTED='#567181';TEAL='#087f86';BLUE='#4e76a1';GOLD='#bc8647';RED='#ac5c59';BG='#f0f5f6';GRID='#dae6e9'
def init():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,
      'axes.titleweight':'bold','axes.titlecolor':INK,'text.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
      'axes.spines.bottom':False,'axes.grid':True,'grid.color':GRID,'grid.alpha':.8,'axes.axisbelow':True,'legend.frameon':False,'figure.facecolor':'white'})
def header(fig,title,sub):
    fig.text(.045,.965,title,fontsize=19,fontweight='bold',color=INK,va='top')
    fig.text(.045,.91,sub,fontsize=10,color=MUTED,va='top')
def save(fig,name):
    FIG.mkdir(exist_ok=True);fig.savefig(FIG/name,dpi=165,bbox_inches='tight',pad_inches=.24,facecolor=fig.get_facecolor());plt.close(fig)
def csv(n):return pd.read_csv(REPORTS/n)
def split_chart(q,d):
    fig,ax=plt.subplots(figsize=(10.8,5.2));fig.subplots_adjust(top=.76,bottom=.14,left=.23,right=.92)
    header(fig,'From real source records to a grouped holdout','No synthetic mail • duplicate and empty normalized texts excluded • groups cannot cross partitions')
    names=['Source CSV','Retained unique text','Development','Test holdout']
    ham=[q['source_ham'],q['retained_ham'],*d.ham];spam=[q['source_spam'],q['retained_spam'],*d.spam]
    y=np.arange(4);ax.barh(y,ham,color=BLUE,label='Ham');ax.barh(y,spam,left=ham,color=GOLD,label='Spam')
    for i,(h,s) in enumerate(zip(ham,spam)):
        ax.text(h/2,i,f'{h:,}',ha='center',va='center',fontweight='bold',color='white')
        ax.text(h+s/2,i,f'{s:,}',ha='center',va='center',fontweight='bold',color='white')
        ax.text(h+s+60,i,f'{h+s:,}',va='center',color=MUTED)
    ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(0,5700);ax.set_xlabel('Email records');ax.legend(loc='lower right')
    save(fig,'01_data_and_grouped_split.png')
def lengths(dev):
    fig,axs=plt.subplots(1,2,figsize=(11.5,5.3));fig.subplots_adjust(top=.75,bottom=.17,left=.105,right=.96,wspace=.30)
    header(fig,'Message length differs across historical classes','Development only • logarithmic counts preserve long-tail detail • length alone is not a spam rule')
    for a,c,x in [(axs[0],'word_count','Normalized words'),(axs[1],'clean_chars','Normalized characters')]:
        for label,col in [('ham',BLUE),('spam',GOLD)]:
            vals=np.log10(1+dev.loc[dev.label.eq(label),c]);a.hist(vals,bins=28,density=True,alpha=.48,color=col,label=label.title())
            a.axvline(np.median(vals),color=col,ls='--',lw=1.5)
        a.set_xlabel('log10(1 + '+x.lower()+')');a.set_ylabel('Density');a.set_title(x);a.legend()
    save(fig,'02_development_length_distributions.png')
def dev_terms(dev):
    terms=['free','offer','money','online','account','meeting','schedule','contract','gas','attached','thanks','urltoken','emailtoken','numtoken']
    rows=[]
    for term in terms:
        for label,g in dev.groupby('label'):
            k=int(g.normalized_text.str.contains(r'\b'+term+r'\b',regex=True).sum())
            rows.append({'term':term,'label':label,'emails_containing':k,'total':len(g),'share':k/len(g)})
    table=pd.DataFrame(rows);table.to_csv(REPORTS/'development_generic_term_presence.csv',index=False,float_format='%.12f')
    p=table.pivot(index='term',columns='label',values='share').loc[terms]
    fig,ax=plt.subplots(figsize=(11.3,6.0));fig.subplots_adjust(top=.79,bottom=.13,left=.15,right=.95)
    header(fig,'Generic terms appear at different rates','Development only • share of emails containing each preselected term, not a causal signal')
    y=np.arange(len(p));ax.barh(y-.18,p.ham,height=.32,color=BLUE,label='Ham');ax.barh(y+.18,p.spam,height=.32,color=GOLD,label='Spam')
    ax.set_yticks(y,p.index);ax.invert_yaxis();ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Share of class containing term');ax.legend(loc='upper right')
    save(fig,'03_development_generic_term_presence.png')
def groups(q):
    g=csv('similar_message_groups.csv');counts=g.emails.value_counts().sort_index()
    fig,ax=plt.subplots(figsize=(10.4,5.0));fig.subplots_adjust(top=.74,bottom=.18,left=.1,right=.94)
    header(fig,'Lexical groups help contain repeated email templates','Binary hashed word uni/bigram cosine ≥ 0.90; connected components; grouping only, not model features')
    bins=pd.cut(g.emails,[0,1,2,4,9,np.inf],labels=['1','2','3–4','5–9','10+'])
    v=bins.value_counts(sort=False)
    bars=ax.bar(v.index.astype(str),v.values,color=[TEAL]+[BLUE]*4,width=.6)
    ax.set_yscale('log');ax.set_ylim(1,max(v.values)*2)
    for b,n in zip(bars,v):ax.text(b.get_x()+b.get_width()/2,n*1.14,f'{n:,}',ha='center',fontweight='bold')
    ax.set_xlabel('Messages in a similarity group');ax.set_ylabel('Number of groups (log scale)')
    save(fig,'04_similarity_group_sizes.png')
def compare(comp):
    fig,ax=plt.subplots(figsize=(11.8,6.2));fig.subplots_adjust(top=.81,bottom=.13,left=.35,right=.93)
    header(fig,'Word + character Linear SVM leads validation','Five grouped development folds • mean AP with one fold-standard-deviation error bar')
    y=np.arange(len(comp));v=comp.mean_cv_ap;sd=comp.sd_cv_ap
    ax.barh(y,v,color=[TEAL if s else BLUE if m!='Prior baseline' else '#a0b6c2' for s,m in zip(comp.selected,comp.model)],xerr=sd,error_kw={'ecolor':INK,'capsize':3,'lw':1},height=.59)
    for i,(a,b) in enumerate(zip(v,sd)):ax.text(a+b+.012,i,f'{a:.4f}',va='center',fontsize=9)
    ax.set_yticks(y,comp.model);ax.tick_params(axis='y',labelsize=9);ax.invert_yaxis();ax.set_xlim(0,1.10);ax.set_xlabel('Mean cross-validation average precision')
    save(fig,'05_validation_model_comparison.png')
def vocabulary():
    v=csv('cv_vocabulary_sizes.csv');fig,ax=plt.subplots(figsize=(10.4,5.0));fig.subplots_adjust(top=.74,bottom=.15,left=.11,right=.94)
    header(fig,'TF-IDF vocabularies are fitted inside each fold','Word uni/bigrams and character 3–5 grams • selected model uses their sparse union')
    x=np.arange(5);ax.bar(x,v.word_features,color=BLUE,label='Word features');ax.bar(x,v.character_features,bottom=v.word_features,color=TEAL,label='Character features')
    for i,n in enumerate(v.union_features):ax.text(i,n+1200,f'{n:,}',ha='center',fontweight='bold')
    ax.set_xticks(x,[f'Fold {i+1}' for i in x]);ax.set_ylim(0,71000);ax.set_ylabel('Features');ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2)
    save(fig,'06_fold_local_vocabulary_sizes.png')
def threshold(m):
    s=csv('oof_threshold_search.csv').sort_values('threshold');fig,ax=plt.subplots(figsize=(11.2,5.4));fig.subplots_adjust(top=.75,bottom=.14,left=.1,right=.96)
    header(fig,'Tune a conservative spam flag on development scores','OOF-only threshold: maximize recall while precision ≥ 98%; raw SVM margin, not probability')
    ax.plot(s.threshold,s.precision,label='Precision',color=TEAL,lw=2);ax.plot(s.threshold,s.recall,label='Recall',color=BLUE,lw=2)
    ax.axhline(m['precision_target'],color=GOLD,ls='--',label='98% precision objective')
    t=m['selected_threshold'];ax.axvline(t,color=RED,ls=':',lw=1.7,label=f'Selected margin {t:.3f}')
    ax.scatter([t,t],[m['oof_tuned']['precision'],m['oof_tuned']['recall']],color=[TEAL,BLUE],zorder=5)
    ax.set_ylim(0,1.06);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylabel('OOF metric');ax.set_xlabel('Signed SVM decision threshold');ax.legend(loc='lower center',ncol=2)
    save(fig,'07_oof_precision_recall_threshold.png')
def curves(m):
    p=csv('test_pr_curve.csv');r=csv('test_roc_curve.csv')
    fig,axs=plt.subplots(1,2,figsize=(11.5,5.4));fig.subplots_adjust(top=.75,bottom=.16,left=.10,right=.97,wspace=.30)
    header(fig,'Holdout discrimination is high in this historical corpus','934 grouped test emails • 291 spam • not evidence of modern inbox performance')
    a,b=axs;a.plot(p.recall,p.precision,color=TEAL,lw=2,label=f"AP = {m['test_scores']['average_precision']:.4f}");a.axhline(m['test_spam_share'],color=GOLD,ls='--',label='Prior baseline')
    d=m['test_decisions']['selected_tuned'];a.scatter(d['recall'],d['precision'],color=RED,s=35,zorder=4,label='Selected cutoff')
    a.set(xlim=(0,1.01),ylim=(0,1.04),xlabel='Recall',ylabel='Precision',title='Precision–recall');a.legend(loc='lower left')
    b.plot(r.fpr,r.tpr,color=TEAL,lw=2,label=f"ROC-AUC = {m['test_scores']['roc_auc']:.4f}");b.plot([0,1],[0,1],color=GOLD,ls='--',label='Random ranking');b.scatter(d['fpr'],d['recall'],color=RED,s=35,zorder=4,label='Selected cutoff')
    b.set(xlim=(0,1.01),ylim=(0,1.04),xlabel='False positive rate',ylabel='True positive rate',title='ROC curve');b.legend(loc='lower right')
    save(fig,'08_holdout_precision_recall_roc.png')
def draw_conf(ax,d,title=None):
    a=np.array([[d['tn'],d['fp']],[d['fn'],d['tp']]]);ax.imshow(a,cmap='Blues',vmin=0,vmax=643)
    tags=[['TN','FP'],['FN','TP']]
    for i in range(2):
        for j in range(2):ax.text(j,i,f'{a[i,j]:,}\n{tags[i][j]}',ha='center',va='center',color='white' if a[i,j]>350 else INK,fontweight='bold',fontsize=18)
    ax.set_xticks([0,1],['Ham','Spam']);ax.set_yticks([0,1],['Ham','Spam']);ax.set_xlabel('Predicted label');ax.set_ylabel('Actual label');ax.grid(False)
    if title:ax.set_title(title,pad=10)
def confusion(m):
    fig,axs=plt.subplots(1,2,figsize=(11.1,5.7));fig.subplots_adjust(top=.74,bottom=.15,left=.11,right=.94,wspace=.45)
    header(fig,'The higher cutoff protects more legitimate mail','Trade-off: more missed spam at the OOF-tuned cutoff; no test-set threshold selection')
    for ax,key,name in zip(axs,['selected_default','selected_tuned'],['Default margin 0','OOF-tuned margin 0.078']):
        d=m['test_decisions'][key];draw_conf(ax,d,f"{name}\nPrecision {d['precision']:.1%}  •  Recall {d['recall']:.1%}")
    save(fig,'09_holdout_confusion_comparison.png')
def score_dist(m,p):
    fig,ax=plt.subplots(figsize=(10.9,5.2));fig.subplots_adjust(top=.74,bottom=.15,left=.11,right=.95)
    header(fig,'Most spam and ham margins separate in this test set','Negative margins lean ham; positive margins lean spam; margins are not calibrated probabilities')
    for y,col,label in [(0,BLUE,'Ham'),(1,GOLD,'Spam')]:ax.hist(p.loc[p.actual_spam.eq(y),'spam_score'],bins=35,alpha=.60,color=col,label=label)
    ax.axvline(0,color=MUTED,ls='--',label='Default margin 0');ax.axvline(m['selected_threshold'],color=RED,ls=':',lw=2,label=f"Selected margin {m['selected_threshold']:.3f}")
    ax.set_xlabel('Signed SVM decision margin');ax.set_ylabel('Test messages');ax.legend()
    save(fig,'10_holdout_score_distribution.png')
def slices():
    s=csv('test_length_slices.csv');fig,ax=plt.subplots(figsize=(10.9,5.4));fig.subplots_adjust(top=.73,bottom=.20,left=.1,right=.95)
    header(fig,'Very short messages have the highest error rate','Fixed threshold • subgroup counts are shown • length slices are descriptive, not fairness groups')
    x=np.arange(len(s));w=.23
    for j,(c,col,l) in enumerate([('precision',TEAL,'Precision'),('recall',BLUE,'Recall'),('accuracy',GOLD,'Accuracy')]):
        ax.bar(x+(j-1)*w,s[c],width=w,color=col,label=l)
        for i,v in enumerate(s[c]):ax.text(i+(j-1)*w,v+.016,f'{100*v:.1f}',ha='center',fontsize=8)
    ax.set_xticks(x,[f'{a} words\n(n={b})' for a,b in zip(s.length_band,s.emails)]);ax.set_ylim(0,1.15);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3)
    save(fig,'11_holdout_message_length_slices.png')
def weights(imp):
    show=pd.concat([imp.head(7),imp.tail(7)]).sort_values('weight')
    fig,ax=plt.subplots(figsize=(10.9,6.1));fig.subplots_adjust(top=.80,bottom=.14,left=.17,right=.95)
    header(fig,'Selected generic words push the margin in different directions','Preselected ordinary terms, not necessarily top overall • weights describe model reliance, not rules')
    y=np.arange(len(show));ax.barh(y,show.weight,color=[TEAL if x>0 else BLUE for x in show.weight]);ax.axvline(0,color=MUTED,lw=.8)
    ax.set_yticks(y,show.term);ax.set_xlabel('Linear word-feature coefficient  (← ham / spam →)')
    save(fig,'12_generic_word_coefficients.png')
def intervals():
    s=csv('test_bootstrap_intervals.csv');fig,ax=plt.subplots(figsize=(10.8,4.9));fig.subplots_adjust(top=.72,bottom=.17,left=.22,right=.95)
    header(fig,'Holdout uncertainty remains important','1,000 within-class row bootstrap resamples • fixed classifier/cutoff • not external validation')
    y=np.arange(len(s));ax.errorbar(s.estimate,y,xerr=[s.estimate-s.ci_low,s.ci_high-s.estimate],fmt='o',color=TEAL,ecolor=BLUE,capsize=4,lw=2)
    ax.set_yticks(y,['Average precision','ROC-AUC','Precision','Recall']);ax.invert_yaxis();ax.set_xlim(.92,1.007);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Observed score and illustrative 95% interval')
    save(fig,'13_bootstrap_holdout_intervals.png')
def dashboard(m,q):
    d=m['test_decisions']['selected_tuned'];default=m['test_decisions']['selected_default']
    fig=plt.figure(figsize=(15,8.4),facecolor=BG);fig.text(.04,.956,'Email spam detection | TF-IDF + Linear SVM',fontsize=24,fontweight='bold',va='top')
    fig.text(.04,.900,'Real Enron-1 messages • grouped holdout • offline historical benchmark',fontsize=12,color=MUTED,va='top')
    for i,(title,value) in enumerate([('Held-out emails',f"{m['test_rows']:,}"),('Accuracy',f"{d['accuracy']:.2%}"),('Spam precision',f"{d['precision']:.2%}"),('Spam recall',f"{d['recall']:.2%}")]):
        x=.04+i*.229
        fig.add_artist(FancyBboxPatch((x,.735),.218,.125,boxstyle='round,pad=.003,rounding_size=.014',facecolor='white',edgecolor='#d0e2e7',transform=fig.transFigure))
        fig.text(x+.014,.822,title,fontsize=11,fontweight='bold',color=MUTED)
        fig.text(x+.014,.763,value,fontsize=24,fontweight='bold',color=TEAL)
    fig.text(.075,.676,'Holdout confusion matrix',fontsize=15,fontweight='bold')
    a=fig.add_axes([.075,.21,.38,.43],facecolor=BG);draw_conf(a,d)
    fig.text(.52,.676,'Precision–recall trade-off',fontsize=15,fontweight='bold')
    b=fig.add_axes([.52,.36,.43,.265],facecolor=BG)
    y=np.arange(2);w=.29
    for offs,dd,col,label in [(-w/2,default,BLUE,'Default margin 0'),(w/2,d,TEAL,'OOF-tuned margin 0.078')]:
        vals=[dd['precision'],dd['recall']];b.barh(y+offs,vals,height=w*.94,color=col,label=label)
        for yi,v in zip(y+offs,vals):b.text(v+.006,yi,f'{v:.1%}',va='center',fontsize=11,color=INK)
    b.set_yticks(y,['Precision','Recall']);b.invert_yaxis();b.set_xlim(0,1.14);b.xaxis.set_major_formatter(PercentFormatter(1));b.legend(loc='lower left',bbox_to_anchor=(0,-.30),ncol=2,fontsize=9)
    fig.text(.52,.251,'2 legitimate emails incorrectly flagged',fontsize=15,fontweight='bold',color=INK)
    fig.text(.52,.207,'279 of 291 spam messages detected; 12 missed.',fontsize=12,color=MUTED)
    fig.text(.04,.101,f"{q['source_rows']:,} source emails → {q['retained_rows']:,} unique usable emails • Test AP {m['test_scores']['average_precision']:.4f} • ROC-AUC {m['test_scores']['roc_auc']:.4f}",fontsize=12,fontweight='bold')
    fig.text(.04,.06,'Historical preprocessed corpus, not a modern inbox guarantee. Raw SVM margins are not probabilities; never automatically delete or send mail.',fontsize=10.5,color=MUTED)
    fig.savefig(REPORTS/'email_spam_detection_overview.png',dpi=165,bbox_inches='tight',pad_inches=.22,facecolor=BG);plt.close(fig)
def main():
    init();q=json.loads((REPORTS/'data_quality.json').read_text());m=json.loads((REPORTS/'model_metrics.json').read_text())
    dev=pd.read_csv(DATA/'development_emails.csv');p=csv('test_predictions.csv');comp=csv('model_comparison.csv');imp=csv('generic_word_weights.csv')
    split_chart(q,csv('split_summary.csv'));lengths(dev);dev_terms(dev);groups(q);compare(comp);vocabulary();threshold(m);curves(m);confusion(m);score_dist(m,p);slices();weights(imp);intervals();dashboard(m,q)
    print('Saved 13 detailed figures and overview.')
if __name__=='__main__':main()
