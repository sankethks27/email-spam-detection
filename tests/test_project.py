"""Reconcile dataset provenance, split design, validation, scores and saved outputs."""
import json,unittest
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix
from src.prepare import ROOT,DATA,REPORTS,ARCHIVE,RAW,MODELS,ID,GROUP,TARGET,sha,groups_for_text
from src.text import normalize_many,normalize_text
from src.model import threshold_search
from src.predict import load_trusted_model,predict_rows
class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=pd.read_csv(RAW,keep_default_na=False)
        cls.clean=pd.read_csv(DATA/'cleaned_emails.csv',keep_default_na=False)
        cls.dev=pd.read_csv(DATA/'development_emails.csv',keep_default_na=False)
        cls.test=pd.read_csv(DATA/'test_emails.csv',keep_default_na=False)
        cls.pred=pd.read_csv(REPORTS/'test_predictions.csv',float_precision='round_trip')
        cls.metrics=json.loads((REPORTS/'model_metrics.json').read_text())
    def report(self,n):return pd.read_csv(REPORTS/n,float_precision='round_trip')
    def test_01_original_source(self):
        manifest=json.loads((ROOT/'data/source_manifest.json').read_text())
        self.assertEqual(sha(ARCHIVE),'ecb669009678f66fe27a21e94c130d816c38cf9c350c5e434156dc658d3299df')
        self.assertEqual(sha(RAW),'65386c0361eb99c0be3835d6488cbb9dda2ae0575eb37d2ab543c52a2c7619cb')
        self.assertEqual(sha(ARCHIVE),manifest['archive_sha256'])
        self.assertEqual(sha(RAW),manifest['csv_sha256'])
        with ZipFile(ARCHIVE) as z:
            self.assertIsNone(z.testzip());self.assertEqual(z.read('spam_ham_dataset.csv'),RAW.read_bytes())
        self.assertEqual(self.raw.shape,(5171,4));self.assertEqual(self.raw.label.value_counts().to_dict(),{'ham':3672,'spam':1499})
        self.assertEqual(self.raw.text.duplicated().sum(),178)
        self.assertTrue(self.raw['Unnamed: 0'].is_unique)
        self.assertTrue(self.raw.label.map({'ham':0,'spam':1}).eq(self.raw.label_num).all())
    def test_02_normalization_and_lineage(self):
        detail=self.report('row_lineage.csv')
        self.assertEqual(len(detail),5171);self.assertTrue(detail[ID].is_unique)
        self.assertEqual(detail.disposition.value_counts().to_dict(),{'retained':4672,'normalized_text_duplicate':320,'exact_text_duplicate':163,'empty_after_cleaning':16})
        self.assertEqual(set(detail.loc[detail.disposition=='retained',ID]),set(self.clean[ID]))
        self.assertTrue(self.clean.normalized_text.is_unique and self.clean.normalized_text.ne('').all())
        source=self.raw.iloc[self.clean[ID].to_numpy()-1]
        np.testing.assert_array_equal(source.label_num,self.clean[TARGET])
        np.testing.assert_array_equal(source['Unnamed: 0'],self.clean.source_id)
        np.testing.assert_array_equal(normalize_many(source.text),self.clean.normalized_text)
        self.assertEqual(int(self.clean[TARGET].sum()),1455)
        # Unit-test string only; not part of the dataset, training, evaluation or example predictions.
        sample=normalize_text('Subject: Meeting\nFrom: test@example.invalid\nCONTACT test@example.invalid 123 <b>agenda</b>')
        self.assertIn('meeting',sample);self.assertIn('emailtoken',sample);self.assertIn('numtoken',sample)
        self.assertNotIn('test@example.invalid',sample);self.assertNotIn('<b>',sample)
    def test_03_duplicate_aware_groups_and_splits(self):
        self.assertEqual((len(self.dev),len(self.test)),(3738,934))
        self.assertEqual((self.dev[TARGET].sum(),self.test[TARGET].sum()),(1164,291))
        self.assertEqual(len(set(self.dev[ID])|set(self.test[ID])),4672)
        self.assertFalse(set(self.dev[ID])&set(self.test[ID]));self.assertFalse(set(self.dev[GROUP])&set(self.test[GROUP]))
        self.assertTrue(self.dev.groupby(GROUP).cv_fold.nunique().eq(1).all())
        self.assertEqual(self.clean[GROUP].nunique(),4262)
        grouped,edges=groups_for_text(self.clean.sort_values(ID).normalized_text)
        np.testing.assert_array_equal(grouped,self.clean.sort_values(ID)[GROUP]);self.assertEqual(edges,593)
        audit=self.report('similar_message_groups.csv')
        self.assertTrue(audit.partitions.eq(1).all());self.assertEqual(audit.emails.sum(),4672)
    def test_04_grouped_validation_selection(self):
        c=self.report('model_comparison.csv');fold=self.report('cv_fold_metrics.csv');oof=self.report('oof_predictions.csv')
        self.assertEqual((len(c),len(fold),len(oof)),(10,50,37380));self.assertEqual(c.selected.sum(),1)
        self.assertEqual(c[c.selected].iloc[0].model,self.metrics['selected_model'])
        self.assertAlmostEqual(c[c.selected].iloc[0].mean_cv_ap,c.mean_cv_ap.max())
        for name,g in oof.groupby('model'):
            self.assertEqual(set(g[ID]),set(self.dev[ID]));self.assertTrue(g[ID].is_unique)
            self.assertFalse(set(g[ID])&set(self.test[ID]))
            np.testing.assert_array_equal(g.fold,self.dev.set_index(ID).loc[g[ID],'cv_fold'])
            np.testing.assert_array_equal(g.actual_spam,self.dev.set_index(ID).loc[g[ID],TARGET])
        v=self.report('cv_vocabulary_sizes.csv')
        self.assertTrue(v.train_rows.add(v.validation_rows).eq(len(self.dev)).all())
        self.assertTrue(v.word_features.le(25000).all() and v.character_features.le(35000).all())
        self.assertTrue(v.union_features.eq(v.word_features+v.character_features).all())
    def test_05_oof_threshold(self):
        oof=self.report('oof_predictions.csv');g=oof[oof.model.eq(self.metrics['selected_model'])]
        sweep,t,feasible=threshold_search(g.actual_spam,g.score)
        self.assertTrue(feasible);self.assertAlmostEqual(t,self.metrics['selected_threshold'],places=12)
        r=sweep[sweep.selected].iloc[0];self.assertGreaterEqual(r.precision,.98)
        self.assertAlmostEqual(r.recall,sweep.loc[sweep.eligible,'recall'].max())
        self.assertEqual(self.report('oof_threshold_search.csv').selected.sum(),1)
    def test_06_holdout_metrics(self):
        p=self.pred;m=self.metrics;d=m['test_decisions']['selected_tuned'];y=p.actual_spam.to_numpy();s=p.spam_score.to_numpy()
        self.assertEqual(set(p[ID]),set(self.test[ID]))
        np.testing.assert_array_equal(y,self.test.set_index(ID).loc[p[ID],TARGET])
        np.testing.assert_array_equal(p.predicted_spam,(s>=m['selected_threshold']).astype(int))
        np.testing.assert_array_equal(confusion_matrix(y,p.predicted_spam,labels=[0,1]).ravel(),[641,2,12,279])
        self.assertEqual(p.outcome.value_counts().to_dict(),{'TN':641,'FP':2,'FN':12,'TP':279})
        self.assertAlmostEqual(d['precision'],279/281);self.assertAlmostEqual(d['recall'],279/291)
        self.assertAlmostEqual(average_precision_score(y,s),m['test_scores']['average_precision'],places=12)
        self.assertAlmostEqual(roc_auc_score(y,s),m['test_scores']['roc_auc'],places=12)
        self.assertEqual(m['test_decisions']['selected_default']['fp'],4)
        self.assertEqual(m['test_decisions']['majority_baseline']['recall'],0)
    def test_07_model_vocabulary_and_full_saved_scores(self):
        model,meta=load_trusted_model();self.assertEqual(meta['sha256'],sha(MODELS/meta['artifact']))
        feat=model.named_steps['features'];word=feat.transformer_list[0][1];char=feat.transformer_list[1][1]
        self.assertEqual(len(word.vocabulary_),25000);self.assertEqual(len(char.vocabulary_),35000)
        self.assertEqual(meta['feature_count'],60000)
        # Verify fitted IDF corresponds solely to the development corpus.
        X=word.transform(self.dev.normalized_text)
        for term in ['free','offer','meeting','contract','money']:
            j=word.vocabulary_[term];self.assertAlmostEqual(word.idf_[j],np.log((1+len(self.dev))/(1+X[:,j].getnnz()))+1,places=10)
        frame=pd.DataFrame({ID:self.test[ID],'text':self.raw.iloc[self.test[ID].to_numpy()-1].text.to_numpy()})
        scored=predict_rows(frame,model,meta)
        p=self.pred.set_index(ID).loc[scored[ID]]
        np.testing.assert_allclose(scored.spam_score,p.spam_score,atol=1e-10)
        np.testing.assert_array_equal(scored.predicted_spam,p.predicted_spam)
    def test_08_real_examples_and_invalid_input(self):
        model,meta=load_trusted_model();frame=pd.read_csv(DATA/'prediction_input_example.csv',keep_default_na=False)
        self.assertEqual(len(frame),10);self.assertEqual(list(frame.columns),[ID,'text'])
        self.assertTrue(set(frame[ID]).issubset(set(self.test[ID])))
        np.testing.assert_array_equal(self.raw.iloc[frame[ID].to_numpy()-1].text,frame.text)
        expected=predict_rows(frame,model,meta)
        pd.testing.assert_frame_equal(expected,self.report('prediction_output_example.csv'),check_exact=False,atol=1e-10)
        for wrong in [pd.DataFrame({'message':['test']}),pd.DataFrame({'text':['']}),pd.DataFrame({'text':[None]}),frame.assign(row_id=1)]:
            with self.assertRaises(ValueError):predict_rows(wrong,model,meta)
    def test_09_error_slice_report_reconciliation(self):
        s=self.report('test_length_slices.csv');d=self.metrics['test_decisions']['selected_tuned']
        self.assertEqual(s.emails.sum(),934);self.assertEqual(s.spam.sum(),291)
        for c in ['tn','fp','fn','tp']:self.assertEqual(s[c].sum(),d[c])
        err=self.report('test_errors.csv');self.assertEqual(len(err),14)
        self.assertEqual(set(err[ID]),set(self.pred.loc[self.pred.outcome.isin(['FP','FN']),ID]))
        self.assertNotIn('text',err)
        ci=self.report('test_bootstrap_intervals.csv')
        self.assertTrue(ci.replicates.eq(1000).all());self.assertTrue(ci.ci_low.le(ci.estimate).all() and ci.ci_high.ge(ci.estimate).all())
    def test_10_executed_notebook_and_figures(self):
        n=json.loads((ROOT/'notebooks/Email_Spam_Detection.ipynb').read_text())
        code=[x for x in n['cells'] if x['cell_type']=='code']
        self.assertEqual(len(code),12);self.assertEqual([x['execution_count'] for x in code],list(range(1,13)))
        outputs=[o for x in code for o in x['outputs']]
        self.assertFalse(any(o['output_type']=='error' for o in outputs))
        self.assertEqual(sum('image/png' in o.get('data',{}) for o in outputs),14)
        self.assertIn('Notebook reconciliation checks: PASS',json.dumps(outputs))
        self.assertEqual(len(list((REPORTS/'figures').glob('*.png'))),13)
        self.assertGreater((REPORTS/'Email_Spam_Detection.html').stat().st_size,100000)
        self.assertGreater((REPORTS/'email_spam_detection_overview.png').stat().st_size,10000)
if __name__=='__main__':unittest.main()
