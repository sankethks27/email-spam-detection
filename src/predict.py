"""Offline educational classification; message content is inert text, never sent or rendered."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib,sklearn
from .prepare import MODELS,DATA,REPORTS,ID,sha
from .text import normalize_many
from .model import score
def load_trusted_model():
    m=json.loads((MODELS/'model_metadata.json').read_text());p=MODELS/m['artifact']
    if sha(p)!=m['sha256']:raise ValueError('Model digest mismatch. Do not load an untrusted artifact.')
    if sklearn.__version__!=m['sklearn_version']:raise ValueError(f"Install scikit-learn {m['sklearn_version']}.")
    return joblib.load(p),m
def predict_rows(frame,model,metadata):
    if 'text' not in frame:raise ValueError("CSV must contain a 'text' column.")
    if frame.empty or frame.text.isna().any() or not all(isinstance(s,str) for s in frame.text):raise ValueError('At least one nonmissing text string is required.')
    if any(not x for x in normalize_many(frame.text)):raise ValueError('Empty text after preprocessing is not scoreable.')
    if ID in frame and (frame[ID].isna().any() or not frame[ID].is_unique):raise ValueError('Optional row_id must be unique and nonmissing.')
    s=score(model,frame.text);threshold=float(metadata['threshold']);flag=(s>=threshold).astype(int)
    result=pd.DataFrame({'spam_score':s,'threshold':threshold,'predicted_spam':flag,'predicted_label':np.where(flag==1,'spam','ham')})
    if ID in frame:result.insert(0,ID,frame[ID].to_numpy())
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__)
    x=p.add_mutually_exclusive_group();x.add_argument('--input',type=Path);x.add_argument('--text-file',type=Path,help='UTF-8 plain text file. Do not open any embedded link.')
    p.add_argument('--output',type=Path,default=REPORTS/'prediction_output_example.csv')
    a=p.parse_args();model,meta=load_trusted_model()
    frame=pd.DataFrame({'text':[a.text_file.read_text(encoding='utf-8')]}) if a.text_file else pd.read_csv(a.input or DATA/'prediction_input_example.csv',keep_default_na=False)
    out=predict_rows(frame,model,meta);a.output.parent.mkdir(parents=True,exist_ok=True);out.to_csv(a.output,index=False,float_format='%.15g')
    print('Retrospective educational flag only; never automatically delete, transmit or act on email.')
    print(meta['score_type']);print(out.to_string(index=False))
if __name__=='__main__':main()
