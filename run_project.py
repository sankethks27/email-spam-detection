"""Regenerate the complete local experiment using the bundled real email data."""
import pandas as pd
from src.prepare import prepare,DATA,REPORTS
from src.model import fit_and_save
from src.predict import load_trusted_model,predict_rows
from src.visualize import main as plot
def main():
    _,_,dev,test,_=prepare();fit_and_save(dev,test)
    model,m=load_trusted_model()
    predict_rows(pd.read_csv(DATA/'prediction_input_example.csv'),model,m).to_csv(REPORTS/'prediction_output_example.csv',index=False,float_format='%.15g')
    plot()
    print('Complete offline project regenerated.')
if __name__=='__main__':main()
