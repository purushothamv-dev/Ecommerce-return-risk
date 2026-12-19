import argparse
from pathlib import Path
import joblib,pandas as pd
from src.data import FEATURES,validate_frame
ROOT=Path(__file__).resolve().parents[1]; MODEL=ROOT/"reports"/"ecommerce_return_model.joblib"
def predict(input_path,output_path,model_path=MODEL):
    if not Path(model_path).exists(): raise FileNotFoundError("Model missing. Run `python -m src.train` first.")
    frame=pd.read_csv(input_path); validate_frame(frame); model=joblib.load(model_path); result=frame.copy(); p=model.predict_proba(frame[FEATURES])[:,1]
    result["return_probability"]=p.round(4); result["risk_band"]=pd.cut(p,[-.001,.20,.50,1.001],labels=["LOW","MEDIUM","HIGH"]).astype(str)
    Path(output_path).parent.mkdir(parents=True,exist_ok=True); result.to_csv(output_path,index=False); return result
def main():
    parser=argparse.ArgumentParser(description="Predict e-commerce order return risk."); parser.add_argument("--input",type=Path,required=True); parser.add_argument("--output",type=Path,required=True); args=parser.parse_args(); scored=predict(args.input,args.output)
    print(f"Scored {len(scored)} orders -> {args.output}"); print(scored[["return_probability","risk_band"]].head().to_string(index=False))
if __name__=="__main__": main()
