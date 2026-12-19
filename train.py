import json
from pathlib import Path
import numpy as np
import joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,average_precision_score,confusion_matrix,f1_score,fbeta_score,precision_score,recall_score,roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.data import FEATURES,TARGET,generate_dataset,validate_frame
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"data"/"ecommerce_orders.csv"; REPORTS=ROOT/"reports"
def build_pipeline(estimator):
    prep=ColumnTransformer([("numeric",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),FEATURES)])
    return Pipeline([("preprocessor",prep),("classifier",estimator)])
def evaluate(y,p,threshold=.5):
    p=np.asarray(p); y=np.asarray(y); pred=(p>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"accuracy":float(accuracy_score(y,pred)),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),"f2":float(fbeta_score(y,pred,beta=2,zero_division=0)),"roc_auc":float(roc_auc_score(y,p)),"average_precision":float(average_precision_score(y,p)),"true_negatives":int(tn),"false_positives":int(fp),"false_negatives":int(fn),"true_positives":int(tp)}
def main():
    if not DATA.exists(): DATA.parent.mkdir(parents=True,exist_ok=True); generate_dataset().to_csv(DATA,index=False)
    df=pd.read_csv(DATA); validate_frame(df,True); X,y=df[FEATURES],df[TARGET]
    xt,xv,yt,yv=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    models={"logistic_regression":build_pipeline(LogisticRegression(max_iter=1500,class_weight="balanced",random_state=42)),"random_forest":build_pipeline(RandomForestClassifier(n_estimators=300,min_samples_leaf=4,class_weight="balanced",random_state=42,n_jobs=-1))}
    fitted={}; rows=[]
    for name,m in models.items(): m.fit(xt,yt); prob=m.predict_proba(xv)[:,1]; rows.append({"model":name,**evaluate(yv,prob)}); fitted[name]=m
    comparison=pd.DataFrame(rows).sort_values("average_precision",ascending=False); best=str(comparison.iloc[0].model); model=fitted[best]; prob=model.predict_proba(xv)[:,1]; metrics=evaluate(yv,prob)
    REPORTS.mkdir(parents=True,exist_ok=True); comparison.to_csv(REPORTS/"model_comparison.csv",index=False)
    (REPORTS/"best_model_metrics.json").write_text(json.dumps({"selected_model":best,"metrics":metrics},indent=2))
    out=xv.copy(); out["actual_return_within_30d"]=yv.to_numpy(); out["return_probability"]=prob; out.to_csv(REPORTS/"test_predictions.csv",index=False)
    clf=model.named_steps["classifier"]; imp=clf.feature_importances_ if hasattr(clf,"feature_importances_") else abs(clf.coef_[0])
    pd.DataFrame({"feature":FEATURES,"importance":imp}).sort_values("importance",ascending=False).to_csv(REPORTS/"feature_importance.csv",index=False)
    joblib.dump(model,REPORTS/"ecommerce_return_model.joblib")
    print(f"Selected model: {best}"); print(f"Average precision: {metrics['average_precision']:.4f}"); print(f"Recall: {metrics['recall']:.4f} | F2: {metrics['f2']:.4f}"); print(f"Reports saved to {REPORTS}")
if __name__=="__main__": main()
