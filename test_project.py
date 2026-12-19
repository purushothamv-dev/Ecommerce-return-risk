import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from src.data import FEATURES,TARGET,generate_dataset,validate_frame
from src.train import build_pipeline,evaluate
def test_generation_is_repeatable_and_binary():
    pd.testing.assert_frame_equal(generate_dataset(400,9),generate_dataset(400,9)); assert set(generate_dataset(400)[TARGET].unique())=={0,1}
def test_validation_rejects_missing_feature():
    frame=generate_dataset(300).drop(columns=[FEATURES[0]])
    with pytest.raises(ValueError,match="Missing required columns"): validate_frame(frame,True)
def test_pipeline_returns_probabilities():
    frame=generate_dataset(500); model=build_pipeline(LogisticRegression(max_iter=1000)); model.fit(frame[FEATURES],frame[TARGET]); p=model.predict_proba(frame[FEATURES].head(10))[:,1]
    assert len(p)==10 and ((p>=0)&(p<=1)).all()
def test_metrics_include_minority_class_scores():
    result=evaluate([0,0,1,1],[.1,.2,.7,.8]); assert result["recall"]==1 and result["true_positives"]==2 and 0<=result["average_precision"]<=1
