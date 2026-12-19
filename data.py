import numpy as np
import pandas as pd
FEATURES=["item_price","discount_pct","delivery_days_est","category_encoded","size_mismatch_flag","gift_purchase","prior_orders","prior_returns","customer_tenure_months","payment_type_encoded"]
TARGET="return_within_30d"
def generate_dataset(n_rows=5000,seed=13013):
    if n_rows<200: raise ValueError("n_rows must be at least 200")
    r=np.random.default_rng(seed); price=r.lognormal(3.5,.8,n_rows).clip(5,1200); discount=r.beta(1.8,5,n_rows)*70
    delivery=r.integers(1,11,n_rows); category=r.integers(0,6,n_rows); size=r.binomial(1,.19,n_rows); gift=r.binomial(1,.14,n_rows)
    orders=r.poisson(8,n_rows).clip(0,80); rate=r.beta(1.7,8,n_rows); returns=r.binomial(orders,rate)
    tenure=r.gamma(2.2,11,n_rows).clip(0,120); payment=r.integers(0,4,n_rows)
    z=-2.25+.0011*(price-80)+.012*(discount-15)+.105*(delivery-3)+.72*size+.16*(category==2)+.12*(category==4)-.012*tenure+.045*returns-.008*orders+.12*(payment==3)-.18*gift
    prob=1/(1+np.exp(-z)); y=r.binomial(1,prob)
    return pd.DataFrame(dict(item_price=price,discount_pct=discount,delivery_days_est=delivery,category_encoded=category,size_mismatch_flag=size,gift_purchase=gift,prior_orders=orders,prior_returns=returns,customer_tenure_months=tenure,payment_type_encoded=payment,return_within_30d=y)).round(3)
def validate_frame(df,require_target=False):
    required=FEATURES+([TARGET] if require_target else []); missing=sorted(set(required)-set(df.columns))
    if missing: raise ValueError("Missing required columns: "+", ".join(missing))
    if df[required].isnull().any().any(): raise ValueError("Input contains missing values")
    if require_target and not set(df[TARGET].unique()).issubset({0,1}): raise ValueError("Target must contain only 0 and 1")
