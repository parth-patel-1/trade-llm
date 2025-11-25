
from __future__ import annotations
import pandas as pd
from datasets import Dataset

def load_dataset_from_excel(path: str, system_col: str, user_col: str, assistant_col: str) -> Dataset:
    df = pd.read_excel(path)
    recs = df[[system_col, user_col, assistant_col]].astype(str).to_dict(orient="records")
    data = {
        "system": [r[system_col] for r in recs],
        "user": [r[user_col] for r in recs],
        "assistant": [r[assistant_col] for r in recs],
    }
    ds = Dataset.from_dict(data)
    return ds
