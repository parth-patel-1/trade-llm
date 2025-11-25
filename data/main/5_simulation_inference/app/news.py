
from __future__ import annotations
import pandas as pd
from datetime import datetime

def summaries_between(df_news: pd.DataFrame, col: str, start: datetime, end: datetime) -> list[str]:
    try:
        win = df_news[(df_news[col] >= start) & (df_news[col] <= end)]
    except Exception:
        return ["No new news found"]
    if win.empty:
        return ["No new news found"]
    colname = "Article_summary" if "Article_summary" in df_news.columns else df_news.columns[-1]
    return win[colname].astype(str).tolist()
