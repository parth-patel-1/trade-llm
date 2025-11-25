from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any, List, Literal, cast

import pandas as pd

from .models import PositionState, TradePlan, SummaryBankNifty, DecisionOutput, Summary
from .llm import LLMClient
from .prompts import (
    USER_MORNING,
    USER_DECIDE_TRADE,
    USER_INTRAHOUR_UPDATE,
    USER_INTRAHOUR_UPDATE_2,
    USER_CLOSING,
    SYSTEM_EXPERT,
    SYSTEM_TRADE_JSON,
)
from .utils import hour_passed, hourly_ohlc_dict
from .simulator import simulate_trade_from_signal, slice_intraday
from .news import summaries_between
from .writer import to_excel_safely
from .checkpoint import CheckpointManager


class Engine:
    """
    Engine variant that:
    - Replays the day using market data bundle (same structure as simulator engine)
    - Uses existing Excel logs (expert_log, trade_log, summary_log, stats_log) as labels
    - Builds a finetuning dataset (Excel) with:
        * Summary (morning) outputs
        * DecisionOutput (summary_banknifty + trade) outputs
        * TradePlan outputs (e.g. closing decisions)
    - Keeps ALL labeled trades and conversations as-is (including stoploss cases).
    """

    def __init__(
        self,
        *,
        llm: LLMClient,  # not used in this dataset-building variant, but kept for API symmetry
        logger,
        bundle,
        out_dir: Path,
        checkpoint: CheckpointManager,
        log_dir: Path,
        finetune_excel_path: Path,
    ):
        self.llm = llm
        self.log = logger
        self.bundle = bundle
        self.out_dir = Path(out_dir)
        self.ckpt = checkpoint
        self.log_dir = Path(log_dir)
        self.finetune_excel_path = Path(finetune_excel_path)

        # ---------- Load label logs from log_dir ----------
        expert_path = self.log_dir / "expert_log.xlsx"
        trade_path = self.log_dir / "trade_log.xlsx"
        stats_path = self.log_dir / "stats_log.xlsx"
        summary_path = self.log_dir / "summary_log.xlsx"

        self.label_expert_df = pd.read_excel(expert_path)
        self.label_trade_df = pd.read_excel(trade_path)
        self.label_stats_df = pd.read_excel(stats_path)
        self.label_summary_df = pd.read_excel(summary_path)

        # Ensure datetime parsing
        for df in (self.label_expert_df, self.label_trade_df, self.label_stats_df, self.label_summary_df):
            if "datetime" in df.columns:
                df["datetime"] = pd.to_datetime(df["datetime"])

        for col in ("entry_time", "exit_time"):
            if col in self.label_stats_df.columns:
                self.label_stats_df[col] = pd.to_datetime(self.label_stats_df[col])

        # ---------- Finetuning dataset accumulator ----------
        self.dataset = pd.DataFrame(
            columns=["timestamp", "identifier", "system_prompt", "user", "assistant", "response_format"]
        )

        # ---------- Restore from checkpoint ----------
        (
            self.last_timestamp_processed,
            self.state,
            self.current_plan,
            self.last_close_plan,
            self.memory_str,
            loaded_logs,
        ) = self.ckpt.load()

        def _seed(df: pd.DataFrame) -> List[Dict[str, Any]]:
            return cast(
                List[Dict[str, Any]],
                df.to_dict(orient="records") if not df.empty else [],
            )

        self.trade_log = _seed(loaded_logs["trade"])
        self.stats_log = _seed(loaded_logs["stats"])
        self.expert_log = _seed(loaded_logs["expert"])
        self.summary_log = _seed(loaded_logs["summary"])

        # Rolling context
        self.last_summary_bn: Optional[SummaryBankNifty] = None
        self.last_sentiment: Optional[str] = None
        self.morning_summary_full: Optional[Summary] = None
        self.last_slice_start: Optional[datetime] = None

    # ------------------------------------------------------------------
    # Utilities for saving, market data extraction, and forced exits
    # ------------------------------------------------------------------

    def _flush_to_excels(self):
        """Write human-friendly Excel snapshots at the very end of run()."""
        to_excel_safely(pd.DataFrame(self.stats_log), self.out_dir / "stats_log.xlsx")
        to_excel_safely(pd.DataFrame(self.trade_log), self.out_dir / "trade_log.xlsx")
        to_excel_safely(pd.DataFrame(self.expert_log), self.out_dir / "expert_log.xlsx")
        to_excel_safely(pd.DataFrame(self.summary_log), self.out_dir / "summary_log.xlsx")

    def _save_checkpoint_now(self, ts: datetime):
        """Persist all critical state + logs after processing timestamp ts."""
        self.ckpt.save(
            last_ts=ts,
            state=self.state,
            current_plan=self.current_plan,
            last_close_plan=self.last_close_plan,
            memory_str=self.memory_str,
            trade_log=self.trade_log,
            stats_log=self.stats_log,
            expert_log=self.expert_log,
            summary_log=self.summary_log,
        )
        self.last_timestamp_processed = ts

    def _sentiment_for(self, day: datetime):
        df = self.bundle.df_sentiment
        row = df[df["predicted_for"].dt.date == day.date()]
        if row.empty:
            return ("neutral", "No sentiment row found")
        return (
            row.iloc[0]["proposed_sentiment"],
            row.iloc[0].get("reasoning", ""),
        )

    def _expert_text(self, day: datetime) -> str:
        df = self.bundle.df_transcript
        date_cols = [c for c in df.columns if c.lower().startswith("prediction_for")]
        dt_col = date_cols[0] if date_cols else "Prediction_for_date"
        row = df[df[dt_col].dt.date == day.date()]
        if row.empty:
            return "No expert analysis is available; use technicals."
        return row.iloc[0]["Transcript"]

    def _day_ohlc(self, df: pd.DataFrame, dt_col: str, day: datetime):
        d = df[df[dt_col].dt.date == day.date()]
        if d.empty:
            raise ValueError(f"No data for {day.date()}")
        o = float(d.iloc[0]["open"])
        h = float(d["high"].max())
        l = float(d["low"].min())
        c = float(d.iloc[-1]["close"])
        return {"open": o, "high": h, "low": l, "close": c}

    def _nifty_prev(self, day: datetime):
        ohlc = self._day_ohlc(self.bundle.df_nifty_daily, "datetime", day)
        row = self.bundle.df_nifty_daily[
            self.bundle.df_nifty_daily["datetime"].dt.date == day.date()
        ].iloc[0]
        return {
            "ohlc": ohlc,
            "ind": {
                "RSI": round(float(row["RSI"]), 2),
                "MACD_Line": round(float(row["MACD_Line"]), 2),
                "MACD_Signal": round(float(row["Signal_Line"]), 2),
            },
        }

    def _bn_prev(self, ts_prev: datetime):
        ohlc = self._day_ohlc(self.bundle.df_bn_hourly, "datetime", ts_prev)
        row = self.bundle.df_bn_hourly[
            self.bundle.df_bn_hourly["datetime"] == ts_prev
        ].iloc[0]
        return {
            "ohlc": ohlc,
            "ind": {
                "RSI": round(float(row["RSI"]), 2),
                "MACD_Line": round(float(row["MACD_Line"]), 2),
                "MACD_Signal": round(float(row["Signal_Line"]), 2),
            },
        }

    def _force_flatten_position(
        self,
        ts: datetime,
        reason: Literal["target", "stoploss", "Exited at market price", "market close"],
    ):
        """
        Exit any open position at the close of timestamp ts.
        This logs realized stats, updates memory_str, and resets self.state.
        """
        close_px = float(
            self.bundle.df_bn_1m[
                self.bundle.df_bn_1m["datetime"] == ts
            ]["close"].values[0]
        )

        pnl_pct_val = None
        if self.state.entered and self.state.entry_price is not None:
            raw = (close_px - self.state.entry_price) / self.state.entry_price
            if self.state.side == "short":
                raw = -raw
            pnl_pct_val = round(raw * 100.0, 4)

        exited_state = PositionState(
            entered=True,
            entry_time=self.state.entry_time,
            entry_price=self.state.entry_price,
            side=self.state.side,
            exited=True,
            exit_time=ts,
            exit_price=close_px,
            exit_reason=reason,
            pnl_pct=pnl_pct_val,
            open_position=False,
            unrealized_pct=None,
        )

        self.stats_log.append({**exited_state.model_dump(), "datetime": ts})

        if exited_state.side is not None:
            self.memory_str = (
                "{"
                f"\"side\": \"{exited_state.side}\", "
                f"\"entry_price\": {exited_state.entry_price}, "
                f"\"exit_price\": {exited_state.exit_price}, "
                f"\"pnl_pct\": {exited_state.pnl_pct}, "
                f"\"exit_reason\": \"{exited_state.exit_reason}\""
                "}"
            )
        else:
            self.memory_str = "No trade completed"

        self.state = PositionState()

    # ------------------------------------------------------------------
    # Helpers for label lookup
    # ------------------------------------------------------------------

    def _get_summary_for_date_json(self, ts: datetime) -> Optional[str]:
        """
        Return JSON string matching Summary for given date from label_expert_df.
        """
        date_str = str(ts.date())
        df = self.label_expert_df[self.label_expert_df["predicted_for"] == date_str]
        if df.empty:
            return None
        cols = [
            "major_concern_nifty50",
            "trade_reasoning_nifty50",
            "trade_strategy_nifty50",
            "major_concern_banknifty",
            "trade_reasoning_banknifty",
            "trade_strategy_banknifty",
        ]
        return df[cols].to_json(orient="records")[1:-1]

    def _trade_row_for_ts(self, ts: datetime) -> Optional[pd.Series]:
        """
        Return a trade row for ts (first match if multiple).
        """
        df = self.label_trade_df[self.label_trade_df["datetime"] == ts]
        if df.empty:
            return None
        return df.iloc[0]

    def _trade_json_for_ts(self, ts: datetime) -> Optional[str]:
        row = self._trade_row_for_ts(ts)
        if row is None:
            return None
        cols = ["status", "brief_reason", "type", "entry_at", "target", "stoploss"]
        return pd.DataFrame([row[cols]]).to_json(orient="records")[1:-1]

    def _decision_json_for_ts(self, ts: datetime) -> Optional[str]:
        trade_json = self._trade_json_for_ts(ts)
        if trade_json is None:
            return None
        df_sum = self.label_summary_df[self.label_summary_df["datetime"] == ts]
        if df_sum.empty:
            return None
        cols = ["major_concern", "sentiment", "reasoning", "trade_strategy", "news_summary"]
        summary_json = df_sum[cols].to_json(orient="records")[1:-1]
        return f'{{"trade":{trade_json}, "summary_banknifty":{summary_json}}}'

    # ------------------------------------------------------------------
    # Main replay / inference loop with resume + carry-forward
    # ------------------------------------------------------------------
    def run(self, start_ts: datetime, end_ts: datetime):
        hourly_ts = self.bundle.df_bn_hourly["datetime"]
        timeline = (
            hourly_ts[(hourly_ts >= start_ts) & (hourly_ts <= end_ts)]
            .sort_values()
            .tolist()
        )

        if len(timeline) < 2:
            raise ValueError("Not enough hourly timestamps in range")

        if self.last_timestamp_processed is not None:
            timeline = [t for t in timeline if t > self.last_timestamp_processed]

        if self.last_slice_start is None:
            if self.last_timestamp_processed is not None:
                self.last_slice_start = self.last_timestamp_processed
            elif timeline:
                self.last_slice_start = timeline[0]

        post_must_flatten = False

        for i, ts in enumerate(timeline):
            self.log.info(f"[Engine] Tick {i}: {ts}")
            print(ts)

            # ----------------------------------------------------------
            # 09:15 block (morning prep and first plan of the session)
            # ----------------------------------------------------------
            if ts.time().hour == 9 and ts.time().minute == 15:
                prev_ts = ts
                if i > 0:
                    prev_ts = timeline[i - 1]
                elif self.last_timestamp_processed is not None:
                    prev_ts = self.last_timestamp_processed

                bn_prev = self._bn_prev(prev_ts)
                nf_prev = self._nifty_prev(prev_ts)
                sentiment, sent_reason = self._sentiment_for(ts)
                expert_text = self._expert_text(ts)

                user_morning = USER_MORNING.format(
                    nifty_ohlc=nf_prev["ohlc"],
                    nifty_ind=nf_prev["ind"],
                    bn_ohlc=bn_prev["ohlc"],
                    bn_ind=bn_prev["ind"],
                    sentiment=sentiment,
                    sentiment_reason=sent_reason,
                    expert=expert_text,
                )

                summary_json = self._get_summary_for_date_json(ts)
                if summary_json is not None:
                    morning_summary = Summary.model_validate(json.loads(summary_json))
                    new_row = {
                        "timestamp": ts,
                        "identifier": "day_start_with_sentiment_and_expert",
                        "system_prompt": SYSTEM_EXPERT,
                        "user": user_morning,
                        "assistant": summary_json,
                        "response_format": Summary.model_json_schema(),
                    }
                    self.dataset.loc[len(self.dataset)] = new_row

                    self.expert_log.append(
                        {**morning_summary.model_dump(), "predicted_for": ts.date()}
                    )
                    self.morning_summary_full = morning_summary
                else:
                    self.morning_summary_full = None

                # Morning trade decision prompt context (same priority as raw engine)
                if self.last_close_plan is not None:
                    opening_trade_context = self.last_close_plan.model_dump()
                elif self.current_plan is not None:
                    opening_trade_context = self.current_plan.model_dump()
                else:
                    opening_trade_context = {
                        "status": "No trade",
                        "brief_reason": "init",
                        "type": "none",
                        "entry_at": 0,
                        "target": 0,
                        "stoploss": 0,
                    }

                major_concern_bn = (
                    self.morning_summary_full.major_concern_banknifty
                    if self.morning_summary_full
                    else ""
                )
                strategy_bn = (
                    self.morning_summary_full.trade_strategy_banknifty
                    if self.morning_summary_full
                    else ""
                )
                reason_bn = (
                    self.morning_summary_full.trade_reasoning_banknifty
                    if self.morning_summary_full
                    else ""
                )

                user_decide = USER_DECIDE_TRADE.format(
                    major_concern=major_concern_bn,
                    sentiment=sentiment,
                    strategy=strategy_bn,
                    reason=reason_bn,
                    bn_ohlc=bn_prev["ohlc"],
                    bn_ind=bn_prev["ind"],
                    trade=opening_trade_context,
                    position=self.state.to_compact(ts),
                    memory=self.memory_str,
                )

                # Trade label at 09:15 for dataset (if a trade row exists)
                trade_json = self._trade_json_for_ts(ts)
                first_plan: Optional[TradePlan] = None
                if trade_json is not None:
                    first_plan = TradePlan.model_validate(json.loads(trade_json))
                    new_row = {
                        "timestamp": ts,
                        "identifier": "day_start_trade",
                        "system_prompt": SYSTEM_EXPERT + "\n" + SYSTEM_TRADE_JSON,
                        "user": user_decide,
                        "assistant": trade_json,
                        "response_format": TradePlan.model_json_schema(),
                    }
                    self.dataset.loc[len(self.dataset)] = new_row
                    self.current_plan = first_plan

                # Match raw engine: flatten based on *previous* current_plan, then commit first_plan
                post_must_flatten = False
                if self.state.open_position and self.current_plan is not None:
                    if self.current_plan.status == "No trade":
                        post_must_flatten = True
                    elif (
                        self.current_plan.status == "Trade"
                        and self.current_plan.type != self.state.side
                    ):
                        post_must_flatten = True
                        side_change = True

                    if post_must_flatten:
                        self._force_flatten_position(ts, reason="Exited at market price")
                        self.last_slice_start = ts
                        if side_change:
                            post_must_flatten = False
                # Commit morning plan into engine + trade_log (if we had a label)
                if first_plan is not None:
                    self.current_plan = first_plan
                    self.trade_log.append({**first_plan.model_dump(), "datetime": ts})

                self.last_sentiment = sentiment
                self.last_slice_start = ts
                self._save_checkpoint_now(ts)

            # ----------------------------------------------------------
            # 10:15 block (first intraday decision after open)
            # ----------------------------------------------------------
            elif ts.time().hour == 10 and ts.time().minute == 15:

                if self.last_slice_start and self.current_plan and not post_must_flatten:
                    intraday = slice_intraday(self.bundle.df_bn_1m, self.last_slice_start, ts)
                    if not intraday.empty:
                        new_state = simulate_trade_from_signal(
                            df=intraday,
                            trade=self.current_plan,
                            dt_col="datetime",
                            state=self.state,
                            lookback_minutes=60,
                        )
                        if self.state.model_dump() != new_state.model_dump():
                            self.stats_log.append({**new_state.model_dump(), "datetime": ts})
                        if new_state.exited and not new_state.open_position:
                            if new_state.side is not None:
                                self.memory_str = (
                                    "{"
                                    f"\"side\": \"{new_state.side}\", "
                                    f"\"entry_price\": {new_state.entry_price}, "
                                    f"\"exit_price\": {new_state.exit_price}, "
                                    f"\"pnl_pct\": {new_state.pnl_pct}, "
                                    f"\"exit_reason\": \"{new_state.exit_reason}\""
                                    "}"
                                )
                            else:
                                self.memory_str = "No trade completed"
                            self.state = PositionState()
                            self.last_slice_start = ts
                        else:
                            self.state = new_state

                self.last_slice_start = ts

                news_last_hour = summaries_between(
                    self.bundle.df_news, "datetime_ist", ts - timedelta(hours=1), ts
                )
                hourly_dict = hourly_ohlc_dict(self.bundle.df_bn_hourly, "datetime", ts)
                prev_ts_for_ind = timeline[i - 1] if i > 0 else ts
                bn_now = self._bn_prev(prev_ts_for_ind)

                user_update = USER_INTRAHOUR_UPDATE.format(
                    news=news_last_hour,
                    hourly_ohlc=hourly_dict,
                    bn_ind=bn_now["ind"],
                    trade=self.current_plan.model_dump() if self.current_plan else {},
                    position=self.state.to_compact(ts),
                    hours_since_open=hour_passed(ts),
                    major_concern=self.morning_summary_full.major_concern_banknifty
                    if self.morning_summary_full
                    else "",
                    sentiment=self.last_sentiment if self.last_sentiment else "",
                    strategy=self.morning_summary_full.trade_strategy_banknifty
                    if self.morning_summary_full
                    else "",
                    reason=self.morning_summary_full.trade_reasoning_banknifty
                    if self.morning_summary_full
                    else "",
                    memory=self.memory_str,
                )

                decision_json = self._decision_json_for_ts(ts)
                if decision_json is not None:
                    decision = DecisionOutput.model_validate(json.loads(decision_json))
                    new_row = {
                        "timestamp": ts,
                        "identifier": "trade_at_10:15",
                        "system_prompt": SYSTEM_EXPERT + "\n" + SYSTEM_TRADE_JSON,
                        "user": user_update,
                        "assistant": decision_json,
                        "response_format": DecisionOutput.model_json_schema(),
                    }
                    self.dataset.loc[len(self.dataset)] = new_row

                    new_plan = decision.trade
                    self.last_summary_bn = decision.summary_banknifty

                    post_must_flatten = False
                    if self.state.open_position:
                        if new_plan.status == "No trade":
                            post_must_flatten = True
                        elif new_plan.status == "Trade" and new_plan.type != self.state.side:
                            post_must_flatten = True
                            side_change = True

                    if post_must_flatten:
                        self._force_flatten_position(ts, reason="Exited at market price")
                        self.last_slice_start = ts
                        if side_change:
                            post_must_flatten = False

                    self.current_plan = new_plan
                    self.trade_log.append({**new_plan.model_dump(), "datetime": ts})
                    self.summary_log.append(
                        {**decision.summary_banknifty.model_dump(), "datetime": ts}
                    )

                self._save_checkpoint_now(ts)

            # ----------------------------------------------------------
            # Intraday updates for 11:15 .. 15:15
            # ----------------------------------------------------------
            elif i != 0:

                if self.last_slice_start and self.current_plan and not post_must_flatten:
                    intraday = slice_intraday(self.bundle.df_bn_1m, self.last_slice_start, ts)
                    if not intraday.empty:
                        new_state = simulate_trade_from_signal(
                            df=intraday,
                            trade=self.current_plan,
                            dt_col="datetime",
                            state=self.state,
                            lookback_minutes=60,
                        )
                        if self.state.model_dump() != new_state.model_dump():
                            self.stats_log.append({**new_state.model_dump(), "datetime": ts})
                        if new_state.exited and not new_state.open_position:
                            if new_state.side is not None:
                                self.memory_str = (
                                    "{"
                                    f"\"side\": \"{new_state.side}\", "
                                    f"\"entry_price\": {new_state.entry_price}, "
                                    f"\"exit_price\": {new_state.exit_price}, "
                                    f"\"pnl_pct\": {new_state.pnl_pct}, "
                                    f"\"exit_reason\": \"{new_state.exit_reason}\""
                                    "}"
                                )
                            else:
                                self.memory_str = "No trade completed"
                            self.state = PositionState()
                            self.last_slice_start = ts
                        else:
                            self.state = new_state
                self.last_slice_start = ts

                news_last_hour = summaries_between(
                    self.bundle.df_news, "datetime_ist", ts - timedelta(hours=1), ts
                )
                hourly_dict = hourly_ohlc_dict(self.bundle.df_bn_hourly, "datetime", ts)
                prev_ts_for_ind = timeline[i - 1] if i > 0 else ts
                bn_now = self._bn_prev(prev_ts_for_ind)

                user_update2 = USER_INTRAHOUR_UPDATE_2.format(
                    news=news_last_hour,
                    news_summary=self.last_summary_bn.news_summary if self.last_summary_bn else "",
                    hourly_ohlc=hourly_dict,
                    bn_ind=bn_now["ind"],
                    trade=self.current_plan.model_dump() if self.current_plan else {},
                    position=self.state.to_compact(ts),
                    hours_since_open=hour_passed(ts),
                    major_concern=self.last_summary_bn.major_concern if self.last_summary_bn else "",
                    sentiment=self.last_summary_bn.sentiment if self.last_summary_bn else "",
                    strategy=self.last_summary_bn.trade_strategy if self.last_summary_bn else "",
                    reason=self.last_summary_bn.reasoning if self.last_summary_bn else "",
                    memory=self.memory_str,
                )

                decision_json = self._decision_json_for_ts(ts)
                if decision_json is not None:
                    decision = DecisionOutput.model_validate(json.loads(decision_json))
                    new_row = {
                        "timestamp": ts,
                        "identifier": "trade_loop_!10:15",
                        "system_prompt": SYSTEM_EXPERT + "\n" + SYSTEM_TRADE_JSON,
                        "user": user_update2,
                        "assistant": decision_json,
                        "response_format": DecisionOutput.model_json_schema(),
                    }
                    self.dataset.loc[len(self.dataset)] = new_row

                    new_plan = decision.trade
                    self.last_summary_bn = decision.summary_banknifty

                    post_must_flatten = False
                    if self.state.open_position:
                        if new_plan.status == "No trade":
                            post_must_flatten = True
                        elif new_plan.status == "Trade" and new_plan.type != self.state.side:
                            post_must_flatten = True
                            side_change = True

                    if post_must_flatten:
                        self._force_flatten_position(ts, reason="Exited at market price")
                        self.last_slice_start = ts
                        if side_change:
                            post_must_flatten = False

                    self.current_plan = new_plan
                    self.trade_log.append({**new_plan.model_dump(), "datetime": ts})
                    self.summary_log.append(
                        {**decision.summary_banknifty.model_dump(), "datetime": ts}
                    )

                self._save_checkpoint_now(ts)

                # ---------------------- 15:15 block ----------------------
                if ts.time().hour == 15 and ts.time().minute == 15:
                    print(ts + timedelta(minutes=14))

                    if self.last_slice_start and self.current_plan and not post_must_flatten:
                        intraday = slice_intraday(
                            self.bundle.df_bn_1m, self.last_slice_start, ts + timedelta(minutes=14)
                        )
                        if not intraday.empty:
                            new_state = simulate_trade_from_signal(
                                df=intraday,
                                trade=self.current_plan,
                                dt_col="datetime",
                                state=self.state,
                                lookback_minutes=14,
                            )
                            if self.state.model_dump() != new_state.model_dump():
                                self.stats_log.append(
                                    {
                                        **new_state.model_dump(),
                                        "datetime": ts + timedelta(minutes=14),
                                    }
                                )
                            if new_state.exited and not new_state.open_position:
                                if new_state.side is not None:
                                    self.memory_str = (
                                        "{"
                                        f"\"side\": \"{new_state.side}\", "
                                        f"\"entry_price\": {new_state.entry_price}, "
                                        f"\"exit_price\": {new_state.exit_price}, "
                                        f"\"pnl_pct\": {new_state.pnl_pct}, "
                                        f"\"exit_reason\": \"{new_state.exit_reason}\""
                                        "}"
                                    )
                                else:
                                    self.memory_str = "No trade completed"
                                self.state = PositionState()
                                self.last_slice_start = ts + timedelta(minutes=14)
                            else:
                                self.state = new_state

                    self.last_slice_start = ts + timedelta(minutes=14)

                    news_last_15m = summaries_between(
                        self.bundle.df_news,
                        "datetime_ist",
                        ts,
                        ts + timedelta(minutes=14),
                    )
                    hourly_dict = hourly_ohlc_dict(
                        self.bundle.df_bn_hourly, "datetime", ts + timedelta(minutes=15)
                    )
                    prev_ts_for_ind = timeline[i] if i > 0 else ts
                    bn_prev_for_ind = self._bn_prev(prev_ts_for_ind)

                    user_close = USER_CLOSING.format(
                        news=news_last_15m,
                        news_summary=self.last_summary_bn.news_summary
                        if self.last_summary_bn
                        else "",
                        hourly_ohlc=hourly_dict,
                        bn_ind=bn_prev_for_ind["ind"],
                        trade=self.current_plan.model_dump() if self.current_plan else {},
                        position=self.state.to_compact(ts),
                        major_concern=self.last_summary_bn.major_concern
                        if self.last_summary_bn
                        else "",
                        sentiment=self.last_summary_bn.sentiment
                        if self.last_summary_bn
                        else "",
                        strategy=self.last_summary_bn.trade_strategy
                        if self.last_summary_bn
                        else "",
                        reason=self.last_summary_bn.reasoning
                        if self.last_summary_bn
                        else "",
                        memory=self.memory_str,
                    )

                    close_ts = ts + timedelta(minutes=14)
                    close_trade_json = self._trade_json_for_ts(close_ts)
                    if close_trade_json is not None:
                        close_plan = TradePlan.model_validate(json.loads(close_trade_json))
                        new_row = {
                            "timestamp": close_ts,
                            "identifier": "trade_loop_at_3:29",
                            "system_prompt": SYSTEM_EXPERT + "\n" + SYSTEM_TRADE_JSON,
                            "user": user_close,
                            "assistant": close_trade_json,
                            "response_format": TradePlan.model_json_schema(),
                        }
                        self.dataset.loc[len(self.dataset)] = new_row

                        last_1_min = ts + timedelta(minutes=14)
                        intraday_data = slice_intraday(
                            self.bundle.df_bn_1m,
                            last_1_min,
                            ts + timedelta(minutes=15),
                        )

                        post_must_flatten = False
                        if self.state.open_position:
                            if close_plan.status == "No trade":
                                post_must_flatten = True
                            elif (
                                close_plan.status == "Trade"
                                and close_plan.type != self.state.side
                            ):
                                post_must_flatten = True
                                side_change=True

                        if post_must_flatten:
                            self._force_flatten_position(close_ts, reason="market close")
                            self.last_slice_start = ts
                            if side_change:
                                post_must_flatten = False


                        if not intraday_data.empty and not post_must_flatten:
                            new_state = simulate_trade_from_signal(
                                df=intraday_data,
                                trade=close_plan,
                                dt_col="datetime",
                                state=self.state,
                                lookback_minutes=1,
                            )

                            if self.state.model_dump() != new_state.model_dump():
                                self.stats_log.append(
                                    {
                                        **new_state.model_dump(),
                                        "datetime": ts + timedelta(minutes=14),
                                    }
                                )

                            if new_state.exited and not new_state.open_position:
                                if new_state.side is not None:
                                    self.memory_str = (
                                        "{"
                                        f"\"side\": \"{new_state.side}\", "
                                        f"\"entry_price\": {new_state.entry_price}, "
                                        f"\"exit_price\": {new_state.exit_price}, "
                                        f"\"pnl_pct\": {new_state.pnl_pct}, "
                                        f"\"exit_reason\": \"{new_state.exit_reason}\""
                                        "}"
                                    )
                                else:
                                    self.memory_str = "No trade completed"
                                self.state = PositionState()
                                self.last_slice_start = ts + timedelta(minutes=15)
                            else:
                                self.state = new_state

                        self.current_plan = close_plan
                        self.last_close_plan = close_plan
                        self.trade_log.append(
                            {**close_plan.model_dump(), "datetime": close_ts}
                        )
                        self._save_checkpoint_now(close_ts)

        # After loop completes, dump logs
        self._flush_to_excels()

        # Save finetuning dataset WITHOUT any filtering (keep stoploss etc.)
        self.finetune_excel_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataset.to_excel(self.finetune_excel_path, index=False)
