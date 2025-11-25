from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from .config import AppConfig, Paths, LLMConfig
from .engine import Engine
from .llm import LLMClient
from .checkpoint import CheckpointManager
from .dataio import load_data
from .logging_setup import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run trading engine and build finetuning Excel dataset from logs."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Folder containing input data files (BankNifty, Nifty, sentiment, news, etc.)",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        required=True,
        help="Folder containing expert_log.xlsx, trade_log.xlsx, stats_log.xlsx, summary_log.xlsx",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Folder to write updated logs / outputs (stats_log.xlsx, trade_log.xlsx, etc.)",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="Directory to store and resume checkpoints (default: <out-dir>/checkpoint)",
    )
    parser.add_argument(
        "--start",
        type=str,
        required=True,
        help="Start timestamp ISO format, e.g. 2024-01-01T09:15",
    )
    parser.add_argument(
        "--end",
        type=str,
        required=True,
        help="End timestamp ISO format, e.g. 2024-01-31T15:30",
    )
    parser.add_argument(
        "--finetune-xlsx",
        type=Path,
        required=True,
        help="Full path of the Excel file to export the finetuning dataset to",
    )
    return parser.parse_args()


def main():
    load_dotenv()
    args = parse_args()

    start_ts = datetime.fromisoformat(args.start)
    end_ts = datetime.fromisoformat(args.end)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dir = args.ckpt_dir or (out_dir / "checkpoint")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg = AppConfig(paths=Paths(args.data_dir, out_dir))
    logger = setup_logging(cfg.paths.out_dir / "trade_log.log")
    bundle = load_data(cfg.paths)

    llm_cfg = LLMConfig()
    llm = LLMClient(
        api_key=llm_cfg.api_key,
        model=llm_cfg.model,
        base_url=llm_cfg.base_url,
        temperature=llm_cfg.temperature,
        top_p=llm_cfg.top_p,
    )

    ckpt = CheckpointManager(ckpt_dir)

    engine = Engine(
        llm=llm,
        logger=logger,
        bundle=bundle,
        out_dir=cfg.paths.out_dir,
        checkpoint=ckpt,
        log_dir=args.log_dir,
        finetune_excel_path=args.finetune_xlsx,
    )

    engine.run(start_ts=start_ts, end_ts=end_ts)


if __name__ == "__main__":
    main()
