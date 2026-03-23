"""
ログの初期化（コンソール + 任意でファイル）

main から setup_logging() を呼び出して利用する。
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logging(
    log_file: str | None = None,
    *,
    level: int = logging.INFO,
    log_format: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    date_format: str = "%Y-%m-%d %H:%M:%S",
) -> logging.Logger:
    """
    ルートロガーにハンドラを付与する。既存ハンドラはクリアする。

    Args:
        log_file: 指定時は UTF-8 の FileHandler も追加する。None/空ならファイル出力なし。
        level: ログレベル
        log_format: メッセージフォーマット
        date_format: 日時フォーマット

    Returns:
        アプリ用ロガー（名前 yt_transcriber）
    """
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)

    formatter = logging.Formatter(log_format, datefmt=date_format)

    stderr = logging.StreamHandler(sys.stderr)
    stderr.setLevel(level)
    stderr.setFormatter(formatter)
    root.addHandler(stderr)

    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(formatter)
        root.addHandler(fh)

    return logging.getLogger("yt_transcriber")
