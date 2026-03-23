"""
YouTube動画を音声文字起こししてファイルに保存するスクリプト

必要なライブラリのインストール:
    pip install yt-dlp openai-whisper

使い方:
    python main.py [<YouTube URL> ...] [オプション]

例:
    python main.py "https://www.youtube.com/watch?v=xxxx"
    python main.py "https://www.youtube.com/watch?v=xxxx" --model large --language Japanese
    python main.py "https://www.youtube.com/watch?v=xxxx" --output result.txt --format txt
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import logging
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from logging_config import setup_logging

# 出力先をプロジェクト直下に固定する
BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
OUTPUT_DIR = BASE_DIR / "output"

# デフォルト設定（CLI で未指定の項目はここが使われる）
# -----------------------------------------------------------------------------
# model    --model に対応。取りうる値: tiny | base | small | medium | large
#          （大きいほど精度↑・処理時間・VRAM 使用量↑ smallがおすすめ）
# language --language に対応。Whisper に渡す言語名（例: Japanese, English）。
#          自動検出にしたい場合は "auto" または ""（空文字）を設定する。
# output   -o / --output に対応。文字起こし結果を保存するファイルパス（任意のパス可）
# format   --format に対応。取りうる値: txt | srt | vtt
# log_file --log-file に対応。ログの保存先パス。空文字 "" にするとファイル出力なし
#          （コンソールへのログはそのまま）
# -----------------------------------------------------------------------------
config: dict = {
    "model": "small",       # tiny | base | small | medium | large
    "language": "Japanese",  # 言語名 or "auto" / "" で自動検出
    # YouTube URL を複数指定する（ここが空なら CLI の url 引数を使う）
    # 例: ["https://www.youtube.com/watch?v=xxxx", "https://youtu.be/yyyy"]
    # "urls": [""],
    "output": str(OUTPUT_DIR / "result.txt"),  # output/ 配下
    "format": "txt",        # txt | srt | vtt
    # logs/ 配下。空文字 "" でファイルのみ無効
    "log_file": str(LOG_DIR / "yt-transcriber.log"),
}

logger = logging.getLogger("yt_transcriber")


def download_audio(url: str, output_dir: str) -> tuple[str, str]:
    """
    YouTubeから音声をダウンロードしてmp3ファイルパスを返す

    Args:
        url: YouTube動画のURL
        output_dir: 一時ファイルの保存先ディレクトリ

    Returns:
        (ダウンロードされたmp3ファイルのパス, YouTubeタイトル)
    """
    import yt_dlp  # type: ignore

    # 複数URL処理でも前回の mp3 が残らないように掃除
    for old in Path(output_dir).glob("*.mp3"):
        try:
            old.unlink()
        except OSError:
            pass

    # 出力ファイルのテンプレート（拡張子なし）
    output_template = os.path.join(output_dir, "%(title)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",         # 最高品質の音声を選択
        "outtmpl": output_template,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",    # mp3に変換
                "preferredquality": "192",  # 192kbps
            }
        ],
        "quiet": False,
        "no_warnings": False,
    }

    logger.info("[1/3] 音声をダウンロード中: %s", url)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = info.get("title", "audio")

    # ダウンロードされたmp3ファイルを検索
    for f in Path(output_dir).glob("*.mp3"):
        return str(f), str(title)

    raise FileNotFoundError("音声ファイルのダウンロードに失敗しました")


def transcribe_audio(
    audio_path: str,
    model_name: str = "base",
    language: str | None = None,
) -> dict:
    """
    Whisperで音声を文字起こしする

    Args:
        audio_path: 音声ファイルのパス
        model_name: Whisperモデル名 (tiny/base/small/medium/large)
        language: 言語コード (例: "Japanese", "English") Noneで自動検出

    Returns:
        Whisperの結果dict (text, segments, language を含む)
    """
    import whisper  # type: ignore

    logger.info("[2/3] Whisperモデル '%s' をロード中...", model_name)
    model = whisper.load_model(model_name)

    logger.info("[2/3] 文字起こし中: %s", audio_path)

    # transcribeオプション
    options: dict = {}
    if language:
        options["language"] = language  # 言語を明示指定（精度向上）

    result = model.transcribe(audio_path, **options)

    detected_lang = result.get("language", "不明")
    logger.info("      検出言語: %s", detected_lang)

    return result


def format_output(result: dict, fmt: str) -> str:
    """
    文字起こし結果を指定フォーマットに変換する

    Args:
        result: Whisperの結果dict
        fmt: 出力フォーマット ("txt" | "srt" | "vtt")

    Returns:
        フォーマット済みの文字列
    """
    if fmt == "txt":
        # プレーンテキスト: 全文をそのまま返す
        return result["text"].strip()

    elif fmt == "srt":
        # SRTフォーマット: タイムスタンプ付き字幕形式
        lines = []
        for i, seg in enumerate(result["segments"], start=1):
            start = _seconds_to_srt_time(seg["start"])
            end = _seconds_to_srt_time(seg["end"])
            text = seg["text"].strip()
            lines.append(f"{i}\n{start} --> {end}\n{text}\n")
        return "\n".join(lines)

    elif fmt == "vtt":
        # VTTフォーマット: Web字幕形式
        lines = ["WEBVTT\n"]
        for seg in result["segments"]:
            start = _seconds_to_vtt_time(seg["start"])
            end = _seconds_to_vtt_time(seg["end"])
            text = seg["text"].strip()
            lines.append(f"{start} --> {end}\n{text}\n")
        return "\n".join(lines)

    else:
        raise ValueError(f"未対応のフォーマット: {fmt}")


def _seconds_to_srt_time(seconds: float) -> str:
    """秒数をSRT形式のタイムスタンプ (HH:MM:SS,mmm) に変換"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _seconds_to_vtt_time(seconds: float) -> str:
    """秒数をVTT形式のタイムスタンプ (HH:MM:SS.mmm) に変換"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def save_output(content: str, output_path: str) -> None:
    """
    文字起こし結果をファイルに保存する

    Args:
        content: 保存するテキスト
        output_path: 保存先ファイルパス
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info("[3/3] 保存完了: %s", output_path)


def _make_safe_filename(s: str, *, max_len: int = 60) -> str:
    """ファイル名として使えるように無効文字を置換する。"""
    t = (s or "").strip()
    if not t:
        return ""
    # Windows/Unix 共通で無効になりやすい文字を置換
    t = re.sub(r'[\\/:*?"<>|]+', "_", t)
    t = re.sub(r"\s+", "_", t)
    return t[:max_len]


def _url_to_slug(url: str, *, max_len: int = 60) -> str:
    """URL からファイル名用の短い文字列を作る。タイトルが取れないときの代替。"""
    try:
        u = urlparse(url)
        qs = parse_qs(u.query)
        if "v" in qs and qs["v"]:
            return _make_safe_filename(qs["v"][0], max_len=max_len)
        tail = Path(u.path).name
        return _make_safe_filename(tail, max_len=max_len)
    except Exception:
        return hashlib.sha1(url.encode("utf-8")).hexdigest()[:max_len]


def _language_for_whisper(s: str | None) -> str | None:
    """config/CLI の言語文字列を Whisper 用に変換。auto / 空は自動検出。"""
    if s is None:
        return None
    t = s.strip()
    if not t or t.lower() == "auto":
        return None
    return t


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YouTubeの動画を文字起こししてファイルに保存する"
    )
    parser.add_argument(
        "url",
        nargs="*",
        help="YouTube動画のURL（複数可）。省略時は config['urls'] を使用",
    )
    parser.add_argument(
        "--model",
        default=config["model"],
        choices=["tiny", "base", "small", "medium", "large"],
        help=f"Whisperモデルサイズ (デフォルト: {config['model']})",
    )
    parser.add_argument(
        "--language",
        default=config["language"],
        help='言語 (例: Japanese, English)。auto または空で自動検出',
    )
    parser.add_argument(
        "-o",
        "--output",
        default=config["output"],
        help=f"出力ファイル名 (デフォルト: {config['output']})",
    )
    parser.add_argument(
        "--format",
        default=config["format"],
        choices=["txt", "srt", "vtt"],
        help=f"出力フォーマット (デフォルト: {config['format']})",
    )
    parser.add_argument(
        "--log-file",
        default=config["log_file"],
        help=f"ログファイルパス。空にするとファイル出力なし (デフォルト: {config['log_file']!r})",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="音声ファイルを削除せず残す",
    )

    args = parser.parse_args()

    # 出力ファイル名の「衝突防止」用タグ（実行ごとに一意にする）
    run_id = _dt.datetime.now().strftime("%Y%m%d_%H%M%S") + \
        "_" + uuid.uuid4().hex[:6]

    # ユーザーがファイル名だけを指定した場合でも、logs/ と output/ 配下に入れる
    if args.log_file:
        p = Path(args.log_file.strip())
        if p.name and not p.is_absolute() and p.parent == Path("."):
            args.log_file = str(LOG_DIR / p.name)

    if args.output:
        p = Path(args.output.strip())
        if p.name and not p.is_absolute() and p.parent == Path("."):
            args.output = str(OUTPUT_DIR / p.name)

    # デフォルト出力 `output/result.txt` を、--format に応じた拡張子へ調整する
    default_output_txt = str(OUTPUT_DIR / "result.txt")
    if args.output == default_output_txt and args.format != "txt":
        args.output = str(OUTPUT_DIR / f"result.{args.format}")

    log_path = (args.log_file or "").strip() or None
    setup_logging(log_file=log_path)

    language = _language_for_whisper(args.language)

    urls_to_process: list[str] = list(
        args.url) if args.url else list(config.get("urls", []))
    if not urls_to_process:
        parser.error("YouTube URL を指定してください（引数か config['urls']）。")

    def _output_path_for_url(base_output: str, url: str, title: str, idx: int) -> str:
        p = Path(base_output)
        ext = p.suffix or f".{args.format}"
        stem = p.stem

        safe_title = _make_safe_filename(title)
        if not safe_title:
            safe_title = _url_to_slug(url) or "video"

        url_hash = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
        filename = f"{stem}_{safe_title}_{url_hash}_{run_id}_{idx}{ext}"
        return str(p.with_name(filename))

    # 一時ディレクトリで音声ファイルを管理
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            total = len(urls_to_process)
            for i, url in enumerate(urls_to_process, start=1):
                logger.info("\n===== [%d/%d] %s =====", i, total, url)

                # Step1: 音声ダウンロード
                audio_path, title = download_audio(url, tmpdir)

                # --keep-audio が指定された場合はカレントディレクトリにコピー
                if args.keep_audio:
                    import shutil
                    dest = Path(audio_path).name
                    shutil.copy(audio_path, dest)
                    logger.info("      音声ファイルを保存: %s", dest)

                # Step2: 文字起こし
                result = transcribe_audio(
                    audio_path,
                    model_name=args.model,
                    language=language,
                )

                # Step3: フォーマット変換 & 保存
                content = format_output(result, args.format)
                output_path = _output_path_for_url(args.output, url, title, i)
                save_output(content, output_path)

                # プレビュー（先頭200文字）
                preview = content[:200] + ("..." if len(content) > 200 else "")
                logger.info(
                    "--- 文字起こしプレビュー (file: %s) ---\n%s\n----------------------------",
                    output_path,
                    preview,
                )

        except KeyboardInterrupt:
            logger.warning("中断されました")
            sys.exit(1)
        except Exception as e:
            logger.exception("エラー: %s", e)
            sys.exit(1)


if __name__ == "__main__":
    main()
