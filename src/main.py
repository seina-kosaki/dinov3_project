"""承認済みデータからCNN bundleとdebug可視化を生成する実行起点。

責務:
    設定を読み込み、各処理を組み立てて実行し、結果を終了コードで返す。
    画像処理・DB・モデルの詳細は担わない。

処理の流れ:
    1. 設定（configs/default.yaml と環境変数）を読み込む。
    2. 選択したsession DBから is_dino_ready=1 の物体を読む。
    3. 有効な入力があれば、出力versionを予約する。
    4. DINOv3抽出器を作り、抽出と公開を実行して件数を報告する。
"""

from __future__ import annotations

import logging
import os
import sys
import time
import unicodedata

from termcolor import colored

from dinov3_pipeline.common.constants import EXIT_ERROR, EXIT_OK, EXIT_PARTIAL_FAILURE
from dinov3_pipeline.common.models import DataContractError
from dinov3_pipeline.data_loading.session_repository import SessionSam3Repository
from dinov3_pipeline.dinov3.extractor import Dinov3FeatureExtractor
from dinov3_pipeline.saving.dataset_version import reserve_dataset_version
from dinov3_pipeline.settings import load_settings
from dinov3_pipeline.usecase.sample_processing import process_approved_samples

LOGGER = logging.getLogger(__name__)


class CliProgress:
    def __init__(self) -> None:
        self.total = 0
        self.started_at = 0.0
        self.label = ""
        self.stream = sys.stderr
        self.line_open = False
        self.line_length = 0
        self.last_step = -1
        self.handlers = []

    def close_line(self) -> None:
        if self.line_open:
            self.stream.write("\n")
            self.stream.flush()
            self.line_open = False
            self.line_length = 0

    def before_log(self, record: logging.LogRecord) -> bool:
        self.close_line()
        return True

    def close(self) -> None:
        self.close_line()
        for handler in self.handlers:
            handler.removeFilter(self.before_log)
        self.handlers.clear()

    def watch_logs(self) -> None:
        loggers = [logging.getLogger()]
        for logger in logging.root.manager.loggerDict.values():
            if isinstance(logger, logging.Logger):
                loggers.append(logger)
        for logger in loggers:
            for handler in logger.handlers:
                if isinstance(handler, logging.StreamHandler) and handler.stream is self.stream and handler not in self.handlers:
                    handler.addFilter(self.before_log)
                    self.handlers.append(handler)

    def __call__(self, event: str, processed: int, value: int) -> None:
        if event == "publishing":
            self.close()
            LOGGER.info("公開中: SQLite・issueの作成と成果物の公開")
            return
        if event == "inference_start" or event == "saving_start":
            self.close()
            self.label = "推論" if event == "inference_start" else "保存"
            self.total = value
            self.started_at = time.monotonic()
            self.last_step = -1
            if self.stream.isatty():
                self.watch_logs()
            self.show(0, 0)
            return
        self.show(processed, value)

    def show(self, processed: int, failed: int) -> None:
        filled = 20 * processed // self.total
        bar = "#" * filled + "-" * (20 - filled)
        supports_windows_ansi = os.name != "nt" or bool(os.environ.get("WT_SESSION") or os.environ.get("ANSICON") or os.environ.get("ConEmuANSI") == "ON" or os.environ.get("TERM"))
        color_disabled = "NO_COLOR" in os.environ or "ANSI_COLORS_DISABLED" in os.environ or os.environ.get("TERM") == "dumb"
        interactive = self.stream.isatty()
        remaining = "不明"
        if processed:
            seconds = int((time.monotonic() - self.started_at) * (self.total - processed) / processed)
            remaining = f"{seconds}秒"
        percentage = 100 * processed // self.total
        message = f"{self.label} [{bar}] {percentage}% ({processed}/{self.total}) 残り {remaining} 失敗 {failed}件"
        if interactive:
            plain_length = 0
            for character in message:
                plain_length += 2 if unicodedata.east_asian_width(character) in ("F", "W") else 1
            if supports_windows_ansi and not color_disabled:
                message = message.replace(bar, colored(bar, "white", force_color=True), 1)
            padding = " " * max(0, self.line_length - plain_length)
            self.stream.write("\r" + message + padding)
            self.stream.flush()
            self.line_length = plain_length
            self.line_open = True
            if processed == self.total:
                self.close()
            return
        step = 10 * processed // self.total
        if step == self.last_step and processed != self.total:
            return
        self.last_step = step
        LOGGER.info("%s", message)


def main() -> int:
    """承認済みデータの抽出と送付物の生成を実行する。

    Returns:
        終了コード。全件成功は0、一部失敗は1、実行できなかった場合は2。
    """
    # 実行状況をINFO以上で記録できるよう、ログのレベルと表示形式を設定する
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    LOGGER.info("準備中: 設定・入力確認、version予約、モデル読込")
    try:
        # configs/default.yamlと環境変数から、入出力先やモデルなどの実行設定を読み込む
        settings = load_settings()

        # 指定された日付・sessionだけを読むrepositoryを、共有データの場所とtimeoutで準備する
        targets = None
        if settings.targets is not None:
            expanded_targets: list[tuple[str, str | None]] = []
            for target in settings.targets:
                if target.session_ids is not None:
                    for session_id in target.session_ids:
                        expanded_targets.append((target.date, session_id))
                else:
                    expanded_targets.append((target.date, target.session_id))
            targets = tuple(expanded_targets)
        repository = SessionSam3Repository(settings.data_root, settings.sqlite_timeout_seconds, targets, use_depth=settings.use_depth)

        # 選択したsession DBから、DINOv3処理の対象として承認されたsampleを読み込む
        loaded = repository.load_ready_samples()
        for issue in loaded.issues:
            LOGGER.warning("入力不備: %s", issue)
        if settings.use_depth and loaded.depth_issues:
            LOGGER.error("depth不足のため対象全体を実行できない。モデル読込・推論を開始しない")
            return EXIT_ERROR

        # 対象が無いのにモデルを読み込むと時間とGPUを無駄にするため、先に終了する
        if not loaded.samples:
            if loaded.ready_count or loaded.issues:
                LOGGER.error("承認済み入力の不備により実行できない。上記の入力不備を確認する")
            else:
                LOGGER.warning("is_dino_ready=1の行がない。SAM3で画像承認と物体別採用を確認する")
            return EXIT_ERROR

        # 出力先で使用中の版と重ならないよう、この実行用のdataset versionを確保する
        dataset_version = reserve_dataset_version(settings.delivery_root, settings.dataset_version)
        LOGGER.info("delivery version: %s", dataset_version)
        # 指定されたモデルを読み込み、設定したcropサイズと実行デバイスで抽出器を準備する
        extractor = Dinov3FeatureExtractor(
            settings.model_name,
            settings.pretrain_dataset,
            settings.device,
        )
        # 承認sampleごとに特徴量を推論・抽出し、CNN bundleとdebug可視化を出力する
        progress = CliProgress()
        try:
            summary = process_approved_samples(
                loaded,
                repository,
                extractor,
                settings.delivery_root,
                settings.crop_size,
                dataset_version=dataset_version,
                mask_depth=settings.mask_depth,
                mask_rgb_background=settings.mask_rgb_background,
                use_depth=settings.use_depth,
                progress=progress,
            )
        finally:
            progress.close()
    except (DataContractError, OSError, ValueError, RuntimeError):
        LOGGER.exception("DINOv3のdeliveryが失敗した")
        return EXIT_ERROR

    LOGGER.info(
        "delivery %s: 完了%s/%s、PCA%s件、issue%s件",
        dataset_version,
        summary.completed_count,
        summary.eligible_count,
        summary.output.visualization_count,
        summary.output.issue_count,
    )
    LOGGER.info("CNN: %s", summary.output.cnn_path)
    LOGGER.info("debug: %s", summary.output.debug_path)
    return EXIT_PARTIAL_FAILURE if summary.failed_sample_ids else EXIT_OK


if __name__ == "__main__":
    # mainの結果をプロセスの終了コードとしてOSへ返す
    raise SystemExit(main())
