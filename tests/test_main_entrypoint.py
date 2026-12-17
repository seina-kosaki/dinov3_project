from __future__ import annotations

import io
import logging
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import main
from dinov3_pipeline.data_loading.session_repository import SessionSam3Repository
from dinov3_pipeline.saving import cnn_bundle_exporter
from dinov3_pipeline.settings import SessionTarget, load_settings


@pytest.mark.parametrize("event,label", [("inference", "推論"), ("saving", "保存")])
def test_progress_updates_one_terminal_line_and_preserves_warnings(monkeypatch: pytest.MonkeyPatch, event: str, label: str) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(main.sys, "stderr", stream)
    monkeypatch.setattr(main.os, "name", "posix")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("ANSI_COLORS_DISABLED", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    handler = logging.StreamHandler(stream)
    logging.getLogger().addHandler(handler)
    try:
        progress = main.CliProgress()
        progress(f"{event}_start", 0, 3)
        progress(event, 1, 0)
        logging.getLogger(__name__).warning("warning message")
        progress(event, 2, 1)
        progress(event, 3, 1)
        assert not progress.handlers
    finally:
        logging.getLogger().removeHandler(handler)
    output = stream.getvalue()
    assert output.count("\r") == 4
    assert "\x1b[97m" in output
    assert "\nwarning message\n\r" in output
    assert f"\r{label} [" in output
    assert "100% (3/3) 残り 0秒 失敗 1件" in output
    assert output.endswith("\n")


@pytest.mark.parametrize("event,label", [("inference", "推論"), ("saving", "保存")])
def test_non_terminal_progress_is_throttled(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, event: str, label: str) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(main.sys, "stderr", stream)
    caplog.set_level(logging.INFO)
    progress = main.CliProgress()
    progress(f"{event}_start", 0, 1000)
    for processed in range(1, 1001):
        progress(event, processed, 1 if processed >= 500 else 0)
    messages = [record.getMessage() for record in caplog.records if f"{label} [" in record.getMessage()]
    assert len(messages) == 11
    assert "0% (0/1000)" in messages[0]
    assert "100% (1000/1000)" in messages[-1] and "失敗 1件" in messages[-1]
    assert "\r" not in caplog.text and "\x1b" not in caplog.text


@pytest.mark.parametrize("event", ["inference", "saving"])
def test_progress_close_finishes_interrupted_line(monkeypatch: pytest.MonkeyPatch, event: str) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(main.sys, "stderr", stream)
    progress = main.CliProgress()
    progress(f"{event}_start", 0, 2)
    progress.close()
    assert stream.getvalue().endswith("\n")
    assert not progress.handlers


@pytest.mark.parametrize("event", ["inference", "saving"])
def test_terminal_progress_without_color_pads_shorter_lines(monkeypatch: pytest.MonkeyPatch, event: str) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(main.sys, "stderr", stream)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(main.time, "monotonic", lambda: 10.0)
    progress = main.CliProgress()
    progress(f"{event}_start", 0, 100)
    progress(event, 1, 0)
    progress.close()
    output = stream.getvalue()
    assert "\x1b" not in output
    assert "1% (1/100) 残り 0秒 失敗 0件 \n" in output


@pytest.mark.parametrize("event", ["inference", "saving"])
def test_main_closes_terminal_progress_before_exception(
    delivery_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    event: str,
) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(main.sys, "stderr", stream)
    handler = logging.StreamHandler(stream)
    logging.getLogger().addHandler(handler)

    def fail(*args: object, **kwargs: object) -> None:
        progress = kwargs["progress"]
        progress(f"{event}_start", 0, 2)
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(main, "process_approved_samples", fail)
    try:
        assert main.main() == 2
        assert not handler.filters
    finally:
        logging.getLogger().removeHandler(handler)
    output = stream.getvalue()
    assert "失敗 0件\nDINOv3のdeliveryが失敗した\n" in output
    assert "RuntimeError: unexpected failure" in output
    assert "100%" not in output


class ArrayExtractor:
    def __init__(self, *args: object) -> None:
        self.model_name = "dinov3_test"

    def infer(self, rgb_image: object, mask_image: object = None) -> dict[str, np.ndarray]:
        features = {"feature": np.arange(16, dtype=np.float32).reshape(2, 2, 4)}
        for index in range(1, 5):
            features[f"feature_block_{index}"] = np.full((2, 2, 4), index, dtype=np.float32)
        return features


@pytest.fixture
def delivery_root(
    session_root: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    root = tmp_path / "delivery"
    settings = load_settings(
        data_root=session_root[0],
        delivery_root=root,
        crop_size=64,
        dataset_version=None,
        targets=[{"date": "2026-10-30"}],
        mask_rgb_background=True,
        use_depth=True,
    )
    monkeypatch.setattr(main, "load_settings", lambda: settings)
    monkeypatch.setattr(main, "Dinov3FeatureExtractor", ArrayExtractor)
    return root


def _assert_version_outputs(root: Path, version: str, mask_depth: bool = False) -> None:
    with sqlite3.connect(root / "cnn" / version / "metadata.sqlite3") as connection:
        metadata = dict(connection.execute("SELECT key, value FROM dataset_metadata"))
    assert metadata["dataset_version"] == version
    assert metadata["mask_depth"] == str(mask_depth).lower()
    assert (root / "debug" / version / "issues.csv").is_file()
    assert len(list((root / "debug" / version).glob("*/*/pca_rgb/*.png"))) == 1


def test_main_repeated_runs_use_same_version_everywhere_without_overwriting(delivery_root: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=main.__name__)
    assert main.main() == 0
    first_files = {path: path.read_bytes() for path in delivery_root.rglob("*") if path.is_file()}
    assert main.main() == 0
    for version in ("capture_v001", "capture_v002"):
        _assert_version_outputs(delivery_root, version)
        assert f"delivery {version}:" in caplog.text
    assert all(path.read_bytes() == data for path, data in first_files.items())


def test_main_model_failure_consumes_version_without_publishing(delivery_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object) -> None:
        raise RuntimeError("model failed")

    monkeypatch.setattr(main, "Dinov3FeatureExtractor", fail)
    assert main.main() == 2
    assert (delivery_root / ".dataset_versions" / "capture_v001").is_dir()
    assert not (delivery_root / "cnn").exists()
    monkeypatch.setattr(main, "Dinov3FeatureExtractor", ArrayExtractor)
    assert main.main() == 0
    _assert_version_outputs(delivery_root, "capture_v002")


def test_main_progress_counts_inference_failure_and_publishes_after_saving(
    delivery_root: Path,
    session_root: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with sqlite3.connect(session_root[1]) as connection:
        connection.execute("UPDATE sam3_dino_results SET is_dino_ready = 1")

    class PartlyFailingExtractor(ArrayExtractor):
        def __init__(self, *args: object) -> None:
            super().__init__(*args)
            self.calls = 0

        def infer(self, rgb_image: object, mask_image: object = None) -> dict[str, np.ndarray]:
            self.calls += 1
            if self.calls == 1:
                raise ValueError("inference failed")
            return super().infer(rgb_image, mask_image)

    monkeypatch.setattr(main, "Dinov3FeatureExtractor", PartlyFailingExtractor)
    monkeypatch.setattr(main.sys.stderr, "isatty", lambda: False)
    caplog.set_level(logging.INFO)
    assert main.main() == 1
    messages = [record.getMessage() for record in caplog.records]
    preparation = next(index for index, message in enumerate(messages) if "準備中" in message)
    inference_start = next(index for index, message in enumerate(messages) if "推論 [" in message and "0%" in message)
    inference_end = next(index for index, message in enumerate(messages) if "推論 [" in message and "100%" in message)
    saving_start = next(index for index, message in enumerate(messages) if "保存 [" in message and "0%" in message)
    saving_end = next(index for index, message in enumerate(messages) if "保存 [" in message and "100%" in message)
    publishing = next(index for index, message in enumerate(messages) if "公開中" in message)
    completion = next(index for index, message in enumerate(messages) if "delivery capture_v001: 完了" in message)
    assert preparation < inference_start < inference_end < saving_start < saving_end < publishing < completion
    assert "残り 不明" in messages[inference_start]
    assert "(2/2)" in messages[inference_end] and "失敗 1件" in messages[inference_end]
    assert "(1/1)" in messages[saving_end] and "失敗 0件" in messages[saving_end]
    assert "inference failed" in caplog.text
    assert "\x1b" not in caplog.text and "\r" not in caplog.text


def test_main_terminal_progress_preserves_failure_and_results(
    delivery_root: Path,
    session_root: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with sqlite3.connect(session_root[1]) as connection:
        connection.execute("UPDATE sam3_dino_results SET is_dino_ready = 1")

    class PartlyFailingExtractor(ArrayExtractor):
        def __init__(self, *args: object) -> None:
            super().__init__(*args)
            self.calls = 0

        def infer(self, rgb_image: object, mask_image: object = None) -> dict[str, np.ndarray]:
            self.calls += 1
            if self.calls == 1:
                raise ValueError("inference failed")
            return super().infer(rgb_image, mask_image)

    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(main.sys, "stderr", stream)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(main, "Dinov3FeatureExtractor", PartlyFailingExtractor)
    caplog.set_level(logging.INFO)
    handler = logging.StreamHandler(stream)
    logging.getLogger().addHandler(handler)
    try:
        assert main.main() == 1
        assert not handler.filters
    finally:
        logging.getLogger().removeHandler(handler)

    output = stream.getvalue()
    assert "失敗 0件\nsample " in output
    assert "ValueError: inference failed\n\r推論 [" in output
    assert "100% (2/2) 残り 0秒 失敗 1件\n\r保存 [" in output
    saving_end = output.index("100% (1/1) 残り 0秒 失敗 0件")
    publishing = output.index("公開中")
    completion = output.index("delivery capture_v001: 完了")
    assert saving_end < publishing < completion
    assert "失敗 0件\n公開中" in output


def test_main_all_inference_failures_do_not_start_saving(
    delivery_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail(*args: object) -> dict[str, np.ndarray]:
        raise ValueError("inference failed")

    monkeypatch.setattr(ArrayExtractor, "infer", fail)
    caplog.set_level(logging.INFO)
    assert main.main() == 2
    assert "推論 [####################] 100% (1/1)" in caplog.text
    assert "失敗 1件" in caplog.text
    assert "保存 [" not in caplog.text and "公開中" not in caplog.text
    assert "delivery capture_v001: 完了" not in caplog.text


def test_main_publication_failure_is_not_reported_as_completion(
    delivery_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("database write failed")

    monkeypatch.setattr(cnn_bundle_exporter, "_write_database", fail)
    caplog.set_level(logging.INFO)
    assert main.main() == 2
    assert "保存 [####################] 100%" in caplog.text
    assert "公開中" in caplog.text and "database write failed" in caplog.text
    assert "delivery capture_v001: 完了" not in caplog.text


def test_main_export_failure_never_publishes_incomplete_cnn(delivery_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("database write failed")

    with monkeypatch.context() as patch:
        patch.setattr(cnn_bundle_exporter, "_write_database", fail)
        assert main.main() == 2
    assert not (delivery_root / "cnn").exists()
    assert not (delivery_root / "debug").exists()
    assert not list(delivery_root.glob(".capture_v001-*"))
    assert main.main() == 0
    _assert_version_outputs(delivery_root, "capture_v002")


def test_main_no_inputs_does_not_reserve_or_load_model(
    delivery_root: Path,
    session_root: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with sqlite3.connect(session_root[1]) as connection:
        connection.execute("UPDATE sam3_dino_results SET is_dino_ready = 0")

    def unexpected(*args: object) -> None:
        pytest.fail("入力なしでモデルを読み込んだ")

    monkeypatch.setattr(main, "Dinov3FeatureExtractor", unexpected)
    assert main.main() == 2
    assert not delivery_root.exists()
    assert "is_dino_ready=1の行がない" in caplog.text


def test_main_passes_configured_targets_to_repository(
    delivery_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = main.load_settings().model_copy(
        update={
            "targets": [
                SessionTarget(date="2026-10-30", session_ids=["session-001", "session-001"]),
                SessionTarget(date="2026-10-30", session_id="session-001"),
                SessionTarget(date="2026-10-30"),
            ]
        }
    )
    monkeypatch.setattr(main, "load_settings", lambda: settings)
    original_repository = main.SessionSam3Repository
    received_targets: list[tuple[str, str | None]] = []

    def create_repository(
        data_root: Path,
        timeout_seconds: float,
        targets: tuple[tuple[str, str | None], ...] | None = None,
        *,
        use_depth: bool = True,
    ) -> SessionSam3Repository:
        if targets is not None:
            received_targets.extend(targets)
        return original_repository(data_root, timeout_seconds, targets, use_depth=use_depth)

    monkeypatch.setattr(main, "SessionSam3Repository", create_repository)

    assert main.main() == 0
    assert received_targets == [
        ("2026-10-30", "session-001"),
        ("2026-10-30", "session-001"),
        ("2026-10-30", "session-001"),
        ("2026-10-30", None),
    ]


def test_main_explicit_version_is_preserved_and_duplicate_rejected_before_model(delivery_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = main.load_settings().model_copy(update={"dataset_version": "legacy"})
    monkeypatch.setattr(main, "load_settings", lambda: settings)
    assert main.main() == 0
    _assert_version_outputs(delivery_root, "legacy")

    def unexpected(*args: object) -> None:
        pytest.fail("使用済みversionでモデルを読み込んだ")

    monkeypatch.setattr(main, "Dinov3FeatureExtractor", unexpected)
    assert main.main() == 2
    _assert_version_outputs(delivery_root, "legacy")


@pytest.mark.parametrize(
    "relative",
    [
        "debug/{version}/2026-10-30/session-001/pca_rgb/sample.png",
        "debug/{version}/issues.csv",
        "debug/2026-10-30/session-001/{version}/pca_rgb/sample.png",
        "debug/runs/{version}/issues.csv",
    ],
)
@pytest.mark.parametrize("explicit", [False, True])
def test_main_protects_debug_only_versions(
    delivery_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    relative: str,
    explicit: bool,
) -> None:
    version = "legacy" if explicit else "capture_v007"
    existing = delivery_root / relative.format(version=version)
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"unchanged")
    if explicit:
        settings = main.load_settings().model_copy(update={"dataset_version": version})
        monkeypatch.setattr(main, "load_settings", lambda: settings)

        def unexpected(*args: object) -> None:
            pytest.fail("使用済みdebug versionでモデルを読み込んだ")

        monkeypatch.setattr(main, "Dinov3FeatureExtractor", unexpected)
        assert main.main() == 2
        assert not (delivery_root / "cnn").exists()
    else:
        assert main.main() == 0
        _assert_version_outputs(delivery_root, "capture_v008")
    assert existing.read_bytes() == b"unchanged"


@pytest.mark.parametrize("depth_path", [None, "", "missing.tiff", "existing"])
@pytest.mark.parametrize("mask_depth", [False, True])
def test_main_depth_disabled_never_reads_or_saves_depth(
    delivery_root: Path,
    session_root: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    depth_path: str | None,
    mask_depth: bool,
) -> None:
    settings = main.load_settings().model_copy(update={"use_depth": False, "mask_depth": mask_depth})
    monkeypatch.setattr(main, "load_settings", lambda: settings)
    source_depth = session_root[1].parent / "assets" / "depth.tiff"
    if depth_path != "existing":
        with sqlite3.connect(session_root[1]) as connection:
            connection.execute("UPDATE sam3_dino_results SET depth_path = ? WHERE is_dino_ready = 1", (depth_path,))
    original_open = Image.open
    original_copy = cnn_bundle_exporter.shutil.copyfile

    def open_without_depth(path: object, *args: object, **kwargs: object) -> Image.Image:
        assert path != source_depth
        return original_open(path, *args, **kwargs)

    def copy_without_depth(source: Path, destination: Path) -> str:
        assert source != source_depth
        return original_copy(source, destination)

    monkeypatch.setattr(Image, "open", open_without_depth)
    monkeypatch.setattr(cnn_bundle_exporter.shutil, "copyfile", copy_without_depth)
    assert main.main() == 0
    bundle = delivery_root / "cnn" / "capture_v001"
    with sqlite3.connect(bundle / "metadata.sqlite3") as connection:
        row = connection.execute("SELECT depth_path, original_depth_path, typeof(depth_path), typeof(original_depth_path) FROM samples").fetchone()
    assert row == (None, None, "null", "null")
    assert not (bundle / "depth").exists()
    assert not (bundle / "original_depth").exists()
    _assert_version_outputs(delivery_root, "capture_v001", mask_depth=mask_depth)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize(("depth_path", "reason"), [(None, "空またはNULL"), ("", "空またはNULL"), ("missing.tiff", "存在しない")])
def test_main_depth_required_rejects_all_targets_before_model(
    delivery_root: Path,
    session_root: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mixed: bool,
    depth_path: str | None,
    reason: str,
) -> None:
    with sqlite3.connect(session_root[1]) as connection:
        if mixed:
            connection.execute("UPDATE sam3_dino_results SET is_dino_ready = 1 WHERE image_id = 'unapproved-image'")
        connection.execute("UPDATE sam3_dino_results SET depth_path = ? WHERE image_id = 'image-001'", (depth_path,))

    def unexpected(*args: object) -> None:
        pytest.fail("depth不足でモデルを読み込んだ")

    monkeypatch.setattr(main, "Dinov3FeatureExtractor", unexpected)
    assert main.main() == 2
    assert not delivery_root.exists()
    assert "session-001/image-001" in caplog.text
    assert "depth" in caplog.text
    assert reason in caplog.text
    assert "対象全体" in caplog.text
    assert "SAM3で画像承認と物体別採用を確認する" not in caplog.text


def test_main_invalid_ready_input_logs_issue_before_model(
    delivery_root: Path,
    session_root: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = main.load_settings().model_copy(update={"use_depth": False})
    monkeypatch.setattr(main, "load_settings", lambda: settings)
    with sqlite3.connect(session_root[1]) as connection:
        connection.execute("UPDATE sam3_dino_results SET source_path = '' WHERE is_dino_ready = 1")

    def unexpected(*args: object) -> None:
        pytest.fail("不正入力でモデルを読み込んだ")

    monkeypatch.setattr(main, "Dinov3FeatureExtractor", unexpected)
    assert main.main() == 2
    assert not delivery_root.exists()
    assert "session-001/image-001" in caplog.text
    assert "RGB" in caplog.text
    assert "入力不備" in caplog.text
    assert "is_dino_ready=1の行がない" not in caplog.text


def test_main_depth_required_reports_all_sessions_even_with_invalid_rgb(
    delivery_root: Path,
    session_root: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    root, database = session_root
    second_database = root / "2026-10-31" / "session-002" / "metadata.sqlite3"
    second_database.parent.mkdir(parents=True)
    shutil.copyfile(database, second_database)
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE sam3_dino_results SET depth_path = NULL WHERE is_dino_ready = 1")
    with sqlite3.connect(second_database) as connection:
        connection.execute("UPDATE sam3_dino_results SET session_id = 'session-002', depth_path = 'missing.tiff', source_path = '' WHERE is_dino_ready = 1")
    settings = main.load_settings().model_copy(update={"targets": None})
    monkeypatch.setattr(main, "load_settings", lambda: settings)

    def unexpected(*args: object) -> None:
        pytest.fail("depth不足でモデルを読み込んだ")

    monkeypatch.setattr(main, "Dinov3FeatureExtractor", unexpected)
    assert main.main() == 2
    assert not delivery_root.exists()
    assert "session-001/image-001: depth pathが空またはNULL" in caplog.text
    assert "session-002/image-001: depth入力不備" in caplog.text
    assert "RGB・maskのpath" in caplog.text


def test_main_depth_required_ignores_unready_missing_depth(delivery_root: Path, session_root: tuple[Path, Path]) -> None:
    with sqlite3.connect(session_root[1]) as connection:
        connection.execute("UPDATE sam3_dino_results SET depth_path = NULL WHERE is_dino_ready = 0")
    assert main.main() == 0
    bundle = delivery_root / "cnn" / "capture_v001"
    with sqlite3.connect(bundle / "metadata.sqlite3") as connection:
        row = connection.execute("SELECT depth_path, original_depth_path FROM samples").fetchone()
    assert all((bundle / path).is_file() for path in row)
