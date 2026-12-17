"""session DBからの承認済み物体の取得と再検証を確認する。

責務:
    SessionSam3Repository が ready 行だけを返し、書き込まず、取消や改変を検出することを確認する。

処理の流れ:
    conftest の session_root でDBを作り、読込・再検証を呼んで結果を検証する。

関連ファイル:
    src/dinov3_pipeline/infrastructure/session_repository.py、tests/conftest.py。

設計意図:
    承認の取消・原本の改変が出力に紛れ込まないという、中核の安全契約を守る。
"""

from __future__ import annotations

import shutil
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from dinov3_pipeline.common.models import DataContractError
from dinov3_pipeline.data_loading.session_repository import SessionSam3Repository

TIMEOUT_SECONDS = 1.0
DB_OBJECT_COUNT_SQL = "SELECT COUNT(*) FROM sqlite_master"


def _execute(database_path: Path, statement: str) -> None:
    """テスト用に、session DBへ変更を加える。

    Args:
        database_path: 対象のDB。
        statement: 実行するSQL。
    """
    with sqlite3.connect(database_path) as connection:
        connection.execute(statement)


def test_load_ready_samples_mixed_rows_returns_ready_row_only(
    session_root: tuple[Path, Path],
) -> None:
    """is_dino_ready=1の行だけを返す。"""
    # 準備
    root, _ = session_root

    # 実行
    loaded = SessionSam3Repository(root, TIMEOUT_SECONDS).load_ready_samples()

    # 検証
    assert [sample.image_id for sample in loaded.samples] == ["image-001"]


def test_load_ready_samples_ready_row_returns_capture_date_from_directory(
    session_root: tuple[Path, Path],
) -> None:
    """日付ディレクトリ名を撮影日として返す。"""
    # 準備
    root, _ = session_root

    # 実行
    loaded = SessionSam3Repository(root, TIMEOUT_SECONDS).load_ready_samples()

    # 検証
    assert loaded.samples[0].capture_date == "2026-10-30"


def test_load_ready_samples_any_input_does_not_change_source_database(
    session_root: tuple[Path, Path],
) -> None:
    """撮影側DBへテーブルを追加しない。"""
    # 準備
    root, database_path = session_root
    with sqlite3.connect(database_path) as connection:
        before = connection.execute(DB_OBJECT_COUNT_SQL).fetchone()[0]

    # 実行
    SessionSam3Repository(root, TIMEOUT_SECONDS).load_ready_samples()

    # 検証
    with sqlite3.connect(database_path) as connection:
        assert connection.execute(DB_OBJECT_COUNT_SQL).fetchone()[0] == before


def test_load_ready_samples_missing_depth_path_reports_issue(
    session_root: tuple[Path, Path],
) -> None:
    """depthのパスが無い行は、除外して理由を返す。"""
    # 準備
    root, database_path = session_root
    _execute(
        database_path,
        "UPDATE sam3_dino_results SET depth_path = '' WHERE is_dino_ready = 1",
    )

    # 実行
    loaded = SessionSam3Repository(root, TIMEOUT_SECONDS).load_ready_samples()

    # 検証
    assert loaded.samples == () and "depth" in loaded.issues[0]


def test_load_ready_samples_no_database_raises_contract_error(tmp_path: Path) -> None:
    """session DBが1つも無い共有rootを拒否する。"""
    # 準備
    repository = SessionSam3Repository(tmp_path, TIMEOUT_SECONDS)

    # 実行・検証
    with pytest.raises(DataContractError, match="見つからない"):
        repository.load_ready_samples()


def test_load_ready_samples_selects_or_targets_and_reads_duplicate_db_once(
    session_root: tuple[Path, Path],
) -> None:
    root, database_path = session_root
    second_database = root / "2026-10-31" / "session-002" / "metadata.sqlite3"
    second_database.parent.mkdir(parents=True)
    shutil.copy2(database_path, second_database)

    repository = SessionSam3Repository(
        root,
        TIMEOUT_SECONDS,
        targets=(
            ("2026-10-30", None),
            ("2026-10-30", "session-001"),
            ("2026-10-31", "session-002"),
        ),
    )

    loaded = repository.load_ready_samples()

    assert {sample.database_path for sample in loaded.samples} == {
        database_path.resolve(),
        second_database.resolve(),
    }
    assert len(loaded.samples) == 2
    assert {sample.capture_date for sample in loaded.samples} == {"2026-10-30", "2026-10-31"}


def test_load_ready_samples_missing_target_condition_fails_closed(
    session_root: tuple[Path, Path],
) -> None:
    root, _ = session_root
    repository = SessionSam3Repository(
        root,
        TIMEOUT_SECONDS,
        targets=(("2026-10-30", None), ("2026-10-31", "missing-session")),
    )

    with pytest.raises(DataContractError, match="指定対象にsession DBが見つからない"):
        repository.load_ready_samples()


def test_load_ready_samples_selects_only_requested_session(
    session_root: tuple[Path, Path],
) -> None:
    root, database_path = session_root
    repository = SessionSam3Repository(
        root,
        TIMEOUT_SECONDS,
        targets=(("2026-10-30", "session-001"),),
    )

    loaded = repository.load_ready_samples()

    assert len(loaded.samples) == 1
    assert loaded.samples[0].database_path == database_path.resolve()


def test_validate_sample_unchanged_input_passes(
    session_root: tuple[Path, Path],
) -> None:
    """変更の無い承認済み物体の検証は通る。"""
    # 準備
    repository = SessionSam3Repository(session_root[0], TIMEOUT_SECONDS)
    sample = repository.load_ready_samples().samples[0]

    # 実行・検証
    repository.validate_sample(sample)


def test_validate_sample_ready_flag_revoked_raises_contract_error(
    session_root: tuple[Path, Path],
) -> None:
    """読込後に承認が取り消された物体を拒否する。"""
    # 準備
    root, database_path = session_root
    repository = SessionSam3Repository(root, TIMEOUT_SECONDS)
    sample = repository.load_ready_samples().samples[0]
    _execute(database_path, "UPDATE sam3_dino_results SET is_dino_ready = 0")

    # 実行・検証
    with pytest.raises(DataContractError, match="変更または失効"):
        repository.validate_sample(sample)


def test_validate_sample_mask_file_modified_raises_contract_error(
    session_root: tuple[Path, Path],
) -> None:
    """読込後にmaskが書き換えられた物体を拒否する。"""
    # 準備
    repository = SessionSam3Repository(session_root[0], TIMEOUT_SECONDS)
    sample = repository.load_ready_samples().samples[0]
    Image.new("L", (64, 64), 128).save(sample.mask_path)

    # 実行・検証
    with pytest.raises(DataContractError, match="maskのhash"):
        repository.validate_sample(sample)


@pytest.mark.parametrize("depth_path", [None, "", "   ", "missing.tiff", "existing"])
def test_depth_disabled_skips_resolution_and_validation(
    session_root: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    depth_path: str | None,
) -> None:
    root, database_path = session_root
    if depth_path != "existing":
        with sqlite3.connect(database_path) as connection:
            connection.execute("UPDATE sam3_dino_results SET depth_path = ? WHERE is_dino_ready = 1", (depth_path,))
    repository = SessionSam3Repository(root, TIMEOUT_SECONDS, use_depth=False)

    def unexpected(value: object) -> None:
        pytest.fail("depth無効時にdepth pathを検証した")

    monkeypatch.setattr(repository, "_resolve_depth", unexpected)
    loaded = repository.load_ready_samples()
    assert loaded.ready_count == 1
    assert loaded.issues == loaded.depth_issues == ()
    assert loaded.samples[0].depth_path is None
    repository.validate_sample(loaded.samples[0])
    repository.validate_sample(replace(loaded.samples[0], depth_path=root / "missing.tiff"))


def test_depth_required_checks_rows_with_invalid_rgb_and_approval(
    session_root: tuple[Path, Path],
) -> None:
    root, database_path = session_root
    _execute(database_path, "UPDATE sam3_dino_results SET depth_path = NULL, source_path = '', approval_id = NULL WHERE is_dino_ready = 1")
    loaded = SessionSam3Repository(root, TIMEOUT_SECONDS).load_ready_samples()
    assert loaded.samples == ()
    assert loaded.ready_count == 1
    assert loaded.depth_issues == ("session-001/image-001: depth pathが空またはNULL",)
    assert any("RGB" in issue for issue in loaded.issues)


@pytest.mark.parametrize("field", ["source_path", "mask_path", "approval_id", "review_event_id"])
def test_depth_disabled_preserves_required_input_validation(session_root: tuple[Path, Path], field: str) -> None:
    root, database_path = session_root
    _execute(database_path, f"UPDATE sam3_dino_results SET {field} = NULL WHERE is_dino_ready = 1")
    loaded = SessionSam3Repository(root, TIMEOUT_SECONDS, use_depth=False).load_ready_samples()
    assert loaded.samples == ()
    assert loaded.issues
    assert not loaded.depth_issues


def test_depth_disabled_preserves_revocation_and_original_hash_checks(session_root: tuple[Path, Path]) -> None:
    root, database_path = session_root
    repository = SessionSam3Repository(root, TIMEOUT_SECONDS, use_depth=False)
    sample = repository.load_ready_samples().samples[0]
    Image.new("RGB", (64, 64), (1, 2, 3)).save(sample.rgb_path)
    with pytest.raises(DataContractError, match="RGBのhash"):
        repository.validate_sample(sample)
    _execute(database_path, "UPDATE sam3_dino_results SET is_dino_ready = 0")
    with pytest.raises(DataContractError, match="変更または失効"):
        repository.validate_sample(sample)
