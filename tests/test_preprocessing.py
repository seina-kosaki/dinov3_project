"""固定サイズcropが画素と位置対応を保つことを検証する。

責務:
    prepare_crop の座標・寸法・depth値・背景0化・拒否条件を確認する。

処理の流れ:
    conftest の make_sample で実ファイルを作り、prepare_crop を呼んで結果を検証する。

関連ファイル:
    src/dinov3_pipeline/infrastructure/preprocessing.py、tests/conftest.py。

設計意図:
    resizeなしでRGB・depth・maskが同じ座標になる契約を、1観点ずつ確認する。
"""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest
from conftest import DEPTH_VALUE, RGB_COLOR, SampleFactory
from PIL import Image

from dinov3_pipeline.common.models import DataContractError
from dinov3_pipeline.data_loading.preprocessing import prepare_crop

CROP_SIZE = 32


@pytest.mark.parametrize("mask_depth", [False, True])
@pytest.mark.parametrize("mask_rgb_background", [False, True])
@pytest.mark.parametrize(
    ("image_size", "mask_box", "crop_size", "expected_box"),
    [
        ((1440, 1080), (20, 40, 1420, 1040), 1440, (0, -180, 1440, 1260)),
        ((20, 64), (0, 0, 8, 8), 32, (-6, 0, 26, 32)),
        ((64, 21), (56, 13, 64, 21), 32, (32, -5, 64, 27)),
        ((21, 19), (0, 0, 21, 19), 32, (-5, -6, 27, 26)),
        ((64, 64), (40, 36, 48, 44), 32, (28, 24, 60, 56)),
        ((64, 64), (0, 0, 8, 8), 32, (0, 0, 32, 32)),
    ],
)
def test_prepare_crop_fixed_padding_preserves_coordinates_and_pixels(
    make_sample: SampleFactory, image_size, mask_box, crop_size, expected_box,
    mask_depth: bool, mask_rgb_background: bool,
) -> None:
    sample = make_sample()
    width, height = image_size
    source_rgb = np.full((height, width, 3), RGB_COLOR, dtype=np.uint8)
    source_depth = np.arange(width * height, dtype=np.float32).reshape(height, width) / 4 + 0.25
    source_mask = np.zeros((height, width), dtype=np.uint8)
    left, top, right, bottom = mask_box
    source_mask[top:bottom, left:right] = 17
    Image.fromarray(source_rgb).save(sample.rgb_path)
    Image.fromarray(source_mask).save(sample.mask_path)
    Image.fromarray(source_depth).save(sample.depth_path)
    original_bytes = [path.read_bytes() for path in (sample.rgb_path, sample.mask_path, sample.depth_path)]

    cropped = prepare_crop(sample, crop_size, mask_depth, mask_rgb_background)

    assert cropped.crop_box == expected_box
    assert cropped.rgb.size == cropped.mask.size == cropped.depth.size == (crop_size, crop_size)
    assert cropped.depth.mode == "F"
    x1, y1, x2, y2 = expected_box
    source_left, source_top = max(x1, 0), max(y1, 0)
    source_right, source_bottom = min(x2, width), min(y2, height)
    target = np.s_[source_top - y1:source_bottom - y1, source_left - x1:source_right - x1]
    source = np.s_[source_top:source_bottom, source_left:source_right]
    expected_mask = np.zeros((crop_size, crop_size), dtype=np.uint8)
    expected_mask[target] = (source_mask[source] > 0) * 255
    expected_rgb = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
    expected_rgb[target] = source_rgb[source]
    expected_depth = np.zeros((crop_size, crop_size), dtype=np.float32)
    expected_depth[target] = source_depth[source]
    if mask_rgb_background:
        expected_rgb[expected_mask == 0] = 0
    if mask_depth:
        expected_depth[expected_mask == 0] = 0
    np.testing.assert_array_equal(np.asarray(cropped.mask), expected_mask)
    np.testing.assert_array_equal(np.asarray(cropped.rgb), expected_rgb)
    np.testing.assert_array_equal(np.asarray(cropped.depth), expected_depth)
    assert np.count_nonzero(expected_mask) == (right - left) * (bottom - top)
    assert original_bytes == [path.read_bytes() for path in (sample.rgb_path, sample.mask_path, sample.depth_path)]


def test_prepare_crop_padding_depth_disabled_does_not_open_depth(
    make_sample: SampleFactory, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = make_sample(size=21, mask_box=(0, 0, 21, 21))
    original_open = Image.open

    def open_without_depth(path, *args, **kwargs):
        assert path != sample.depth_path
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Image, "open", open_without_depth)
    cropped = prepare_crop(sample, CROP_SIZE, use_depth=False, mask_rgb_background=False)
    assert cropped.depth is None
    assert cropped.crop_box == (-5, -5, 27, 27)
    assert cropped.rgb.getpixel((0, 0)) == (0, 0, 0)


def test_prepare_crop_padding_still_rejects_foreground_larger_than_crop(make_sample: SampleFactory) -> None:
    sample = make_sample()
    Image.new("RGB", (64, 21)).save(sample.rgb_path)
    Image.new("L", (64, 21), 255).save(sample.mask_path)
    Image.new("F", (64, 21)).save(sample.depth_path)
    with pytest.raises(DataContractError, match="収まらない"):
        prepare_crop(sample, CROP_SIZE)


def test_prepare_crop_padding_still_rejects_depth_size_mismatch(make_sample: SampleFactory) -> None:
    sample = make_sample(size=21, mask_box=(0, 0, 8, 8))
    Image.new("F", (1, 1)).save(sample.depth_path)
    with pytest.raises(DataContractError, match="寸法が一致しない"):
        prepare_crop(sample, CROP_SIZE)


def test_prepare_crop_object_inside_image_returns_box_centered_on_mask(
    make_sample: SampleFactory,
) -> None:
    """mask前景の中心に合わせたcrop枠を返す。"""
    # 準備
    sample = make_sample()

    # 実行
    cropped = prepare_crop(sample, CROP_SIZE)

    # 検証
    assert cropped.crop_box == (28, 24, 60, 56)


def test_prepare_crop_object_near_edge_keeps_box_inside_image(
    make_sample: SampleFactory,
) -> None:
    """画像端の物体でも、crop枠を画像内に収める。"""
    # 準備
    sample = make_sample(mask_box=(0, 0, 8, 8))

    # 実行
    cropped = prepare_crop(sample, CROP_SIZE)

    # 検証
    assert cropped.crop_box == (0, 0, CROP_SIZE, CROP_SIZE)


def test_prepare_crop_valid_input_returns_same_size_for_all_modalities(
    make_sample: SampleFactory,
) -> None:
    """RGB・mask・depthを同じ寸法で返し、リサイズしない。"""
    # 準備
    sample = make_sample()

    # 実行
    cropped = prepare_crop(sample, CROP_SIZE)

    # 検証
    assert (
        cropped.rgb.size
        == cropped.mask.size
        == cropped.depth.size
        == (CROP_SIZE, CROP_SIZE)
    )


def test_prepare_crop_valid_input_preserves_float_depth_inside_mask(
    make_sample: SampleFactory,
) -> None:
    """mask内のdepthは元のfloat値のまま保つ。"""
    # 準備
    sample = make_sample()

    # 実行
    cropped = prepare_crop(sample, CROP_SIZE)

    # 検証
    center = (CROP_SIZE // 2, CROP_SIZE // 2)
    assert cropped.depth.mode == "F"
    assert cropped.depth.getpixel(center) == pytest.approx(DEPTH_VALUE)


def test_prepare_crop_valid_input_keeps_rgb_color_inside_mask(
    make_sample: SampleFactory,
) -> None:
    """mask内のRGBは元の色のまま保つ。"""
    # 準備
    sample = make_sample()

    # 実行
    cropped = prepare_crop(sample, CROP_SIZE)

    # 検証
    assert cropped.rgb.getpixel((CROP_SIZE // 2, CROP_SIZE // 2)) == RGB_COLOR


def test_prepare_crop_without_rgb_mask_preserves_background_and_mask(
    make_sample: SampleFactory,
) -> None:
    """RGB背景除去を無効にしてもmask cropを作り、元のRGB背景を保つ。"""
    sample = make_sample(mask_box=(24, 24, 40, 40))
    source_rgb = Image.new("RGB", (64, 64), (13, 14, 15))
    source_rgb.paste(RGB_COLOR, (24, 24, 40, 40))
    source_rgb.save(sample.rgb_path)

    cropped = prepare_crop(sample, CROP_SIZE, mask_depth=False, mask_rgb_background=False)

    assert cropped.rgb.getpixel((0, 0)) == (13, 14, 15)
    assert cropped.mask.getpixel((0, 0)) == 0
    assert cropped.depth.getpixel((0, 0)) == pytest.approx(0)


@pytest.mark.parametrize("modality", ["rgb", "depth"])
def test_prepare_crop_valid_input_zeroes_background(
    make_sample: SampleFactory, modality: str
) -> None:
    """mask外のRGBとdepthを0にする。"""
    # 準備
    sample = make_sample()

    # 実行
    cropped = prepare_crop(sample, CROP_SIZE)

    # 検証
    background = np.asarray(getattr(cropped, modality))[0, 0]
    assert np.all(background == 0)


@pytest.mark.parametrize("mask_box", [(0, 0, 64, 16), (0, 0, 16, 64), (0, 0, 64, 64)])
def test_prepare_crop_object_larger_than_crop_raises_without_resizing(
    make_sample: SampleFactory,
    mask_box: tuple[int, int, int, int],
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """crop寸法を超える物体は、縮めずに拒否する。"""
    # 準備
    sample = make_sample(mask_box=mask_box)

    # 実行・検証
    with pytest.raises(DataContractError, match="収まらない") as caught:
        prepare_crop(sample, CROP_SIZE)
    assert str(caught.value) == (
        f"対象maskが設定crop_sizeに収まらない: {sample.sample_id}, "
        f"crop_size={CROP_SIZE}, foreground_width={mask_box[2]}, "
        f"foreground_height={mask_box[3]}"
    )
    assert capsys.readouterr() == ("", "")
    assert not caplog.records


def test_prepare_crop_empty_mask_raises_contract_error(
    make_sample: SampleFactory,
) -> None:
    """前景が無いmaskを拒否する。"""
    # 準備
    sample = make_sample()
    Image.fromarray(np.zeros((64, 64), dtype=np.uint8)).save(sample.mask_path)

    # 実行・検証
    with pytest.raises(DataContractError, match="前景画素がない"):
        prepare_crop(sample, CROP_SIZE)


def test_prepare_crop_size_mismatch_raises_contract_error(
    make_sample: SampleFactory,
) -> None:
    """RGBとmaskの寸法が違う入力を拒否する。"""
    # 準備
    sample = make_sample()
    Image.new("L", (32, 32), 255).save(sample.mask_path)

    # 実行・検証
    with pytest.raises(DataContractError, match="寸法が一致しない"):
        prepare_crop(sample, CROP_SIZE)


@pytest.mark.parametrize("mask_depth", [False, True])
@pytest.mark.parametrize("depth_state", ["none", "missing", "wrong_size"])
def test_prepare_crop_depth_disabled_returns_rgb_mask_only(
    make_sample: SampleFactory,
    mask_depth: bool,
    depth_state: str,
) -> None:
    sample = make_sample()
    if depth_state == "none":
        sample = replace(sample, depth_path=None)
    elif depth_state == "missing":
        sample = replace(sample, depth_path=sample.rgb_path.parent / "missing.tiff")
    else:
        Image.new("F", (1, 1), 42).save(sample.depth_path)
    cropped = prepare_crop(sample, CROP_SIZE, mask_depth=mask_depth, use_depth=False)
    assert cropped.depth is None
    assert cropped.crop_box == (28, 24, 60, 56)
    assert cropped.rgb.size == cropped.mask.size == (CROP_SIZE, CROP_SIZE)
    assert cropped.rgb.getpixel((16, 16)) == RGB_COLOR


@pytest.mark.parametrize("invalid_mask", ["wrong_size", "empty", "too_large"])
def test_prepare_crop_depth_disabled_still_rejects_invalid_mask(make_sample: SampleFactory, invalid_mask: str) -> None:
    sample = make_sample()
    size = (1, 1) if invalid_mask == "wrong_size" else (64, 64)
    value = 0 if invalid_mask == "empty" else 255
    Image.new("L", size, value).save(sample.mask_path)
    with pytest.raises(DataContractError):
        prepare_crop(sample, CROP_SIZE, use_depth=False)


def test_prepare_crop_depth_required_rejects_none(make_sample: SampleFactory) -> None:
    sample = replace(make_sample(), depth_path=None)
    with pytest.raises(DataContractError, match="depth path"):
        prepare_crop(sample, CROP_SIZE)
