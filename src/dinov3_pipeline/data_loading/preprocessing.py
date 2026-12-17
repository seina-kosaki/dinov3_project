"""RGB・depth・maskのcrop処理を定義する。"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from dinov3_pipeline.common.constants import DEPTH_BACKGROUND, MASK_FOREGROUND, RGB_BACKGROUND
from dinov3_pipeline.common.models import DataContractError, ReadySample


@dataclass(frozen=True)
class CroppedInputs:
    """学習や保存に使うRGB・mask・depthのcropを格納する。

    Attributes:
        rgb: RGB modeのcrop画像。
        mask: 前景を255、背景を0にしたcrop mask。
        depth: crop範囲のdepth画像。
        crop_box: 元画像中のcrop範囲。
    """

    rgb: Image.Image
    mask: Image.Image
    depth: Image.Image | None
    crop_box: tuple[int, int, int, int]


def prepare_crop(
    sample: ReadySample,
    crop_size: int,
    mask_depth: bool = True,
    mask_rgb_background: bool = True,
    *,
    use_depth: bool = True,
) -> CroppedInputs:
    """前景maskを中心に合わせた固定サイズ crop を作成する。

    Args:
        sample: 原画像とmask・depthの所在を持つ承認済みサンプル。
        crop_size: 収める正方形 crop の1辺の長さ。
        mask_depth: True のとき depth の背景領域を 0 にするかどうか。
        mask_rgb_background: True のとき RGB の背景領域を 0 にするかどうか。

    Returns:
        RGB・mask・depth の crop と、元画像中の crop 範囲を返す。

    Raises:
        DataContractError: crop のサイズが不適切な場合や mask が空の場合。
    """
    rgb, raw_mask, depth = _open_modalities(sample, use_depth)

    # mask の前景を 1、背景を 0 に正規化して crop と合成の境界を揃える。
    mask = raw_mask.point(lambda value: MASK_FOREGROUND if value > 0 else 0)
    crop_box = _centered_crop_box(mask, rgb.size, crop_size, sample.sample_id)

    cropped_mask = mask.crop(crop_box)
    cropped_rgb = rgb.crop(crop_box)
    if mask_rgb_background:
        cropped_rgb = Image.composite(
            cropped_rgb,
            Image.new("RGB", (crop_size, crop_size), RGB_BACKGROUND),
            cropped_mask,
        )
    cropped_depth = None
    if depth is not None:
        cropped_depth = depth.crop(crop_box)
        if mask_depth:
            cropped_depth = Image.composite(
                cropped_depth,
                Image.new(depth.mode, (crop_size, crop_size), DEPTH_BACKGROUND),
                cropped_mask,
            )
    return CroppedInputs(cropped_rgb, cropped_mask, cropped_depth, crop_box)


def _open_modalities(sample: ReadySample, use_depth: bool) -> tuple[Image.Image, Image.Image, Image.Image | None]:
    """RGB・mask・depthの3画像を入出力契約に合わせて読み込む。

    Args:
        sample: 画像ファイルのpathを持つ承認済みsample。

    Returns:
        RGB、8-bit grayscale mask、depth画像。

    Raises:
        DataContractError: ファイルを開けない場合、または画像寸法が一致しない場合。
    """
    depth = None
    if use_depth and sample.depth_path is None:
        raise DataContractError(f"depth pathがない: {sample.sample_id}")
    try:
        with Image.open(sample.rgb_path) as source:
            rgb = source.convert("RGB")
        with Image.open(sample.mask_path) as source:
            mask = source.convert("L")
        if use_depth and sample.depth_path is not None:
            with Image.open(sample.depth_path) as source:
                depth = source.copy()
    except OSError as error:
        raise DataContractError(f"RGB・mask・depthを開けない: {sample.sample_id}") from error
    if rgb.size != mask.size:
        raise DataContractError(f"RGB・maskの寸法が一致しない: {sample.sample_id}")
    if depth is not None and rgb.size != depth.size:
        raise DataContractError(f"RGB・mask・depthの寸法が一致しない: {sample.sample_id}")
    return rgb, mask, depth


def _centered_crop_box(
    mask: Image.Image,
    image_size: tuple[int, int],
    crop_size: int,
    sample_id: str,
) -> tuple[int, int, int, int]:
    """前景bboxを中心に置くcropの左上・右下座標を計算する。

    Args:
        mask: 前景を0以外で表したmask画像。
        image_size: 元画像の幅と高さ。
        crop_size: cropの1辺の長さ。
        sample_id: エラーメッセージに含めるsample ID。

    Returns:
        左上と右下のpixel座標。

    Raises:
        DataContractError: maskが空、または前景bboxがcropに収まらない場合。
    """
    bounds = mask.getbbox()
    if bounds is None:
        raise DataContractError(f"maskに前景画素がない: {sample_id}")
    left_bound, top_bound, right_bound, bottom_bound = bounds
    if right_bound - left_bound > crop_size or bottom_bound - top_bound > crop_size:
        raise DataContractError(
            f"対象maskが設定crop_sizeに収まらない: {sample_id}, "
            f"crop_size={crop_size}, foreground_width={right_bound - left_bound}, "
            f"foreground_height={bottom_bound - top_bound}"
        )
    width, height = image_size
    if width >= crop_size:
        left = min(max((left_bound + right_bound - crop_size) // 2, 0), width - crop_size)
    else:
        left = -((crop_size - width) // 2)
    if height >= crop_size:
        top = min(max((top_bound + bottom_bound - crop_size) // 2, 0), height - crop_size)
    else:
        top = -((crop_size - height) // 2)
    return left, top, left + crop_size, top + crop_size
