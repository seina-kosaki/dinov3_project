"""configs/default.yaml と環境変数から実行設定を読み込む。

責務:
    環境・運用で変わる値（入出力パス、データセット版、モデル、cropサイズ、depthのmask有無）を型付きで提供する。
    固定値は担わず、constants.py に置く。

処理の流れ:
    環境変数（DINOV3_ 接頭辞）を優先し、無い項目を YAML から補って検証する。
    パスは設定ファイルの位置を基準に絶対パスへ解決する。

関連ファイル:
    constants.py、configs/default.yaml、src/main.py。

設計意図:
    方針どおり pydantic-settings で読み込み、起点を引数なしで実行できるようにする。
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from dinov3_pipeline.common.constants import (
    CONFIG_DIR,
    DEFAULT_CONFIG_PATH,
    ENV_PREFIX,
    PRETRAIN_NORMALIZATION,
    SAFE_NAME_PATTERN,
    SUPPORTED_MODEL_NAMES,
)


class SessionTarget(BaseModel):
    """入力対象とする日付と、必要に応じたsession ID。"""

    model_config = ConfigDict(extra="forbid")

    date: str
    session_id: str | None = None
    session_ids: list[str] | None = None

    @field_validator("date")
    @classmethod
    def _check_date(cls, value: str) -> str:
        """存在する暦日をYYYY-MM-DD形式で受け付ける。"""
        try:
            parsed_date = date.fromisoformat(value)
        except ValueError as error:
            raise ValueError("dateは実在するYYYY-MM-DD形式で指定する") from error
        if parsed_date.isoformat() != value:
            raise ValueError("dateは実在するYYYY-MM-DD形式で指定する")
        return value

    @field_validator("session_id")
    @classmethod
    def _check_session_id(cls, value: str | None) -> str | None:
        """session IDを単一の安全なディレクトリ名に制限する。"""
        if value is not None and (
            not value.strip()
            or value in {".", ".."}
            or "/" in value
            or "\\" in value
            or "\x00" in value
        ):
            raise ValueError("session_idは空でない単一のディレクトリ名で指定する")
        return value

    @field_validator("session_ids")
    @classmethod
    def _check_session_ids(cls, values: list[str] | None) -> list[str] | None:
        """複数指定が空でなく、安全なsession IDだけを含むことを確認する。"""
        if values is not None:
            if not values:
                raise ValueError("session_idsは1件以上のsession IDを指定する")
            for value in values:
                cls._check_session_id(value)
        return values

    @model_validator(mode="after")
    def _check_session_target_fields(self) -> SessionTarget:
        """単数指定と複数指定を同じ条件に併記しない。"""
        has_both_session_fields = {"session_id", "session_ids"}.issubset(self.model_fields_set)
        if has_both_session_fields:
            raise ValueError("session_idとsession_idsは同時に指定できない")
        return self


# 学習メモ: BaseSettingsを継承すると、型付きの設定項目を環境変数や設定ファイルから読み込み検証する。
# 自分で各ファイルを読み込んで型変換する代わりに、Pydanticにその処理を任せるために使う。
class Settings(BaseSettings):
    """実行設定。モデルとcropサイズは設定だけで切り替えられる。

    Note:
        dataset_version が None の場合、実行起点が入力取得後に連番を予約する。
        crop_size がモデルの patch size で割り切れるかは、モデル読込後に抽出器が検証する。
    """

    # 学習メモ: SettingsConfigDictはPydanticの設定を型付きで指定する。通常の辞書でも書けるが、設定名の補完を得るために使う。
    # YAMLの場所、環境変数の接頭辞、余分な項目や生成後の変更の扱いをここで決める。
    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        yaml_file=DEFAULT_CONFIG_PATH,
        yaml_file_encoding="utf-8",
        extra="forbid",
        frozen=True,
    )

    # 学習メモ: 型注釈が設定値の型を示し、Field(...)で既定値や追加条件を指定する。
    # 単純な項目は注釈だけで定義し、正の値や名前形式などの条件がある項目にFieldを使う。
    data_root: Path
    delivery_root: Path
    targets: list[SessionTarget] | None = None
    dataset_version: str | None = Field(default=None, pattern=f"^{SAFE_NAME_PATTERN}$")
    model_name: str
    pretrain_dataset: str
    device: str | None = None
    crop_size: int = Field(gt=0)
    use_depth: bool = True
    mask_depth: bool
    mask_rgb_background: bool
    sqlite_timeout_seconds: float = Field(gt=0)

    @model_validator(mode="after")
    def _check_targets(self) -> Settings:
        """省略は許可し、明示されたtargetsは空でないことを確認する。"""
        if self.targets is None and "targets" in self.model_fields_set:
            raise ValueError("targetsを指定する場合は1件以上の条件を設定する")
        if self.targets is not None and not self.targets:
            raise ValueError("targetsを指定する場合は1件以上の条件を設定する")
        return self

    # 学習メモ: @field_validator(...)は検証関数を項目に登録するデコレータ。
    # 関数呼び出しで書くならfield_validator(...)(関数)となり、設定生成時に自動検証するために使う。
    @field_validator("data_root", "delivery_root")
    # 学習メモ: @classmethodは設定クラスをclsとして受け取る（method = classmethod(method)の短縮形）。
    @classmethod
    def _resolve_from_config_dir(cls, value: Path) -> Path:
        """相対パスを設定ディレクトリ基準の絶対パスへ解決する。

        Args:
            value: 設定値のパス。

        Returns:
            絶対パス。絶対パスで指定された場合はそのまま返る。
        """
        # 実行ディレクトリに依存せず同じ場所を指すよう、設定ファイル基準で解決する
        return (CONFIG_DIR / value).resolve()

    @field_validator("model_name")
    @classmethod
    def _check_model_name(cls, value: str) -> str:
        """公式のViTエントリ名以外を拒否する。

        Args:
            value: 設定されたモデル名。

        Returns:
            検証済みのモデル名。

        Raises:
            ValueError: 未対応のモデル名の場合。
        """
        if value not in SUPPORTED_MODEL_NAMES:
            raise ValueError(f"model_nameは{SUPPORTED_MODEL_NAMES}のいずれかである必要がある: {value}")
        return value

    @field_validator("pretrain_dataset")
    @classmethod
    def _check_pretrain_dataset(cls, value: str) -> str:
        """正規化統計を持つ事前学習データ以外を拒否する。

        Args:
            value: 設定された事前学習データ名。

        Returns:
            検証済みの名前。

        Raises:
            ValueError: 未対応の場合。
        """
        if value not in PRETRAIN_NORMALIZATION:
            raise ValueError(f"pretrain_datasetは{tuple(PRETRAIN_NORMALIZATION)}のいずれかである必要がある: {value}")
        return value

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,  # noqa: ARG003 - overrideの引数名を保持し、dotenvは採用しない
        file_secret_settings: PydanticBaseSettingsSource,  # noqa: ARG003 - overrideの引数名を保持し、secret sourceは採用しない
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """引数・環境変数・YAMLの順に優先して設定を合成する。

        Args:
            settings_cls: 設定クラス。
            init_settings: コンストラクタ引数。
            env_settings: 環境変数。
            dotenv_settings: 使用しない。
            file_secret_settings: 使用しない。

        Returns:
            優先度の高い順の設定ソース。
        """
        # 先に並べた読み込み元ほど優先する。dotenvとsecretは返さないため、この設定では読み込まない。
        return (init_settings, env_settings, YamlConfigSettingsSource(settings_cls))


def load_settings(**overrides: Any) -> Settings:
    """設定を読み込む。引数は主にテストで上書きに使う。

    Args:
        **overrides: 上書きする設定値。

    Returns:
        検証済みの設定。

    Raises:
        pydantic.ValidationError: 設定値が不正な場合（ValueError のサブクラス）。
    """
    return Settings(**overrides)
