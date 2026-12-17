# 固定サイズcropの黒パディング仕様

## 目的・状態

カメラ変更後の大きな前景を固定サイズのまま扱い、元画像の一辺がcropより短い場合も不足部分を埋める。本仕様は**実装済み・手動確認待ち**。関連する自動テストで座標・画素・保存契約を検証する。

## 入力・出力と制約

- 入力は承認済みsampleのRGB・mask、`use_depth=true`時のdepth、および設定の`crop_size`、`use_depth`、`mask_depth`、`mask_rgb_background`。元ファイルのRGB・maskは同寸法、depth有効時はdepthも同寸法とする。例の1400×1000はmaskファイル寸法ではなく前景bbox寸法。
- 出力は各有効画像の共通座標による`crop_size × crop_size`画像、元画像座標のcrop box、既存のDINO特徴量とCNN bundle。元ファイルおよびbundle内の元画像コピーは変更しない。
- 常に設定値を使い、動的拡張・resizeはしない。`configs/default.yaml`の`crop_size`は**1440**（1408ではない）。`use_depth: false`など既存の手動設定を保持し、環境変数による既存の設定上書きも維持する。
- `Settings`の正数検証と、モデル読込後の抽出器による実際のpatch sizeに対する寸法検証を維持する。1440は16の倍数であり、patch size 16の場合、5種類の特徴mapはいずれも空間形状90×90のHWCとなる。

## crop位置と画素

maskを二値化し、前景bboxを終端非包含の`[b1, b2)`として求める。空maskとbboxの幅または高さが`crop_size`を超える場合は従来どおり`DataContractError`とし、前景を切り落とさない。画像寸法不一致、承認・原本検証等の既存拒否条件も維持する。

各軸で独立に、元画像の長さを`n`、crop辺長を`s`とし、開始座標を次で決める。`//`は負数も含めた床除算。

1. `n >= s`: 従来どおり `start = min(max((b1 + b2 - s) // 2, 0), n - s)`。
2. `n < s`: 元画像全体が入るよう `start = -((s - n) // 2)`。不足が奇数なら余分な1画素は右または下に置く。

終端は各軸で`start + s`。同一boxをRGB・mask・有効時depthに適用し、元画像外はRGB `(0,0,0)`、mask `0`、depth `0`で埋める。元画像内はresizeせず、通常のmask背景処理以外では画素値を保つ。depthのmodeとfloat値も維持する。

`mask_rgb_background`および`mask_depth`の既存の挙動は変更しない。どちらがfalseでも画像外のpaddingは0。`use_depth=false`ではdepthを読み込まず保存せず、SQLiteの2つのdepth pathはSQL `NULL`のままとする。

例：元画像1440×1080、前景bbox 1400×1000、`crop_size=1440`の場合、boxは`(0,-180,1440,1260)`。出力は1440×1440で、上下180画素が0、前景はすべて残る。

## CNN契約と責務

`samples.crop_box_json`は従来の整数4キー`x1/y1/x2/y2`、元画像左上原点、終端非包含のまま、負の開始座標または元画像寸法を超える終端を許す。出力画素`(u,v)`は元画像座標`(x1+u,y1+v)`に対応し、画像外を0とする。既存の背景mask設定を適用すれば、元画像コピーとこの座標からpadding込みcropを再現できる。新しい列・metadataは追加しない。詳細は[CNN出力契約](contracts/cnn_delivery.md)。

- `data_loading/preprocessing.py`: 各軸の座標決定、全modalityの固定サイズcropと0埋め。`CroppedInputs.depth`は引き続き任意、`crop_box`は4整数。
- `saving/cnn_bundle_exporter.py`: 固定画像寸法とboxの整数・辺長を検証し、負開始座標を許容する。JSON保存・元画像コピー・既存schemaを維持する。
- `usecase/sample_processing.py`、`dinov3/extractor.py`、`settings.py`: 既存の検証・推論・設定の連携と特徴map寸法を維持し、黒パディング実装による変更は不要。

## 受け入れ条件・実装時のテスト

1. 1440×1080画像と1400×1000前景bboxを1440正方形にし、上記box、0埋め、前景・元画素を確認する。
2. 片軸・両軸不足、奇数不足、画像端の前景について座標とRGB・mask・depth画素の対応を確認する。収まる軸は従来の位置を保ち、両軸とも収まる場合は従来画素も維持する。
3. 前景bbox超過・空mask・画像寸法不一致・承認／原本不正は従来どおり拒否する。
4. depth有効時はmodeとfloat値、両mask設定と0埋めを確認する。depth無効時は読込・保存を行わず、SQLite両pathはNULL。
5. SQLiteのboxと元画像コピーから、背景mask設定を考慮してpadding込みcropを再現でき、固定crop寸法と特徴map形状が整合する。原本とそのコピーは変更されない。
6. `tests/test_preprocessing.py`、`test_cnn_bundle_exporter.py`、`test_sample_processing.py`、`test_settings.py`、`test_dinov3_extractor.py`の関連テストを追加・更新し、既存の拒否・depth無効・設定・patch検証も維持する。

設定テストは`Settings`のフィールド既定値`true`とYAMLのユーザー値`use_depth: false`を区別して確認し、ユーザー値を戻さない。実GPU・実モデルのメモリ負荷と実データの目視確認は手動確認で行う。

未解決のユーザー質問はない。
