# depth入力の任意化仕様

## 目的と状態

depthを任意入力にし、depthの有無によらず有効なRGB・maskからDINOv3推論とCNN bundle／debug出力を行えるようにする。depthを有効にする場合は、選択対象の承認済みデータすべてにdepthがあることを推論前に確認する。

本書のdepth任意化は実装済み。関連する自動テストで検証し、実データ・実モデルによるユーザーの手動確認は未実施である。

[固定サイズcropの黒パディング](fixed_crop_black_padding.md)は実装済み・手動確認待ち。depth無効時の非読込・非保存・SQL NULLを維持し、有効時の画像外depthは0とする。

## 設定

`configs/default.yaml`に真偽値`use_depth`を追加し、既定値を`true`とする。既存の環境変数命名規則に従い、`DINOV3_USE_DEPTH`で上書きできる。ほかの設定と同じく、設定値は`Settings`を通して利用する。

これは任意化時の設定方針であり、現在のYAMLにはユーザーが`false`を設定している。`Settings`のフィールド既定値は`true`のまま。

## 入力・出力と動作

入力は既存の選択対象（`targets`または全入力）に含まれるsession DBの`is_dino_ready=1`行、各行のRGB・mask・depth path、および`use_depth`設定である。出力は既存のDINO特徴量、CNN bundle、debug成果物とする。

| `use_depth` | 入力検証と処理 | 出力 |
|---|---|---|
| `false` | depth pathが空・NULL、または実ファイルがなくても、RGB・maskが有効なら処理を継続する。depth pathがありファイルが存在しても、depthを読込・crop・処理しない。 | DINO推論とCNN bundle／debug生成を継続する。depth cropと元depth画像を出力しない。CNN SQLiteの`samples.depth_path`と`samples.original_depth_path`列は残し、値はSQL `NULL`とする。 |
| `true`（既定） | 選択対象のすべての`is_dino_ready=1`行を事前確認する。RGB・mask等のほかの入力検証に通った行だけに確認範囲を狭めない。1件でもdepth pathが空・NULL、または実ファイルがなければ、対象全体をモデル読込・推論開始前にエラー終了する。depthなし行だけを除外して続行する動作は採用しない。 | 全対象のdepthが有効な場合に限り、既存どおりdepth cropと元depth画像を含めて出力する。既存の画素値・mask処理を維持する。 |

`use_depth=false`では`mask_depth`をdepth処理に適用しない。`use_depth=true`では従来どおり`mask_depth`に従う。

## 診断と制約

- 選択対象に`is_dino_ready=1`行が0件の場合と、承認済み行はあるが入力不備等で有効な入力がない場合を、別の原因が分かるログにする。
- `use_depth=true`のdepth不足では、対象のsession・imageと不足理由（pathが空／NULL、または実ファイルなし）を明示する。depth不足の全体エラーを、単に「有効な入力がない」とだけ報告しない。
- 承認済み行の入力不備が`loaded.issues`等に記録されている場合は、その原因をログへ反映する。汎用的な「有効な入力がない」という案内だけで、個別の不備を隠さない。
- depth必須の全件事前確認は、モデル読込・推論開始より前に完了させる。
- 任意化するのはdepthだけである。RGB・maskの検証、承認状態の検証、既存のcrop・入力条件は緩和しない。
- `use_depth=false`でもDINOv3の入力は既存どおりRGBとmaskに基づく。depthをDINOv3入力へ追加する仕様ではない。
- SQLiteのdepth列は削除せず、`use_depth=false`時のNULLを許す。`use_depth`をCNN metadata等へ追加する合意はない。

## 主な責務

- `configs/default.yaml`、`dinov3_pipeline/settings.py`: 設定の既定値と環境変数上書き。
- `dinov3_pipeline/data_loading/session_repository.py`: 承認済み行の入力検証と、depth有効時の全件事前確認に必要な診断情報。
- `dinov3_pipeline/data_loading/preprocessing.py`、`usecase/sample_processing.py`: depth無効時にdepthを開かず、RGB・mask処理と推論を継続。
- `saving/cnn_bundle_exporter.py`: depth無効時のdepthファイル非出力と、2つのdepth path列へのSQL `NULL`保存。
- `src/main.py`: 有効な承認済み入力がない場合の原因別ログ、およびモデル読込前の失敗制御。

これは変更責務の案内であり、実装や新しいクラスの追加を要求するものではない。

`ReadySample.depth_path`と`CroppedInputs.depth`は`None`を許容する。Repositoryは`SampleLoadResult`に承認済み行数`ready_count`とdepth事前確認の不備`depth_issues`を返す。実行起点は個別の`issues`をログへ出し、depth有効時に`depth_issues`があれば採番・モデル読込より前に全体を終了する。depth無効時はRepositoryがdepth pathを解決せず`None`を渡し、cropとexportも`use_depth`に従ってdepthを処理しない。

## 受け入れ条件

1. `use_depth`の既定値が`true`で、`DINOV3_USE_DEPTH`で上書きできる。
2. `false`でdepth pathが空・NULLまたはファイルなしでも、有効なRGB・maskがあればDINO推論、CNN bundle、debug生成が成功する。
3. `false`ではdepthが存在する入力も含め、depthを読み込み・crop・保存しない。SQLiteの`samples.depth_path`と`samples.original_depth_path`がSQL `NULL`である。`mask_depth`は適用しない。
4. `true`で全件depthなし、およびdepthあり／なしの混在のどちらも、モデル読込・推論前に全体エラーとなる。ログには対象session・imageと不足理由を含める。
5. `true`で全件depthが有効なら、従来のdepth出力画素値と`mask_depth`動作を維持する。
6. 承認済み行0件と、承認済み行があるがdepth不足・その他入力不備の場合を、原因が区別できるログにする。既知の入力issueが汎用ログだけに置き換わらない。
7. RGB・mask・承認状態の検証は維持し、depth任意化によって緩和しない。
