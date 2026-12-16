# エッジ実装進捗

## 依存導入の簡素化（2026-12-12）

- GPU用フックは公式APTの `cuda-toolkit-12-8` を使用する。クリーンNobleの比較ビルドでToolkit 12.8.2、MMCV CUDA拡張、前処理テスト9件、Reliable・Best Effort各99件の入力と5件の実推論結果を確認した。MMAction2はpipのGit editable指定で導入できることを別コンテナで確認した。
- Pi用フックのHailoRTは、同じユーザー空間ファイルをdebから直接抽出し、wheelを公式URLからpipで取得する。対象35ファイルのハッシュと主要ファイルのモードを照合した。Pi・EdgeRMのイメージビルドと実機動作は未検証。
- CUDAの診断用オプションとパスの手動設定を削除した。APTが選ぶ `/usr/local/cuda` からPyTorchのCUDA拡張をコンパイルし、GPUでロードできることを確認した。decordの再梱包、`pip check`、Livoxドライバの固定SHA取得も個別に再確認した。

## Piイメージの依存解決（2026-12-12）

- 通常ROS版は自作パッケージとドライバのmanifestをrosdepで解決する。RealSenseのmanifestにないCMake依存はAPTで指定し、RSUSBが無効なJazzy配布SDKの代わりに固定済みRSUSB版を構築する。Livoxは公式Jazzy手順のソース構築を使う。
- 両リポジトリのPi用フックを同じ内容にそろえた。DockerビルドとPi実機検証は未実施。EdgeRM実機向けは、提供元の依存解決で標準版librealsenseが混入せず、RSUSB版にリンクすることを確認する。

## オフロード通信量の簡易比較（2026-11-10）

- 実装/設計変更なしでCLI hz/bwを各約20秒測定。圧縮プラグイン未導入のため既存OpenCVの一時Publisher（JPEG品質90）を使用し、終了済み。
- 平均ROSサイズ: RGB921672 bytes、JPEG83982.68 bytes、Pose521.76 bytes。Pose測定窓は検出候補2–3件。共通10Hzの生RGB比でJPEG90.888%、Pose99.943%削減。
- 比較中の本番最終出力は約9.993Hzで継続。実回線性能・詳細最適化は対象外。[条件・コマンド・実測と換算表](offload_bandwidth_comparison_2026-11-10.md)へ記録。既存ローカル変更を保持。

## 10Hz未達の原因調査とDDS共有メモリ設定（2026-11-10）

- ノード内部の一時計測でPose約33–35ms、ROI約4–6ms、ATS後Publish約2–3msを確認。計算処理より前のRGB配送で件数減少が起きていた。
- 既定SHM512KiBはVGA RGB8 payload921600 bytesより小さい。4MiBへ拡大で最終約9.67Hzへ改善、同じtransport構成で512KiBへ戻すとATS約5–6Hzへ再低下。共有メモリ容量不足が主因と判断。
- Fast DDS XMLを追加、参加者SHM16MiB・コンテナ/dev/shm256MiBをComposeへ設定。QoS・ATS・集約・モデル仕様は維持。イメージ再ビルドなし。既存ローカル差分を保持。
- 一時計測コードを外した通常ノードで約60秒、ATS/Pose/ROI/最終それぞれ600件、最終9.999Hz、600/600元stamp一致、重複0。通常ROSは稼働継続。長時間安定性・精度・EdgeRM通信は未確認。
- [調査と比較条件](pipeline_10hz_investigation.md)。ログ例外修正はPythonソースの問題であり、Dockerビルド処理の不具合ではないことも説明。

## RGB解像度640×480への変更と再確認（2026-11-10）

- ユーザー指示でedge.yamlを640×480へ変更しREADMEを更新。D455/Poseの入力寸法を統一、30fps/RGB8とHEF640×640は維持。既存ローカル変更を保持。
- bind mountの設定を使って通常ROSコンテナを再起動。今回ビルドなし。実profileとPoseパラメータを照会確認。
- 約60秒で実画像1798枚/29.943Hz、最終349件/5.823Hz。全件PairInfoと元stamp一致、重複なし、COCO17/BBox/score数値形式エラー0。画像追加購読ありの測定であり、持続10Hzは未達。
- 画像購読なしの再測定は約30秒205件/7.005Hz、全件stamp一致・重複なし。前回と比較して明確な性能改善は未確認。640×480の通常ROS全系を稼働継続。
- [詳細記録](pi_validation_2026-11-10.md)。ログ例外修正の所属はfall_detection_edgeのcommon.py（Console.show）。

## Pi実機でのD455復旧・実画像推論・通常ROS全系確認（2026-11-10）

- ユーザーの明示許可とsudo/Docker権限を確認して実機作業。D455のuvcvideo interfaces一時unbind後、同じ1280×720/30fps/RGB8設定で画像受信成功。競合の詳細原因と再起動時の手動操作不要化は未解決。
- 実画像60秒で597回のHailo推論、COCO17/BBox/scoreの数値契約エラー0、中央値31.978ms。Livox実点群・tag uint8も確認。
- 全系のConsole INFO/WARN切替でrclpy例外が再現。common.pyの呼出し位置を分離する最小修正を行い、実rclpy回帰確認と全系受信を実施。元イメージを別タグ保存し、common.py COPYだけの追加層で通常ROSタグを更新。依存・SDK・ROSの再ビルドなし。
- 約30秒で最終215件、7.216Hz、全件元stampペア一致、重複なし、slop範囲内。通常ROSパイプライン成立を確認したが持続10Hzは未達。サービス通信・精度・長時間負荷は未確認。
- [測定条件と結果](pi_validation_2026-11-10.md)を追記。旧検証コンテナは停止保持し、通常ROS全系はブリッジ無効で稼働中。既存Compose差分などを保持。今回は実機検証と修正ファイルのみのDocker層作成を実施したため、下記の未実施記述は過去段階の履歴。

## D455画像配信のソース調査（2026-11-10）

- ユーザー報告のHailo認識/HEFロード/単色実推論48.2ms成功を受領。過去のHailo初期化失敗記録は履歴として保持し、実RGB推論/全系成立とは区別する。
- 固定RealSense wrapper/SDKとJazzy hzのソースを閲覧。起動完了・Publisher存在は実画像配信の証拠ではなく、画像Publishに購読者数の条件がある。報告のReliable/Transient LocalとhzのBest Effort/Volatileは、この2項目では非互換でない。USB制御転送警告だけから画像停止の原因を断定しない。
- [D455調査手順](d455_image_delivery_investigation.md)を追加。現在のlcfall-d455-testの割当/起動引数/既存ログと、同コンテナ内画像・CameraInfo受信を最初のPi確認として分離。現設定は変更せず、結果に応じてUSB・画像Publish・DDSを切り分ける。
- 原因未確定。既存ローカル差分を保持し、進捗への追記と新規調査文書だけを作成。今回はビルド・テスト・ROS/Docker実行・Piハードウェア操作を実施していない。再ビルド不要。

## Pi実機の通常ROS起動確認（2026-11-10、明示許可後）

- ユーザーのビルド完了報告と通常ROS実コンテナ検証の許可を受け、既存イメージをブリッジ無効で起動。
- D455のRGBプロファイル開始、Livox初期化、静的TF発行をログ確認。PoseはHailo open errno 6で失敗し、全系停止。ホストCLIでも再現。
- Hailoドライバ再読込と対象PCIe resetを試行したが復旧未確認。最終メッセージ受信・実推論・全系10Hzは未確認。Livox終了時exit -11も記録。
- 今回の実測条件・結果は [Pi起動確認記録](pi_validation_2026-11-10.md)。以下の「未実施」は各過去段階の履歴として保持する。

2026-11-10 / `feature/edge-pipeline`。正本: [設計v2.6](edge_pipeline_design_v2.6.md)（変更なし）。

**Implementation complete; tests/build/hardware validation NOT RUN**

## 完了した実装段階

1. AGENTS、設計、実装計画を読了。`oc-demo`の同期ノード、LiDARユーティリティ、Launch、Dockerをソース参照。旧来の1人選択・256点化・GPU分類は移植しないと整理。
2. `fall_detection_msgs`に確定どおり4 msg＋SendSynchronizedFrame.srv、ament_cmake定義を追加。
3. `sync_node`にraw RGB/LiDAR ATS（10件/0.0167秒）、元stamp維持、3経路出力、driver別QoS、入力不正/同期停止のコンソール表示を実装。
4. `lidar_preprocess_node`に元時刻の非待機TF照会、前方ROI、XYZ float32＋対応するtag uint8のみの出力を実装。行padding/エンディアン対応、0点正常出力、TF/契約失敗の未出力を区別。
5. `pose_estimation_node`にROS Image→RGB→letterbox→Python/HailoRT vstreams→元画素座標の全人物COCO17/BBox/scoreを実装。欠損三値NaN/部分NaN・Inf拒否、正常0人/推論失敗未出力を区別。HEF manifest、raw-head decoderと実HEF専用decoderの境界を用意。
6. `frame_publisher_node`に3入力任意順、整数ns完全一致、完成即Publish、各入力10件・単調時計1秒TTL、容量超過最古破棄、重複と退役stampの有界管理を実装。
7. `topic_to_service_bridge_node`に非同期call_async、最大2要求・最新1待機、0.5秒単調期限、非再送、rclpy pending解放を実装。任意EdgeRM bindingはこの1サービス型だけを扱い、通常ROSへの暗黙fallbackなし。
8. 5ノード/ドライバ/静的TFのLaunch、ROS設定、Pi ARM64単一Dockerfile/Compose、配布物とmodelの入力仕様、READMEを追加。旧GPUアプリ・型・可視化・ROIツール・検証コンテナ・自動セットアップ/実行スクリプトをfeatureブランチ内で削除。Livox JSONと既存data除外は保持。
9. [設計対照レビュー](design_to_code_review.md)をソース閲覧のみで実施。[Pi引継ぎ](pi_validation_handoff.md)に依存/不足情報/将来の検証項目を分離。設計・計画・AGENTSと保護ブランチは未変更。

## 実装判断・参照

- パラメータは起動時適用。ROI/TFの設定変更は全系再起動で反映。既存TFがある場合は専用publisherを無効化する。
- 内部QoSは確定値。driver購読Best Effort、実入力トピック、サービス名、重複履歴256キー、表示周期は実装仮値。設計の承認値として追加決定していない。
- 待機時間は単調時計。センサstampとPi壁時計の同一エポックを仮定した破棄条件は採用しない。起動時は空のVolatile状態、異常終了時は全系停止。完全な再起動epoch識別は現行メッセージにないため、残留挙動はPi確認事項。
- 隣接に`fall-collection`というディレクトリはなかった。`/Users/sunsun/LCFall/Dockerfile.sensor`も閲覧しJazzy/Livox構築の参考とした。同ファイルはapt RealSenseの参照であり、RSUSB設定がそこにあったとは扱わない。新DockerfileでRSUSB版ソース構築を記述。
- `/Users/sunsun/robot-agent-edgerm/src/multimodal_robot_middleware/`と`robot_agent/agent_node.py`の型別EdgeRM binding/APIをソース参照した。今回のoptional bindingは同じ形だが、ARM64で利用可能/動作済みという証拠ではない。
- HailoRT接続は[公式Python bindingソース](https://github.com/hailo-ai/hailort/blob/master/hailort/libhailort/bindings/python/platform/hailo_platform/pyhailort/pyhailort.py)のvstream APIを参照。バージョン/ABI適合は未確認。
- 旧ファイル削除を含む一括編集コマンドは自動承認レビューで拒否され、実行されなかった。新規編集と対象を明示した`git rm`に分け、許可されたソース整理を完了した。

## 不足情報・Piでのみ解消する項目

**requires Pi verification**:

- HailoホストPCIe driver/runtime deb/Python3.12 ARM64 wheelの一致。バイナリ配布物は未提供。
- YOLOv8m-Pose HEF/manifestの実入出力、人物選択/NMS、欠損表現、量子化、座標復元。実HEF次第で専用decoderの追加が必要。
- EdgeRM改変版Jazzy ARM64ベース、開発ライブラリ、サービス登録、URL/runtime名、同時要求とpending解放。標準JazzyにEdgeRMは含まれず、実環境の準備は未実施。
- 各ドライバの固定リビジョン、Dockerビルド依存、D455 RGBのみ1280×720×30、tag uint8、実topic/QoS/frame_id、元stampの時計整合。
- デバイス/GID、Livox IP、静的TF(0,0,0.85)m / RPY(0,+25°,0)の校正、床基準・前方ROI、空結果伝送。
- 全系持続10Hz、CPU/温度/遅延/滞留、サービス期限境界と遅延応答、再起動残留、移動中の性能。

ビルド・テスト・構文検査・実行型lint・ノード起動・疑似データ・ベンチマーク・ハードウェア照会・インストール・配備は一切実施していない。コンパイル可能、10Hz達成、ハードウェア互換、production-readyとは主張しない。ユーザーがPi段階を開始し、明示的に検証を許可するまで停止する。

## Docker両環境対応のソース更新（2026-11-10）

- 前回の未コミット公式Middleware API移行（型別binding削除）を維持。今回の根拠は`Downloads/robot-agent-edgerm-main.zip`（commitコメント`be22bb43865e3aea8185929a00ef8800f35bfd93`）であり、旧ローカルリポジトリは再参照していない。
- 通常ROS専用DockerfileとUbuntu 24.04から改変Jazzyを構築するDockerfile.edgermを分離。Composeはedge/edge-edgermの1ファイル。EdgeRMのみprofileとBuildKit Secretを使用。
- build-tools.shのgit-cloneをSDK/driver/EdgeRMソース取得から実使用し、固定commit確認・submodule・専用cache内限定のreset/clean・tmpfs askpassを実装。認証情報をremote/ARG/ENVへ保存しない。colcon-buildはpackages-up-to、テスト無効、逐次パッケージと並列ジョブ数を管理。
- ros_entrypoint.shをルートへ統一し、旧docker/entrypoint.shと空になったdockerディレクトリを削除。両setup必須・読込失敗時停止・execを共通化。
- Launchに通信パラメータの明示上書きを追加し、Composeからmode/URL/runtime/verbose/service名をブリッジだけへ渡す。4ノードの処理、msg/srv、TF/ROI、bridge送信制御は変更していない。
- `.env.example`、`.dockerignore`、README、AGENTSの日本語完了報告を更新。以前のソースのみレビュー/Pi引継ぎにある旧bindingオプションと単一Docker切替の説明は過去時点の履歴であり、現行の構築説明はREADMEを優先する。
- 未解消: ZIPにEdgeRM本体とoptサブモジュールの中身はなく、GitHubの非公開ソース読出しも404。`src/rosdep-install.py`の内部実装/選択commitのパッケージ一覧は確認できない。参考と同じ呼出し方と存在guardを記述。公開manifestから画像・診断・PCL依存を整理し、不足時の固定ソース追加を記述したが、固定SHAとJazzy/ARM64適合は未選定。requires Pi verification。
- 後のPi項目: 両Dockerビルド、apt pinでの依存充足、Hailo/CPython ABI、センサ権限・時計・tag、Launch設定反映、通常ROS/EdgeRM通信とFuture解放、全系10Hzとメモリ/温度。今回もビルド・テスト・lint・構文チェック・ROS/Docker実行・疑似データ・ハードウェア検証・コミット・Pushは行っていない。ソース差分確認後に停止する。

## Docker静的レビュー指摘の修正（2026-11-10）

- 共通ログ設定をlocalドライバへ変更。max-size/max-fileは指定せず、両サービスに適用。READMEへlogs -fの操作例を追記。ROSノードのログ出力は未変更。
- image_commonはimage_transport/camera_info_managerと必要なcamera_calibration_parsersを個別確認。不足時に固定commitを取得し、追加側の既存同名パッケージ・不要パッケージをCOLCON_IGNOREで除外する。その他の補完リポジトリも同じ除外処理を適用し、追加後に一覧を更新する。
- 固定SHAは推測せず未設定を維持。非公開EdgeRM helperの実装・COLCON_IGNOREの扱い、選択commitの依存充足、両サービスのログ取得/ローテーションは requires Pi verification。ソース閲覧と編集・Git差分確認のみで、ビルド/テスト/lint/構文チェック/実行/コミット/Pushは未実施。

## Pi環境準備の調査（2026-11-10）

- ローカルとGitHubのfeature先頭が442477075621f0c5dc780a830b01e9f1947e318cで一致、開始時の作業ツリーはクリーン。pull/fetchや既存ソースの変更はしていない。
- docs/pi_environment_preparation.mdを作成。公式release/sourceとtagのcommit objectから、RealSense SDK v2.56.4/ROS wrapper 4.56.4、Livox SDK v1.3.1/driver 1.2.6の4 SHAを候補として.env.exampleへ反映。これは実機適合の確定ではない。
- EdgeRM非公開repoとhelperは今回もNot Found/404。ref/commitと追加5 source lockは未確定のまま。rclcpp_actionのCMake必須要求とEdgeRM targetsの照合、Livoxのrosbag2宣言依存、RealSense URL移転、NumPy ABIの確認点を報告し、Dockerfile自体は改修していない。
- Hailo-8用4.24.0と同版PCIe driver、Model Zoo v2.19.0をソース候補として整理。cp312 ARM64 wheel/debの実ファイルは未確認。公式HEF配布リンクとmanifest照合項目を記録したが、配布物取得・HEF読出し・Hailo/センサ照会はしていない。
- ビルド・テスト・lint・構文チェック・ROS/Docker実行・実機検証・インストール・コミット・Pushは未実施。調査・設定差分の閲覧後に停止する。

## Pi Dockerビルド前の依存修正（2026-11-10）

- 作業ブランチfeature/edge-pipelineを確認。前回調査の未コミット変更を保持し、両DockerfileのRealSense URLをrealsenseaiへ更新。選定済み4 SHAは変更していない。
- 固定RealSense CMakeのrclcpp_action必須要求とLivox ROS2 manifestのrosbag2実行時依存を公開ソースで確認。通常版は対応ROS deb、EdgeRM版はfork内の必須source targetsへ明示。rclcpp/rosbag2を別のstock coreから補完する変更はしていない。
- EdgeRMのrosdep helperへ渡す名前をcolconのpackages-up-to依存集合へ統一。追加sourceの重複を先に除外し、必要な推移依存の兄弟packageを残してから不要分へCOLCON_IGNOREを付ける。非公開helperの引数・除外挙動、forkの実依存と既存COLCON_IGNOREは未確認。
- 共通install-hailortを記述。将来のDockerビルドでdeb/wheelの版・ARM64/CPythonタグ・依存metadataを照合し、apt側Python依存を保持してpipをno-deps/no-indexに制限する。実deb/wheelが未提供なので対応版は固定せず、Hailo/NumPy/cv_bridge/OpenCVのnative ABIはrequires Pi verification。
- READMEと環境準備文書を更新。4処理ノード、ブリッジ送信制御、msg/srv、設計v2.6、Composeの2サービス構成は変更していない。
- ソースとGit差分の閲覧のみ。ビルド・テスト・lint・構文チェック・ROS/Docker実行・インストール・実機検証・コミット・Pushは未実施。Implementation complete; tests/build/hardware validation NOT RUN。次の指示まで停止する。

## HailoRT 4.23.0のビルド時自動取得（2026-11-10）

- ユーザー確認済みのPi 5 / Debian 13 ARM64 / HAILO8 / ホストPCIe driver・FW 4.23.0に合わせ、コンテナruntimeとcp312 ARM64 wheelを4.23.0固定。ホストは変更しない。
- Hailo公式コミュニティの配布案内と、指定dev-public.hailo.aiの2 URLへのHTTPS HEAD 200を確認。公開SHA256は投稿・HTTPヘッダから確認できず、固定値を推測していない。本体ダウンロード・metadata読出し・インストールは今回未実施。
- 共通install-hailortを固定HTTPS自動取得へ改修。取得失敗時は停止、リダイレクトもHTTPS限定、別版・ミラーへのfallbackなし。deb/wheelの版がともに4.23.0であること、ARM64/CPythonタグ・依存metadataの照合とpipのno-deps/no-indexを維持。終了trapで一時ファイルを削除する。
- 両DockerfileからartifactsのCOPYとHAILORT_DEB/HAILORT_WHEELのARGを削除。通常版にcurlを明示追加。Composeと.env.exampleから旧2変数を撤去。README・環境準備文書・artifactsの説明を更新し、HEF/manifestは引き続き別途準備と明記。
- 4処理ノード、EdgeRM API、ブリッジ送信制御、msg/srv、設計v2.6、2サービス構成は未変更。native ABI、実HEF互換、実通信・Future管理・全系10Hzはrequires Pi verification。
- 今回は公開配布先の調査・ソース編集・静的差分確認のみ。ビルド・テスト・lint・構文チェック・ROS実行・Pi操作は未実施。コミット・Pushは今回のユーザー指示に従って行い、その後停止する。

## YOLOv8m-Pose HEFの自動配置とmanifest調査（2026-11-10）

- feature/edge-pipeline、開始時クリーンを確認。HailoRT 4.23.0とDebian 13 ARM64ホストのdriver/FW 4.23.0は維持。
- 公式Hailo Apps対応表でRT 4.23.x→Model Zoo v2.18.0を確認。公式ZooのGit tagはv2.18、commit dc402c7ae70149c516324ef9ddff32d27609ae06。Hailo-8 pose表のv2.18.0配布リンクとHTTPS HEAD 200（31,609,032 bytes）を確認。HEF本体の取得・解析・実行、SHA256確認は未実施。
- prepare-pose-modelを両Dockerfileから呼び、固定HTTPSのHEFを/models/yolov8m_pose.hefへ取得する記述を追加。失敗・空ファイルで停止し、別版fallbackなし、一時ファイルは削除。models/pose_model.yamlをイメージへCOPY。Git/Dockerの除外設定はmanifestだけ許可し、Composeのmodels bind mountは撤去。既存hef_path/model_manifest/PYTHONPATHは維持。
- 公開ネットワーク/base/ALLS/CPU後処理を静的照合。640×640 RGB、9 raw heads、ネット内正規化、DFL 16 bins、COCO17の復元式を確認。既存rawは公式のstrict score>0.001/max=300を再現しておらず、実HEFのVStream/量子化/NMS有無も未確認。互換とは判定しない。
- manifestはテンプレートを検証済みとしてコピーせず、公開ソースの事実と未確定値を記録した未承認設定として管理。verified_for_hef=falseを維持し、デバイス設定前に起動拒否。自動配置は実装したが、手動配置不要での推論開始はmanifest/decoder未確定のため未完了。必要なら既存custom decoder APIで対応する。
- README、models/README、環境準備文書、artifactsの旧案内、.env.exampleを更新。設計v2.6、4処理ノード、msg/srv、通信・同期・点群処理は未変更。
- requires Pi verification: 実HEF I/O/量子化/NMS、前後処理・欠損意味、HailoRT ABI、推論と全系10Hz。今回は静的差分確認のみで、ビルド・テスト・lint・構文チェック・ROS実行・Pi操作・コミット・Pushは行わず停止する。

## 実HEF解析結果に基づくmanifest・rawデコーダ修正（2026-11-10）

- feature/edge-pipeline、開始時クリーンを確認。ユーザー提供のPi/HailoRT 4.23.0解析結果を根拠に、HAILO8、UINT8 NHWC入力/scale=1/zero point=0、9 raw VStreamの名前・形状、NMS出力なしをmanifestへ反映。MacでHEF解析を再実行していない。
- 指定SHA256 54f22e23ee5e161e3b5d8507add82035122f72fa6357b453eb8773c63c0eb4b7をmanifestとprepare-pose-modelへ固定。公式公開checksumではなくPi実測の提供値。将来のDockerビルド時に一致しなければ停止。URL・Model Zoo版・HailoRT版は変更していない。
- 固定commit dc402c7ae70149c516324ef9ddff32d27609ae06のpose前処理、Python後処理、Cython NMSを閲覧。DFL 16 bins/XY復元を維持し、strict score>0.001、NMSの+1面積・IoU>=0.7抑制・二段argsort/返却順、NMS後最大300件を実装。sigmoidはlogitをclipしない安定形へ。正常0人はfloat32 (0,56)。関節閾値や人物の事前top-kは追加しない。
- 前処理の静的照合でINTER_LINEAR縮小/寸法roundとの差が判明したため、pose_processing.prepareのみ公式の寸法切捨て・縮小INTER_AREA・中央paddingへ修正。元座標復元と出力契約は維持。同期・点群・通信・msg/srv・設計v2.6は未変更。HailoBackendのquantized=false/FLOAT32逆量子化も未変更。
- manifestはHEFメタデータ・公式前後処理・実装を静的照合した根拠でverified_for_hef=true。verification.inference_validated/performance_validated=falseを別記。実推論成功・精度・性能の検証結果ではない。README/モデルREADME/環境準備文書と旧案内を更新。raw設定例に必須max_detections項目を追加。
- requires Pi verification: ビルドとSHA256照合、実推論・数値比較・元画素座標復元、正常0人/複数人・境界・同score時のNMS、NumPy/OpenCV/HailoRT ABI、Python NMS最大8400候補の最悪O(K²)時間・メモリ、Pose/全系p95/p99遅延と持続10Hz。
- ソース・設定編集と静的差分確認のみ。ビルド・テスト・lint・構文チェック・ROS実行・Pi操作・コミット・Pushは未実施。検証は自動開始せず、次の指示まで停止する。

## Livox SDK2の上流ビルド修正commit採用（2026-11-10）

- feature/edge-pipeline、開始時クリーンを確認。公式compareで旧固定f5d9375f84efe2b15bc0a052d3e18482ed13adf4から68ae1e1dc77f61f03c95d7c2809831e198d0aeddが直後の1 commitであること、Ubuntu 24.04修正とcomm/define.h・logger_handler/file_manager.hへのcstdint追加を確認。
- Driver 1.2.6固定13eb05e4e6dd7a765b934d0c5fd6236676a57b49のROS2 CMake、初期化/設定callbackとSDK公開API差分を静的照合。使用中のAPI・callback・点群構造体、共有ライブラリ名・header install先、C++11/pthreadの構築条件に非互換は見つからず採用。
- .env.exampleのLIVOX_SDK2_COMMITを更新。SDK内version macroは1.3.3のため、環境準備文書・READMEもv1.3.1後の修正commitとして更新。Driver SHAは維持。SDKソースへのパッチ・強制include・Dockerfile変更は行っていない。
- 上流差分にはMID-360S API追加、DirectLidarStateInfo末尾拡張、ログ/debug記録変更も含む。既存バイナリのABI互換を保証するものではなく、SDKとDriverを共にソース再ビルドする構成。Piでのビルド・実通信・ログ/停止挙動はrequires Pi verification。
- 無関係な処理・設計v2.6は未変更。公式ソース閲覧・設定編集・静的差分確認のみ。ビルド・テスト・lint・構文チェック・ROS実行・Pi操作・コミット・Pushは行わず停止する。

## HailoRT debのsystemd失敗修正とキャッシュ境界分離（2026-11-10）

- ユーザーのPi Dockerビルドでhailort postinstのsystemd接続失敗を受領。公式4.23.0 ARM64 deb/cp312 wheelをMacの一時領域へダウンロードし、ar/bsdtar/objdumpによる静的閲覧のみ実施。deb control、preinst/postinst/postrm、payload、wheel metadata、CLI/libhailort/Python拡張のDT_NEEDEDを確認。配布物・maintainer scriptは実行していない。
- debにDepends宣言はなく、postinstはlibhailort.soリンク作成と/.dockerenv条件下のsystemctlを含む。aptでdebをconfigureする処理を撤去し、dpkg-deb --extract後に直接推論用ライブラリ・CLI・header/CMake・copyrightだけを配置。必要リンクとldconfigを補完し、ELFのC/C++依存はaptのlibc6/libstdc++6/libgcc-s1で明示準備する記述へ。
- 公式4.23.0 get_vdevice_paramsのmulti_process_service=falseと現行hp.VDevice()をソース照合。サービスunit/実行ファイル・GStreamer plugin・kernel driverは導入せず、サービス専用preinstディレクトリも作らない。runtimeはdpkg登録しない。動的リンク・非rootログ権限・サービスなし実推論はrequires Pi verification。
- install-hailort/prepare-pose-modelを新hailo-runtime-tools.shへ移し、両DockerfileのSDK/driverソース工程後（EdgeRMはdriver構築後）でCOPY/sourceする。分離時はbuild-tools.sh変更により前段キャッシュが一度無効になるが、その後の新ファイルだけの変更では前段を維持できる配置。通常版の後段driver/app colconは再実行対象。実キャッシュ利用は未確認。
- HailoRT/ホストdriver 4.23.0、HEF URL/版/SHA、pip no-deps/no-index・NumPy保持は維持。ROSノード・msg/srv・設計v2.6は未変更。README、環境準備文書、配布物案内、.env.exampleの参照を更新し、docs/hailort_deb_review.mdへ確認根拠と省略の影響を記録。
- MacでのDocker/ARM64ビルド、テスト、lint、構文チェック、CLI/Python拡張実行、ROS実行、Pi操作、コミット・Pushは未実施。静的差分確認後に停止する。

## 通常ROS 2分散GPUサーバの追加（2026-12-07）

- ユーザー添付の分散パイプライン仕様に従い、feature/distributed-pipelineで実装。開始時はクリーンなローカルoc-demo。リモートの開発／ベースブランチが同一b0d123dであることを確認して開発ブランチを取得・切替。ブランチ全体のマージなし。
- fall_detection_serverに暫定ゼロ前処理、既存モデル推論、launch/config/パッケージ構成を追加。fall_detection_msgsへPreprocessedFrame/FallDetectionResultとCMake登録を追加。既存msg/srv、fall_detection_edge、エッジDocker/Compose、設計v2.6は未変更。
- 流用元はリモートoc-demo d410fb1。PoseC3D設定、PointNet++＋GRU、融合MLP、Heatmap、正規化、リングバッファ、補助判定を維持。import/設定パス・元画像640×480・QoS明示・fatalなロード失敗処理へ変更。モデル確率model=ログを維持。既存stride規則により初回50件目、以後10件ごと。
- Dockerfile.server/compose.server.yaml/server_entrypoint.shを追加。CUDA12.8.1/Ubuntu24.04、Jazzy Base、venv Python3.12、torch2.11.0/torchvision0.26.0 cu128、MMAction2 1.2.0/MMEngine0.10.7/MMCV2.1.0、NumPy1.26.4、OpenCV contrib Headless4.9.0.80。チェックポイントはread-only bind。サーバと共通msgのみvenvからcolconビルドする記述。
- MMCV公式cu128/torch2.11 wheel索引はHTTP404。適合wheel優先・なければ同版sdistを通常ビルドする記述。ソース・制約パッチなし。新しいPyTorch/CUDA/Pythonとのビルド／実行互換性は未確認。失敗時は原因と対応案を報告する。
- ローカル3 checkpointの存在だけ確認。ロード・形状適合・ゼロ入力推論・CUDA・Topic通信・10Hzは未確認。READMEに許可後の標準CLI手順と制約を追記。研究用環境は参照のみ。ブランチ切替で残った既存の非追跡docker/compose.video-devices.yamlには触れない。
- ソース／設定／差分の閲覧による静的確認のみ。ビルド・テスト・lint・構文チェック・ROS実行・コンテナ起動・GPU/Pi実機操作・コミット・Pushは未実施。対象環境と既存の稼働状況を確認し、ユーザー許可後に検証する。

## GPUサーバ単体のDockerイメージ構築（2026-12-07）

- ユーザーの明示許可によりworker-3（x86_64）のDockerコンテナ／イメージ／資源を読み取り確認後、`docker compose -f compose.server.yaml --progress plain build server`を実施。開始時は3コンテナ稼働、空き約372GB・利用可能メモリ約24GiB。新規タグは既存研究イメージと重複なし。GPUデバイスを利用せず、MAX_JOBS=2でビルド。
- ビルド終了コード0。`fall-detection-server:jazzy-cu128`、image ID `sha256:228315e83a6bb299c9f87af343d5ea8fd12e784cd56871a23f4fae722736399c`、linux/amd64、inspect Size=9608945170 bytes。torch2.11.0+cu128／torchvision0.26.0+cu128、MMEngine0.10.7、MMAction2 1.2.0の導入完了。MMCV2.1.0は公式sdistからCUDA ops付きでwheel構築・導入完了（当該RUN約970秒）。共通msg／serverのcolconビルドも2 packages finished。
- 未解決：pipがcolcon-core0.21.3のsetuptools<80要求と指定80.9.0の不整合を報告。Headless4.9.0.80と同時にMMEngineの依存でopencv-python4.11.0.86が追加された。ビルド成功と依存整合／実行互換は別。対応案はsetuptoolsをcolcon要求範囲へ合わせること、Headlessを先行導入してMMEngine同版の公式sdistを通常ビルドしcv2検出を利用すること。今回は設定版・モデル・ライブラリソースを変更せず、再ビルドしていない。
- ビルド前のnvidia-smiはNVML driver/library mismatchで失敗。/proc側595.99.02、NVML側595.112。GPU使用率は未確認。ドライバ変更・再起動は実施せず、GPU実行検証前に別途整合の確認・対応が必要。
- 終了後、既存3コンテナは同じStartedAt・同じimageでrunning、RestartCount=0。研究タグも同一image ID。空き約352GB・利用可能メモリ約25GiB。既存コンテナの停止／変更、Pi操作、サーバコンテナ起動、依存import／CUDA演算／モデル推論検証、コミット／Pushは未実施。
- ビルドログ：`/tmp/lcfall-server-build-aiYX5i.log`（ホスト一時領域）。今回のリポジトリ追記は本履歴のみ。

## Docker依存修正・再ビルドとホストGPUドライバの読み取り調査（2026-12-07）

- ユーザー許可に基づきDockerfile.serverを修正。setuptoolsを79.0.1（colcon-core0.21.3の<80要求に適合）へ固定。Headless OpenCVを別RUNで先行導入し、MMEngine0.10.7は公式Gitタグv0.10.7のソースアーカイブからビルド。ライブラリのコード／依存metadataは改変なし。compose.server.yaml、モデル、エッジ処理は未変更。
- 初回は公式PyPI sdistからMMEngineを構築したが、配布物にrequirements/runtime.txtがなく、再構築で依存宣言が欠落すると判明。今回開始したビルドクライアントだけをSIGINTで停止（終了130）し、同版の公式Gitアーカイブへ変更。requirementsを含む正規のソース一式で必要依存が宣言・導入されることを確認。
- 最終再ビルドは終了0。MMEngine、CUDA ops付きMMCV2.1.0、ROS 2の2パッケージとも成功。イメージfall-detection-server:jazzy-cu128、ID sha256:e86fdd33fe6a652c12efab58d12c224dc0d1c96c241f08684ad50000b68bdd5f、linux/amd64、inspect Size=9573774711 bytes。
- 新規の一時コンテナだけをruntime=runc／network=none／NVIDIA_VISIBLE_DEVICES=void／ホストマウントなしで起動し、ROS/workspace/venvを読んでpip checkとOpenCVを確認。終了後--rmで削除。Python=/opt/venv/bin/python、setuptools79.0.1、colcon-core0.21.3、NumPy1.26.4。MMEngine0.10.7のimport成功。OpenCV配布はopencv-contrib-python-headless4.9.0.80の1種類、cv2=4.9.0、GUI=NONE。重複なし。
- pip check終了1。唯一の指摘は「mmaction2 1.2.0 requires opencv-contrib-python, which is not installed.」。HeadlessとGUI版の別配布名により、MMAction2上流の無条件依存宣言が満たされない。setuptools不整合は解消。指摘を隠すmetadata改変やGUI版再追加は行わず、未解決として報告。GPUモデル推論・ROSノード起動は今回未実施。
- ドライバ調査はホストの読み取りのみ。最終起動2026-11-18 16:27:35 JST、稼働カーネル7.0.0-43-generic。ロード済みNVIDIAモジュール595.99.02、ディスク上の-43/-44用モジュール・主要ドライバパッケージ・NVML/libcudaは595.112.07（APT版595.112.07-0ubuntu0.24.04.1）。DKMSは両カーネルでinstalled。initrdは12月5日更新済み。
- /var/log/apt/history.logで2026-12-05 06:08:25〜06:09:15 JSTのunattended-upgradeにより595.99.02→595.112.07更新を確認。dpkg.log・unattended-upgradesログも照合。カーネルログは旧モジュールと新クライアントのAPI mismatchを記録。更新後に未再起動のため旧モジュールが残ることが原因と判断。再起動で整合する可能性は高いが、実施しておらず解消は未確認。reboot-requiredは存在（kernel7.0.0-44/linux-base）。再起動・再インストール・モジュール再読込・ドライバ設定変更は未実施。
- 終了後の既存3コンテナはStartedAt・image ID不変、running、RestartCount=0。研究タグのimage IDも不変。空き約341GB。研究用環境／他のコンテナの変更、Pi操作、コミット／Pushなし。READMEと本履歴に結果を反映。
- ログ（一時領域）：初回中断/tmp/lcfall-server-rebuild-QN6Xgr.log、最終成功/tmp/lcfall-server-rebuild-aHNda7.log、依存確認/tmp/lcfall-server-dependencies-ETSVeI.log。

## 通常ROSのGPU環境に3パッケージを導入（2026-12-11）

- `edge.launch.py`でLivox設定のパッケージ検索をドライバ起動時のみに限定し、`start_hailo_pose`を追加。Pi既定値は`true`。非実機起動は`start_drivers:=false start_hailo_pose:=false enable_bridge:=false`。同期・LiDAR前処理・集約は既存実装を使用。
- `Dockerfile.server`では3パッケージと依存を対象とする。ROS依存は標準rosdepで導入し、GPUプロファイルの除外はセンサードライバ2種とpipで供給する直接のOpenCV依存。Pi用manifestのドライバ宣言を維持した。`ament_python`はビルド方式として維持し、rosdepが解決できるビルド依存`python3-setuptools`を宣言。エッジの`tf2_ros_py`も明示した。cv_bridgeのAPT推移依存からpython3-opencvが入り、動作確認時のvenvはcontrib版cv2 4.9.0をロードした。
- 既存GPUイメージをベースとした隔離検証イメージにrosdepで依存導入し、空のビルド／インストール先でcolconによる3パッケージの構築と`ros2 pkg prefix`を確認。`pip check`とcv_bridgeのRGB8往復変換成功。センサードライバが存在しない状態でエッジの3ノードと静的TFを起動。
- 読み取り専用で試行15の記録を通常ROSで等速再生。RGB 300件、LiDAR 100件、ゼロstampなし。点群はlivox_frameでXYZ float32、tag uint8。同期99組、非空のROI出力99件、元LiDAR stampとXYZ/tagを確認。対応するPoseFrameの記録が見つからずSynchronizedFrameは0件。
- 別途640×480の合成RGB、2点の合成PointCloud2、合成PoseFrameで集約まで検証。既存Fast DDS設定と256MiBの共有メモリで、5ms差の同期、元stampの照合、TF変換、ROI後の1点、tag=7を保持するSynchronizedFrame 1件を確認。初回は既定コンテナ設定で画像が届かなかった。Hailo・センサ・EdgeRM・サーバGPU推論は未検証。
- CUDAベースからの`Dockerfile.server`ビルドも終了0。検証タグ`fall-detection-server:three-package-validation`、image ID `sha256:28d0a5e325847727d039711fda05320c5c61123ccab73778be8d0d81de4b5f64`。新規一時コンテナで3パッケージのprefix、pip check終了0、OpenCV 4.9.0／torch 2.11.0+cu128／torchvision 0.26.0+cu128／MMCV 2.1.0／MMEngine 0.10.7／MMAction2 1.2.0のimportを確認。既存サーバタグと既存コンテナは維持。

## 実機ドライバを配備設定で管理（2026-12-11）

- 既存3パッケージ構成を維持。`fall_detection_edge/package.xml`からRealSense・Livoxの実行依存だけを除外し、通常ROS版Piの`Dockerfile`では両ドライバを明示的なcolcon対象にした。EdgeRM版は既存のドライバ工程ですでに両方を明示している。固定コミット、ビルド条件、HailoRT導入、launchの既定値は維持。
- `Dockerfile.server`は全3パッケージのmanifestを標準rosdepに渡し、`--skip-keys`なしで依存導入。OpenCVのAPT依存はrosdepに委ね、GPU用venvのcontrib wheelは維持。CUDAと推論ライブラリの工程は既存のビルドキャッシュを再利用。
- `docker build --progress=plain --platform linux/amd64 -f Dockerfile.server -t fall-detection-server:deployment-deps-validation .`は終了0。rosdep成功、colconは3パッケージ成功。イメージIDは`sha256:129bd6de228a03c7c16e9d1b399431df9c310125e89208f2c9fbbd3d71f30f9f`。一時コンテナで3パッケージのprefix、両ドライバ・Hailo Pythonモジュールの不在、`pip check`、推論ライブラリのimportを確認。
- 前回と同じFast DDS XMLを読み取り専用でマウントし、共有メモリ256MiB、GPUなしのコンテナで、`ros2 launch fall_detection_edge edge.launch.py start_drivers:=false start_hailo_pose:=false enable_bridge:=false`を実行。試行15のMCAP再生は同期99組・非空ROI99件。対応する記録PoseFrameがないため集約出力0件。別の640×480合成RGB・合成点群・合成PoseFrameでは、元stampとROI内のtag=7を保ったSynchronizedFrameを1件確認。
- ログは`/tmp/lcfall-deployment-deps-final.log`、`/tmp/lcfall-deployment-deps-install.log`、`/tmp/lcfall-deployment-deps-recorded.log`、`/tmp/lcfall-deployment-deps-synthetic.log`。Pi実機、EdgeRM提供元の実行環境、GPU推論は今回の検証範囲外。既存の研究コンテナは引き続き稼働。

## GPU側の入力変換と学習済みモデルによるROS推論（2026-12-11）

- `preprocess_node`を実入力変換へ変更。oc-demoの起動設定を引き継ぎ、適格な候補から最大bboxを選択し、XYを元画像の幅と高さで除算。有限な低信頼度関節は保持し、全NaNの欠損関節はモデル入力でゼロ。部分NaN・無限大のある候補は除外。適格人物なしは骨格ゼロ。点群はエッジTF・ROI後のXYZのみ、非有限値を除外し、oc-demo相当の256点サンプリングを適用。レイアウト不正は警告して点群側をゼロ。推論の48フレーム正規化、Heatmap、補助判定、モデル、メッセージは変更なし。
- `sensor_msgs_py`をmanifestに宣言して標準rosdepで導入。共通画像寸法を両ノードへ適用し、今回の記録再生では1280×720、本番既定は640×480を維持。イメージ`fall-detection-server:frame-preprocessing-validation`（ID `ca4d0690b184…`）で3パッケージをビルド。pytestは9件成功。人物0／複数／欠損、点群0／1／255／256／257、非有限点、big-endianと行パディングを確認。
- RTX 5070 Ti、PyTorch2.11.0+cu128、CUDA12.8、MMCV2.1.0。CUDA行列積とMMCV CUDA NMSが成功。MMAction2のHeatmapは17×48×64×64、有限・非ゼロ。cameraとlidarの単体チェックポイントはmissing/unexpected keysなし、fusionの全体チェックポイントは既存のキー照合を通過。ROSノードは3重みをcuda:0でロード。
- 試行15のRGB・LiDAR記録を0.5倍で再生。対応するPoseFrame記録が見つからないため、同期済みRGBと同stampの合成立位COCO17を入力。同期99組、非空ROI99件、SynchronizedFrame99件、前処理99件、学習済みモデルのforward5回、結果配信5件。前処理の全99件について元RGB stampとframe_id、有限かつ非ゼロの骨格とXYZ、採用された点が元ROI点群に含まれることを確認。結果は50/60/70/80/90件目のRGB stampとframe_idを保持。モデル確率の表示範囲は0.000037〜0.000080、最終confidenceは0.00003737〜0.00007964。補助値は全件0でLiDAR補助はoff。全件prediction=false。
- 同じFast DDS設定で従来の合成SynchronizedFrame 1件も再確認。検証ログは`/tmp/lcfall-frame-preprocess-tests.log`、`/tmp/lcfall-gpu-preflight.log`、`/tmp/lcfall-frame-model-checkpoints.log`、`/tmp/lcfall-gpu-recorded-pipeline.log`、`/tmp/lcfall-frame-preprocess-edge-regression.log`。Hailo実機・精度・等速での持続性能は未検証。既存研究コンテナ・ホストドライバ・重みは変更せず、commit/pushなし。

## 特殊依存の整理と通常ROSの境界QoS（2026-12-11）

- GPU推論依存を`gpu-runtime-tools.sh`に分離。CUDA 12.8開発環境、amd64、システムPython 3.12を前提とし、既存のvenv、固定版、Pythonライブラリの導入順とCUDA拡張ビルド条件を維持。標準ROSの導入、manifestからのrosdep、colconは`Dockerfile.server`に残す。
- Piの固定版librealsense・Livox SDK2の構築を`build-tools.sh`へ集約。ROSドライバのビルド対象は両Pi Dockerfileで指定し、HailoRTは既存の`hailo-runtime-tools.sh`で導入する。提供元ビルドへのフック追加は見送り、GPU用CUDAとビルド段から最終段へのvenv・公式MMAction2ソース・共有ライブラリの引き継ぎを手動移行時の確認項目とした。
- `/synchronized_frame`の送受信端にだけ`synchronized_frame_best_effort`を追加。既定はReliable、Best Effortの試験時は両端を切り替えて旧Serviceブリッジを停止する。
- `docker build --platform linux/amd64 -f Dockerfile.server -t fall-detection-server:qos-validation .`が成功。`--skip-keys`なしのrosdep、全3パッケージのcolconとインストール先、`pip check`、前処理pytest 9件を確認。旧検証イメージとPython配布物213件、APTパッケージ1035件の名前・バージョンが一致。RTX 5070 TiでPyTorch CUDA演算、MMCV CUDA NMS、MMAction2 Heatmap生成に成功。
- 試行15のRGB・LiDAR記録を等速再生し、同stampの合成PoseFrameを入力。既存Fast DDS設定を使った別コンテナ間で、両モードとも同期10.001 Hz、同期・非空ROI・送信・受信・実前処理が各99件、欠落・重複・順序変化が0件。3つの重みを`cuda:0`でロードし、48フレーム窓・stride 10で50・60・70・80・90件目の元RGB stampを保持した結果を5件配信。通常ROSの今回の再生条件における測定であり、長時間・ネットワーク劣化時・EdgeRM・Pi実機での挙動は未検証。
- 既存の両launchに`params_file`で検証用YAMLを渡し、送信・受信それぞれのBest Effort設定をROSグラフで確認。エッジ側は実機ドライバ・Hailo・旧Serviceブリッジを無効にして起動。
- ログは`/tmp/lcfall-qos-build.log`、`/tmp/lcfall-qos-regression.log`、`/tmp/lcfall-qos-final-reliable.log`、`/tmp/lcfall-qos-final-best_effort.log`。既存研究コンテナ3件は同じ起動時刻で継続稼働。ホストドライバの変更、コミット、Pushは未実施。

## センサSDK導入の独立（2026-12-11）

- `sensor-sdk-install.sh`へ非ROS SDKだけを分離。固定commitの取得・照合、librealsenseからLivox SDK2の順序、CMake引数、既定の `/usr/local`、`ldconfig`を維持。再実行は毎回一時ディレクトリでクリーン構築し、失敗時はその段を停止する。通常ROS用と既存のローカルEdgeRM用のPi Dockerfileから呼ぶ。ROSドライバの取得・ビルドは各既存Dockerfileに残す。
- Topic移行先では提供元の3スクリプトと `src/Dockerfile` を使う。特殊依存だけを配備種別に応じて呼び出す。提供元の対象版のフックの引数・ステージとLivoxのCMake引数の受け渡しは未確認。
- Pi用はシェル構文、固定commit、SDKのCMakeコマンド・導入順、ROSドライバの引数と呼び出し順を静的照合。GPU用Dockerfileのキャッシュ済みのビルドを検証タグで再現し、別の空のビルド・インストール先で3パッケージをcolconから再構築。 `pip check` と前処理pytest 9件に成功。
- 同じ記録RGB・LiDARと合成PoseFrameを使い、Reliable・Best Effortとも同期・非空ROI・送受信・前処理各99件、欠落・重複・順序変化0件、実CUDA推論・結果配信各5件を確認。ログは `/tmp/lcfall-sdk-split-*.log`。Pi実ビルドとEdgeRMの取得・ビルド・配備は未実施。

## Ubuntu NobleからのCUDA導入とシステムPythonへの統一（2026-12-11）

- GPU用Dockerfileを `ubuntu:noble` に変更し、Jazzyは公式APT、3パッケージの依存はrosdepで導入。colconとノードを `/usr/bin/python3` に統一し、entrypointのvenv起動を削除。
- `gpu-runtime-tools.sh` はNVIDIA公式のUbuntu 24.04 amd64向けAPTからCUDA 12.8.1のコンパイラ・ランタイム・開発ライブラリを導入。可視化ツールの依存が12.8.2の開発ライブラリを要求したため、導入対象は用途に必要なToolkitコンポーネントに限定。クリーンNobleで `--cuda-only` を実行し、nvcc 12.8.93によるコンパイルと `libcudart.so.12` の動的リンク、ドライバパッケージの不在、再実行時の再利用を確認。
- pipによる導入はイメージ構築中の専用スクリプトに限定し、PEP 668マーカーを保持したまま `--break-system-packages` でNobleのローカル導入先を使用。既存の推論ライブラリ固定版、導入順、MMCVのCUDAビルド条件を維持。
- 初回のAPT整合性検査で、pipのsetuptools更新がAPT管理のsetuptoolsと `pkg_resources` のファイルを削除することを確認。固定版setuptoolsだけ `--ignore-installed --no-deps` とし、APT版を保持。修正後に `--pull --no-cache` で再構築し、APT管理Pythonファイルの検査、通常pipのPEP 668拒否、全3パッケージのビルドとインストール、ノードshebang、rosdep check、pip check、前処理テスト9件に成功。
- 最終イメージでAPT版NumPy 1.26.4、pip版OpenCV contrib 4.9.0.80、Jazzyのcv_bridgeによるBGR→RGB変換を確認。RTX 5070 TiでPyTorch CUDA演算、MMCV CUDA NMS、MMAction2 Heatmap生成に成功。GPUイメージ内にPi用ROSドライバ・HailoRT・NVIDIAドライバパッケージがないことを確認。
- 試行15の記録RGB・LiDARと同stampの合成PoseFrameを約10 Hzで再生し、Reliable・Best Effortとも送受信・同期・非空ROI・前処理各99件、欠落・重複・順序変化0件、3チェックポイントによる実CUDA推論と結果配信各5件を確認。結果は元RGB stampを保持。ログは `/tmp/lcfall-noble-final-clean-build.log`、`/tmp/lcfall-noble-cuda-only-final.log`、`/tmp/lcfall-noble-regression.log`、`/tmp/lcfall-noble-final-{reliable,best_effort}.log`。EdgeRMの対象版フック引数・ステージ継承の実機構は未検証。

## パッケージ内の配備資産とrosdepフック（2026-12-11）

- 既存のSDK・HailoRT・GPU導入スクリプトを対応パッケージの `deployment/` に移動。Hailoモデルmanifest・Livox JSON・Fast DDS XMLもエッジパッケージに移動。固定lockを同梱し、`docker/build-tools.sh` と通常ROS・ローカル旧EdgeRM用Dockerfile、Composeの参照を更新。移動した7ファイルのSHA256が一致。
- エッジとサーバの `rosdep/` に実行可能フックを追加。単独の `exec` 工程のみを受け付け、arm64/amd64で配備を選択する。3パッケージだけを取得側のディレクトリ構成へコピーし、代替コマンドによる試験で作業ディレクトリに依存しない呼び出し、build工程のスキップ、アーキテクチャ選択、失敗伝播を確認。Piの依存導入とEdgeRMのビルドは実行していない。
- 新しい参照で `Dockerfile.server` から `fall-detection-server:package-deployment-validation` を構築。3パッケージのビルド・インストール、rosdep、pip check、前処理テスト9件、CUDA演算・MMCV CUDA NMS・Heatmap生成に成功。イメージ内でGPUスクリプトの一致、同梱資産とフックの実行権限を確認した。
- 記録RGB・LiDARと同stampの合成PoseFrameを約10 Hzで再生し、Reliable・Best Effortとも同期・非空ROI・送受信・前処理各99件、欠落・重複・順序変化0件、3チェックポイントを用いたCUDA推論・結果配信各5件を確認。元RGB stampを保持。ログは `/tmp/lcfall-package-deployment-*.log`。提供元対象版の実行時引数、最終段の依存継承、Topic通信は移行時の確認項目。

## 実ノードのEdgeRM Topic選択（2026-12-12）

- 提供元のローカルソースとTopic例を読み取り、`frame_publisher_node` と `preprocess_node` の `/synchronized_frame` 端点に `middleware=Middleware(url, runtime)` を指定できるようにした。ノード起動時の `use_edgerm`、`edgerm_url`、`edgerm_runtime_name` で選択し、既定はDDS。旧ServiceブリッジはlaunchとComposeで既定無効。提供元のシリアライザは変更していない。
- 通常ROSで3パッケージのビルド、pip check、前処理テスト9件に成功。EdgeRM設定の不足・モジュール不在で両ノードが明示的エラーで終了し、エッジの既定launchで旧Serviceブリッジが起動しないことを確認。記録RGB・LiDARと合成PoseFrameでReliable・Best Effortとも送受信・前処理99件、欠落・重複・順序変化0件、CUDA推論・結果配信各5件。EdgeRMのビルドと実通信・既知不具合の再現は未実施。ログは `/tmp/lcfall-topic-*.log`。

## Topic往復と配備構成の整理（2026-12-12）

- GPUの `inference_node` が結果PublisherにEdgeRMを指定できるようにし、エッジの既存 `frame_publisher_node` に結果Subscriberと標準出力を追加。サーバの設定は前処理と推論に共通適用。既定はDDSで、同期・前処理・推論処理を維持。
- 現行アプリから旧Serviceブリッジと未参照のsrvを削除。ローカル独自EdgeRM Dockerfile・Composeプロファイルを廃止し、提供元のビルドと既存Compose・launchで運用する。依存処理を `rosdep/`、Pi設定を `config/` に集約し、GPUのフックと導入スクリプトを統合。両パッケージに `ros2launch` を宣言した。
- Dockerイメージをビルドせず、既存の通常ROSイメージ内で別インストール先にcolconビルド。rosdep、pip check、前処理テスト9件、既存の両launchで結果端点まで確認。ReliableとBest Effortとも送受信99件、欠落・重複・順序変化0件。CUDA推論結果5件すべてについてエッジ標準出力の判定・信頼度・元RGB stampを照合。ログは `/tmp/lcfall-roundtrip-*.log`。提供元のコード変更、EdgeRM実通信、EdgeRM環境のCUDA推論は未実施。
