# Raspberry Pi 5 エッジ観測パイプライン

通常ROS 2 Jazzy版とEdgeRM対応Jazzy版で、同じRGB–LiDARパイプラインを使用します。対象はRaspberry Pi 5 / Hailo-8 / RealSense D455 RGB / Livox MID-360です。ユーザー確認済みのホストはDebian 13 ARM64、PCIeドライバ・FWは4.23.0。コンテナはUbuntu 24.04 ARM64 / Python 3.12です。正本の[設計v2.6](docs/edge_pipeline_design_v2.6.md)は変更していません。

Pi実機での確認状況は[実装履歴](docs/implementation_progress.md)を参照してください。GPU上での通常ROSによる非実機試験は[分散GPUサーバの節](#通常ros-2による分散gpuサーバ)に記載しています。

## 2種類のDocker環境

| サービス | Dockerfile / イメージ | ROS環境 | ブリッジ |
|---|---|---|---|
| `edge` | `Dockerfile` / `fall-detection-edge:jazzy-arm64` | 公式`ros:jazzy-ros-base` | `use_edgerm=false`、通常ROSサービス |
| `edge-edgerm` | `Dockerfile.edgerm` / `fall-detection-edge:edgerm-jazzy-arm64` | Ubuntu 24.04からEdgeRM改変版Jazzyをソースビルド | `use_edgerm=true`、公式Python Middleware |

Composeは[compose.yaml](compose.yaml)の1ファイルです。`edge-edgerm`には`edgerm` profileを付け、サービス無指定で両方が起動する構成にはしていません。明示的にサービスを指定するとprofile名を追加せず選択できます。

**2サービスは排他的に運用してください。同じHailo・D455・MID-360を同時に使用する構成ではありません。** 切替時は先に起動済みサービスを停止します。

両環境ともROSは`/opt/ros/jazzy`、ワークスペースは`/opt/edge_ws`、installは`/opt/edge_ws/install`です。1回の運用につき、新規の専用イメージ1つ・コンテナ1つでドライバと自作ノードを動かします。GPUサーバやEdgeRMサービス基盤自体はこのComposeには含みません。

実機用launchの`start_drivers:=true`（既定値）には、`realsense2_camera`と`livox_ros_driver2`がインストールされ、ROSのパッケージ検索で見つかることが配備条件です。通常ROS版のPiイメージは両ドライバを明示的なビルド対象とし、EdgeRM版も改変版ROS上のドライバ工程で両方を明示します。いずれも固定済みSDKとドライバのコミットを使用します。`start_hailo_pose:=true`（既定値）にはPi側の専用工程で導入するHailoRT、対応するHEFと実機が必要です。

## 共用する処理

```text
D455 RGB ─┐            ┌─ /sync/image ─ pose_estimation_node ─ /pose_frame ─┐
          ├─ sync_node ├─ /sync/pair_info ────────────────────────────────┤
MID-360 ──┘   ATS      └─ /sync/points ─ lidar_preprocess_node ─ /points_roi┤
                                                                        ▼
                                                             frame_publisher_node
                                                                        │
                                                             /synchronized_frame
                                                                        │
                                                      topic_to_service_bridge_node
                                                                        │
                                            SendSynchronizedFrame (ROS / EdgeRM)
```

`fall_detection_msgs`の4 msg＋1 srv、`fall_detection_edge`の4処理ノード、内部トピックは共通です。サーバ送信には生RGBを含めません。追跡・転倒判定・256点化・床除去・録画は対象外です。

- ATSは元stampでqueue 10 / slop 0.0167秒。内部5経路と最終トピックはReliable / Keep Last / Depth 10 / Volatileです。
- Poseは元RGB画素座標の全人物COCO17/BBox/score。正常0人は空配列、処理失敗は未出力。明示的欠損のみNaN三値です。
- LiDARは静的TFで`fall_detection_frame`へ変換し、前方ROIを適用。出力は可変点数のXYZ float32＋元点に対応するtag uint8のみ。ROI 0点は正常な空点群です。
- 集約は整数nsの完全一致、完成順Publish、各入力10件・単調時計1秒TTL。再ATSは行いません。
- ブリッジは非同期`call_async()`、最大2要求、最新1待機、期限0.5秒、自動再送なし。Futureの回収・解放、`accepted`判定は今回変更していません。

処理設定は[edge.yaml](src/fall_detection_edge/config/edge.yaml)、取付TFは[mount.yaml](src/fall_detection_edge/config/mount.yaml)です。取付の0.85m / Pitch +25°、ROI X=1–8 / Y=−2–2 / Z=0–2mは暫定初期値であり未校正です。設定は起動時に適用します。既存TFがある場合は`PUBLISH_MOUNT_TF=false`で重複発行を避けます。

## Pi段階の準備

Composeは[Fast DDS設定](src/fall_detection_edge/deployment/fastdds.xml)を読み、参加者ごとの共有メモリ領域を16MiB、コンテナの`/dev/shm`上限を256MiBにします。Piで既定512KiBの領域が640×480 RGB8の1枚（921600バイト）より小さい状態では、ATSへの画像配送が欠落し全系が約5–7Hzへ低下しました。設定の比較結果は[実機検証記録](docs/pi_validation_2026-11-10.md)に記録します。QoSやATSのslop/queueを変更する設定ではありません。XMLはbind mountのため、反映はコンテナ再作成で行い、イメージ再ビルドは不要です。EdgeRM版での性能は未検証です。

[.env.example](.env.example)をもとに`.env`を作り、以下を実機に合わせて設定します。既存`.env`がある場合は変数名を移行してください。従来の`*_REF`や`WITH_EDGERM`、`EDGE_ROS_BASE_IMAGE`は使用しません。

| 設定 | 内容 |
|---|---|
| `LIBREALSENSE_COMMIT`, `REALSENSE_ROS_COMMIT`, `LIVOX_SDK2_COMMIT`, `LIVOX_DRIVER_COMMIT` | 完全な小文字40桁コミットSHA。[環境準備文書](docs/pi_environment_preparation.md)に根拠を記録した固定候補を設定済み。Livox SDK2はUbuntu 24.04修正commit、他3件はリリースcommit。Piでのビルド・実機互換は未確認 |
| `BUILD_JOBS` | 初期1。CMake/Makeの並列数。colconはパッケージを逐次ビルドし、Piのメモリ使用を抑える |
| `HAILO_DEVICE`, `REALSENSE_USB_DEVICE`, `HAILO_GID`, `USB_GID` | 実Hailoデバイス、D455のUSBパス、アクセスを許可する数値GID |
| `ROS_DOMAIN_ID` | PiとGPUサーバで合わせるDomain |
| `ENABLE_BRIDGE` | サービスを使う場合true。サーバがない場合や最終トピックのみ利用する場合false |
| `FRAME_SERVICE_NAME` | 通常ROS/EdgeRM共通のサービス名。受信サーバと合わせる |

HailoRTは両Dockerfileから共通処理で**4.23.0固定**のruntime debとcp312 ARM64 wheelをビルド中に自動取得します。`artifacts/`への事前配置と旧`HAILORT_DEB` / `HAILORT_WHEEL`設定は不要です。既存`.env`からこれら2変数を削除できます。ホストのPCIeドライバ・FWは変更せず、コンテナにもカーネルドライバをインストールしません。

取得先は[公式コミュニティの案内](https://community.hailo.ai/t/system-freeze-using-hailo8-pcie-card-on-a-beelink-eq14-n150-with-frigate-container-on-debian-13/17726/12)に基づく次のHTTPS URLです。配布物をダウンロードし、debのcontrol/maintainer scriptとwheel metadata・ELF依存を静的確認しました。native ABIの実動作と修正後ビルドは未検証です。配布元公開SHA256は確認できていないためruntime/wheelの固定checksumは設定していません。

- [HailoRT 4.23.0 ARM64 deb](https://dev-public.hailo.ai/2025_10/Hailo8/hailort_4.23.0_arm64.deb)
- [HailoRT 4.23.0 CPython 3.12 ARM64 wheel](https://dev-public.hailo.ai/2025_10/Hailo8/hailort-4.23.0-cp312-cp312-linux_aarch64.whl)

YOLOv8m-Poseは[公式Model Zoo v2.18.0 / Hailo-8 HEF](https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.18.0/hailo8/yolov8m_pose.hef)を両Dockerfile共通処理で自動取得し、リポジトリ管理の[manifest](src/fall_detection_edge/deployment/pose_model.yaml)とともに`/models/`へ配置します。HailoRT 4.23.0とv2.18.0の固定を維持し、ユーザーがPiで取得したHEFのSHA256をビルド時に照合します。不一致はビルドを停止します。

manifestはユーザー提供のPi実HEF解析結果（UINT8 NHWC入力、9 raw出力、NMS出力なし）と固定公式ソースへ静的照合し、`verified_for_hef: true`を設定しました。rawデコーダをstrict score比較、公式IoU計算・抑制条件、NMS後最大300件へ合わせ、letterboxも公式の縮小補間・寸法計算へ修正しています。**これは実推論の成功・精度・10Hz性能の確認を意味しません。** [照合根拠と残る実機項目](models/README.md)を参照してください。

標準Composeから`./models:/models:ro`を撤去し、イメージ内ファイルを使用します。`hef_path=/models/yolov8m_pose.hef`、`model_manifest=/models/pose_model.yaml`、`PYTHONPATH=/models`は維持します。将来の差替えは明示的なCompose overrideまたはイメージ変更で行えます。

両DockerfileのRealSense取得先は正式な`realsenseai/librealsense` / `realsenseai/realsense-ros`です。選定済みの固定SHAは維持しています。RealSenseのCMake必須依存`rclcpp_action`とLivoxの宣言済み実行時依存`rosbag2`は、通常版では公式ROS deb、EdgeRM版では選択した改変ROSのソースから準備する構成です。録画処理を起動する変更ではありません。

Livox SDK2は上流のUbuntu 24.04ビルド修正済みcommit `68ae1e1dc77f61f03c95d7c2809831e198d0aedd`（SDK内表記1.3.3）へ固定し、Driver 1.2.6は維持します。既存`.env`を使う場合も`LIVOX_SDK2_COMMIT`を更新してください。SDKへのローカルパッチや強制includeオプションは追加していません。DriverのAPI・ライブラリ配置と静的に整合しますが、ビルド・実通信は未検証です。

D455はRGBのみ640×480×30、RGB8の設定です（2026-11-10のユーザー指示で1280×720から変更）。Poseの元画素座標も640×480基準になり、将来の受信サーバ設定も合わせます。HEF入力は640×640のままletterboxで変換します。RSUSB版librealsenseとrealsense-rosをソースから構築します。USB再接続でデバイス番号が変わった場合は`.env`を更新してください。LivoxはPointCloud2 / 10Hz / `livox_frame`を初期値とし、[Livox JSON](src/fall_detection_edge/deployment/MID360_config.json)のIPを実環境へ合わせます。JSON内の外部変換はidentityを維持し、TFとの二重変換を避けます。

## EdgeRMソースビルドの追加準備

以下は既存のローカル `Dockerfile.edgerm` の記録です。Topic版への移行は提供元の `add-submodules.sh`、`rosdep-install.py`、`build-image.sh` と `src/Dockerfile` を使います。移行先で再利用するのは下記の配備別の特殊依存スクリプトです。

参考はローカルの`robot-agent-edgerm-main.zip`（アーカイブコメントのcommit: `be22bb43865e3aea8185929a00ef8800f35bfd93`）内のrobot/server Dockerfile、補助関数、entrypoint、Compose、`.gitmodules`、README、Pythonノードです。古いローカル`robot-agent-edgerm`は今回の根拠にしていません。

`EDGERM_ROS2_REF`と`EDGERM_ROS2_COMMIT`に、`enjoydolylab/edgerm-ros2`の取得refと、そのrefが指す完全なコミットSHAを設定します。両方を同じ完全SHAにすることもできます。ZIP記載の`i047840/2026011600`は参考値であり、最新版や互換版として採用していません。refの指す先がlockと違う場合はビルドを止め、無断で追従しません。

EdgeRM版は次の順で構築する記述になっています。

1. Ubuntu 24.04 ARM64に基本ビルド依存とROS apt-sourceを設定。`ros-jazzy-*`のapt導入を禁止するpinを作成。
2. BuildKit Secretで認証し、EdgeRMソースの固定commitと`src`配下のsubmoduleを取得。
3. `rclpy`、通常DDS用`rmw_fastrtps_cpp`、`rmw_edgerm_cpp` / `rmw_edgerm_py`、Launch/CLI、アプリとドライバに必要な画像/TF/点群依存を`/opt/ros/jazzy`へソースビルド。
4. librealsense RSUSB / Livox SDK2、両ROSドライバ、HailoRT、自作2パッケージを順に構築。

`cv_bridge`、`image_transport`、`camera_info_manager`、`diagnostic_updater`、`pcl_conversions`等も改変版ROSに対して構築します。通常ROSのaptバイナリを混ぜる方式にはしていません。選択したEdgeRMソースに不足する場合だけ、次の公式ソースを固定commitで追加します。

| 不足する主なパッケージ | 追加ソース | `.env`のlock |
|---|---|---|
| image_transport / camera_info_manager | `ros-perception/image_common` | `IMAGE_COMMON_COMMIT` |
| cv_bridge | `ros-perception/vision_opencv` | `VISION_OPENCV_COMMIT` |
| diagnostic_updater | `ros/diagnostics` | `DIAGNOSTICS_COMMIT` |
| pcl_conversions | `ros-perception/perception_pcl` | `PERCEPTION_PCL_COMMIT` |
| pcl_msgs | `ros-perception/pcl_msgs` | `PCL_MSGS_COMMIT` |

`image_common`は`image_transport`と`camera_info_manager`の両方、および後者の依存`camera_calibration_parsers`を確認し、不足があれば固定commitから補完します。追加側の既存同名パッケージを先に`COLCON_IGNORE`で除外し、colconの依存集合に含まれる不足パッケージと推移依存の兄弟パッケージを保持します。不要な追加パッケージは除外します。補完後に一覧を更新し、必要なパッケージが揃わない場合は停止します。

`rclcpp_action`と`rosbag2`もEdgeRM側の必須ソースとして存在確認します。rosdep helperへは`--packages-up-to`で列挙した依存一式を渡し、rosbag2メタパッケージの実行時依存も対象にする記述です。非公開helperの引数仕様・依存解決と`COLCON_IGNORE`の扱いは未確認であり、構築可能と判定したものではありません。

これらの取得元はZIPの`.gitmodules`と公式の[RealSense依存](https://github.com/realsenseai/realsense-ros/blob/ros2-master/realsense2_camera/package.xml)、[Livox依存](https://github.com/Livox-SDK/livox_ros_driver2/blob/master/package_ROS2.xml)、[PCL変換依存](https://github.com/ros-perception/perception_pcl/blob/ros2/pcl_conversions/package.xml)をソース閲覧して整理しました。閲覧したブランチをそのままJazzy互換の固定版と扱っていません。実際に選択するSHAと、その時点のmanifestの照合が必要です。Nav2/TurtleBot3/音声/可視化アプリ/GPU推論サーバは導入・ビルド対象にしていません。

**未確認点:** EdgeRM非公開リポジトリ内の`src/rosdep-install.py`はZIPに含まれず、接続先からの読出しも404でした。その内部実装と、選択予定commitの実パッケージ一覧は未確認です。DockerfileはZIPと同じ呼出し形式でこのファイルを使用し、存在しない場合や必要なソースパッケージが不足する場合は理由を表示して停止します。apt pinで依存導入が止まった場合は不足ソースを確認する必要があり、pinを外して公式ROSへ置換する方針ではありません。APIが適合すること、全依存が充足することはまだ立証していません。

### GitHub認証（Piで許可後のみ）

非公開ソースと必要なsubmoduleを読み取れる権限を用意し、GitHub CLIなどで認証します。ホストのシェルでのみトークンを環境変数へ設定します。`.env`へ保存しません。

```bash
gh auth login
export GITHUB_ACCESS_TOKEN="$(gh auth token)"
```

Composeはこの変数を`github-access-token`というBuildKit SecretとしてEdgeRMビルドだけに渡します。通常ROS版にGitHub認証は不要です。DockerfileのARG/ENVやruntime設定にはトークンを入れません。認証中はxtraceを無効にし、tmpfs上のaskpassがSecretファイルを読みます。remote URLは常に認証情報なしのHTTPS URLです。認証ヘルパーをレイヤーへCOPYしません。

Secret自体の変更はDockerのビルドキャッシュ無効化キーではありません。取得commitを更新する場合はlockを明示して更新してください。認証確認を伴う再ビルドやキャッシュの扱いは、Pi検証の許可後に行います。

## 起動・切替（Piで許可後のみ）

通常ROS版:

```bash
docker compose up --build edge
```

通常ROSの受信サーバがなく、`/synchronized_frame`まで利用する場合:

```bash
ENABLE_BRIDGE=false docker compose up --build edge
```

EdgeRM版:

```bash
docker compose up --build edge-edgerm
```

2回目以降、ソースや設定に応じて再ビルドが不要なら`--build`を省略できます。切替時の例:

```bash
docker compose stop edge
docker compose up edge-edgerm
```

逆方向も先に`edge-edgerm`を停止します。両サービスを指定する起動や、両方を有効にする全体起動は行いません。

EdgeRM版では`.env`の`EDGERM_URL`、`EDGERM_RUNTIME_NAME`、`EDGERM_VERBOSE`を受信環境に合わせます。参考ZIPによればservice名だけではEdgeRMの配送を分離しないため、`SendSynchronizedFrame`専用のruntime名をサーバと共有します。Composeの値はLaunch引数から**ブリッジだけ**のROSパラメータとしてYAMLより優先して渡します。通常ROS版でEdgeRMモジュールのimportは不要です。EdgeRM失敗時の通常ROSへの自動fallbackはありません。

受信サーバは同じ`fall_detection_msgs`を使用します。サーバ実装とEdgeRMサービス基盤の配備はこの作業の対象外です。将来トピック通信へ移る場合はブリッジを無効化し、サーバが`/synchronized_frame`だけを購読します。画像トピックの購読は作りません。

## 共通補助スクリプトと実行設定

[fall_detection_edge/deployment](src/fall_detection_edge/deployment)にはSDK・HailoRT導入スクリプト、ドライバの固定コミット、Hailoモデルmanifest、Livox JSON、Fast DDS XMLを同梱します。[fall_detection_server/deployment](src/fall_detection_server/deployment)にはGPU推論環境の導入スクリプトを置きます。Topic版の移行では3つのROSパッケージを提供元の `src/` にコピーします。

[sensor-sdk-install.sh](src/fall_detection_edge/deployment/sensor-sdk-install.sh)は、Pi向けDockerfileから `bash /usr/local/lib/sensor-sdk-install.sh` で実行します。`LIBREALSENSE_COMMIT`、`LIVOX_SDK2_COMMIT`、`BUILD_JOBS` を受け取り、固定commitからlibrealsense、Livox SDK2の順に構築して `/usr/local` に導入します。毎回新しい作業ディレクトリを使い、終了時に削除します。取得・commit照合・ビルド・インストールの失敗時は処理を中止します。再試行はイメージのビルド段から実行してください。

[build-tools.sh](docker/build-tools.sh)は既存のローカルPi向けDockerfile用の補助です。移行先のROS依存取得・ビルドには提供元の仕組みを使います。

- `git-clone(repository, ref, commit)`は専用BuildKitソースキャッシュ内で固定commit・submoduleを取得し、結果を `/opt/edge-source-locks/` へ記録します。通常ROS版ではROSドライバの取得に使います。
- `colcon-build(base_path, install_base, targets...)`はテスト無効化、共通CMake設定、逐次パッケージビルドと `BUILD_JOBS` 管理をまとめます。通常ROS版では `--packages-up-to` でROSドライバとアプリを構築します。

Hailo処理は[hailo-runtime-tools.sh](src/fall_detection_edge/deployment/hailo-runtime-tools.sh)へ分離し、SDK構築・ドライバソース取得の後でCOPY・sourceします（EdgeRM版はドライバ構築の後）。

- `install-hailort()`は4.23.0のdeb/wheelをHTTPSで一時ディレクトリへ取得し、実debのARM64/版、wheelのCPython 3.12対応タグ・版・依存metadataを照合します。取得失敗・版違い・要件不整合でビルドを停止し、別版やミラーへ切り替えません。既知のPython依存はaptで用意し、pipは`--no-deps --no-index`で指定wheelだけを導入するため、依存解決でaptのNumPyを置換しません。終了時にダウンロード一時ファイルを削除します。この処理とnative ABI適合は未検証です。
- `prepare-pose-model()`は固定v2.18.0 Hailo-8 HEFをHTTPSで取得し、取得失敗・空ファイル・指定SHA256不一致で停止します。同梱manifestのフラグ変更やHEFの実行は行いません。

HailoRT debは`apt-get install`せず、`dpkg-deb --extract`で一時展開します。ライブラリ・CLI・公開ヘッダ・CMake設定・copyrightだけを配置し、postinstが作る`libhailort.so`リンクを補って`ldconfig`を行います。必要なC/C++実行ライブラリはaptで導入します。systemd unit、サービス実行ファイル、GStreamer pluginは配置しません。現在の単一プロセスVDeviceは公式4.23.0の既定`multi_process_service=false`を使うため、サービス起動を要求しない経路です。

`hailort`はdpkgのインストール済みパッケージとして登録しません。APTでのHailoRT更新・削除を前提とせず、固定版イメージを再ビルドして管理します。CLI/Pythonの動的リンク・非root権限・実推論はPiで未検証です。

通常ROSのPi用Dockerfileでは、センサSDK用スクリプトを `build-tools.sh` より先に、HailoRT用スクリプトをROSドライバの取得後にコピーします。HailoRT用スクリプトの変更は通常版の後段colconに影響します。Piイメージでのキャッシュ再利用は未確認です。[deb内容・省略処理の影響と確認項目](docs/hailort_deb_review.md)を記録しています。

[ros_entrypoint.sh](ros_entrypoint.sh)は両イメージで共通です。必須のROS setupとworkspace setupの存在を確認し、順に読み込んで`exec "$@"`します。欠けている場合は理由を示して起動を失敗させます。旧`docker/entrypoint.sh`と二重の生成処理は残していません。

ComposeはARM64、host network、Hailo/D455実デバイス、数値GID、Livox・パラメータのread-onlyマウント、Domain、tmpfs、一時ログ、停止猶予をYAMLアンカーで共用します。モデルはイメージ内を参照します。`privileged`やGPU runtimeは使用しません。ROS/Launch既定ログは`/tmp` tmpfsです。両サービスのDockerログは`local`ドライバに保存し、`max-size`・`max-file`を指定せず標準のローテーション設定を使用します。

Pi段階で起動後、使用しているサービスのログを追跡できます（今回未実行）。

```bash
docker compose logs -f edge
docker compose logs -f edge-edgerm
```

## 未解決事項とPiでの確認

- EdgeRM非公開ソースの実レイアウトとrosdep helper API、改変版`rclpy`/MiddlewareのARM64適合、各依存の固定SHA、ROS apt置換禁止のもとでのビルド依存充足。
- Ubuntu 24.04 / Python 3.12 / HailoRT deb・wheel・ホストPCIeドライバの整合。aptのNumPyを保持した状態での実wheelとcv_bridge/OpenCVのnative ABI適合。metadata一致だけでは動作を保証しません。
- 静的照合済みmanifest/rawデコーダでの実推論・元画素座標復元・正常0人・複数人の出力比較。最大8400候補のPython NMSの時間と全系10Hz適合。
- librealsense RSUSB/realsense-ros/Livoxの固定版、USB認識・非root権限、実topic/QoS/tag型/frame_id、元stampの時計整合。
- TFの取付実測、床基準とROI、正常0人/空点群の伝送、起動順と全系停止処理、ブリッジ設定の実反映。
- 通常ROSサービスとEdgeRM実通信、最大2要求・最新1待機・0.5秒期限、Future回収/解放・late response、再送なし。
- 全系持続10Hz、CPU・メモリ・温度・同期率・遅延・欠落。Hailo単体のFPSから達成を判断しません。

コミットとsubmoduleは固定しますが、apt/pipや上流CMakeが取得する推移依存まで固定したhermetic buildではありません。ビルド可能・ハードウェア互換・動作済みとは主張しません。過去の[Pi引継ぎ](docs/pi_validation_handoff.md)と[設計対照](docs/design_to_code_review.md)の旧バインディング/単一Docker切替の記述は履歴です。今回の配備方法はこのREADMEと現在のDocker/Composeを参照してください。[実装進捗](docs/implementation_progress.md)にも今回の差分と未検証事項を記録しています。

## 通常ROS 2による分散GPUサーバ

`feature/distributed-pipeline`では、既存のエッジ処理に変更を加えず、
`fall_detection_server`を追加しています。この節のサーバ通信は通常ROS 2のTopic経由です。
前節までのEdgeRM構成とは起動方法が異なります。

```text
Pi: frame_publisher_node → /synchronized_frame
GPU: preprocess_node → /preprocessed/frame → inference_node → /fall_detection/result
```

`preprocess_node`は受信1件につき、元RGBの`pose.header`と、骨格51要素・点群768要素を配信します。
人物は`oc-demo`の起動設定（検出信頼度0.4、bbox面積比3%、関節信頼度と有効関節平均0.4、有効関節6個）を満たす候補から、bbox面積が最大の1人を選びます。XYは元画像幅・高さで割ります。有限な関節の信頼度は選択後も保持し、3値ともNaNの欠損関節はモデル入力でゼロにします。部分NaN・無限大を含む候補は除外し、適格な人物がいない場合は骨格をゼロにします。
点群はエッジでTF・ROI処理されたXYZから非有限点を除き、256点に整形します。256点超は重複なし、1～255点は重複あり、256点は順序を保持、0点はゼロです。レイアウト不正の場合は警告し、点群側をゼロにして受信1件につき1件の出力を維持します。`tag`はモデル入力に含めません。
元画像幅・高さは`server.yaml`で2ノードに共通適用します。再生時は記録の解像度に合わせてください。
3つの通信経路はReliable / Keep Last / Depth 10 / Volatileです。

推論コードの流用元は`oc-demo`の`d410fb145aa5de0b0cf9c46b05a7177147097071`です。
PoseC3D、PointNet++＋GRU、融合MLP、Heatmap生成、点群の窓全体の正規化、
リングバッファ、骨格／LiDARの補助判定を移植しています。モデル構造と推論アルゴリズムは維持し、
パッケージ／メッセージのimport、ament共有ディレクトリからの設定解決、元画像サイズ640×480、
QoSの明示指定、モデル読み込み失敗の停止処理を適用しました。
モデルのimport失敗は元の例外も保持します。ダミー推論は削除しました。
片方のノードが終了した場合、Launchはもう片方も停止します。

窓長48、stride 10、Heatmap 64×64、COCO17、点群256、閾値0.5です。
既存の`total_frames % stride == 0`を維持しているため、初回推論は50件目、以後10件ごとです。
到着順で蓄積する既存処理を維持し、タイムスタンプによる並べ替えは追加していません。
ログの`model=`が学習済みモデルの転倒確率、`posture=`と`lidar_posture=`が補助判定、
`confidence=`が既存ルールで統合した配信値です。Headerは窓の最新入力のものです。

### サーバの依存環境

[Dockerfile.server](Dockerfile.server)と[compose.server.yaml](compose.server.yaml)を使用します。
研究用リポジトリのDockerfileを参考にしましたが、研究環境は変更していません。

| 項目 | 構成 |
|---|---|
| OS / CUDA | linux/amd64、`ubuntu:noble`、NVIDIA公式APTのCUDA 12.8.1開発コンポーネント |
| ROS / Python | Jazzy ROS Base（公式APT）、UbuntuのシステムPython 3.12 |
| PyTorch / TorchVision | 2.11.0 / 0.26.0、公式cu128 index |
| MMAction2 / MMEngine / MMCV | 1.2.0 / 0.10.7 / 2.1.0 |
| NumPy / OpenCV | 1.26.4 / opencv-contrib-python 4.9.0.80 |
| setuptools | 79.0.1（colcon-coreの要求`<80`に適合） |
| その他 | einops、matplotlib、scipy、Pillow、decordおよび上記の依存パッケージ |
| DDS / 配備 | rmw_fastrtps_cpp、host network、NVIDIA Container Toolkit |

matplotlibはMMAction2のimport依存として導入し、可視化ノードは追加しません。
RealSense、Livox、HailoRT、MMPose、RTMDet、ViTPose用環境は導入しません。
contrib版を先に導入してから、MMEngine 0.10.7を公式Gitタグ`v0.10.7`の
ソースアーカイブからビルドします。上流のcv2検出処理により別のOpenCV wheelの追加を避けます。
PyPIの同版sdistは`requirements/runtime.txt`を欠き、再構築時に依存宣言が欠落するため使いません。
MMAction2は必要な依存を先に入れ、公式v1.2.0の完全なソースから `--no-deps` でeditable導入します。

MMCVは公式wheel索引を優先し、適合wheelがなければ同じ2.1.0の公式sdistからCUDA opsを
ビルドします。調査時点で`cu128/torch2.11/index.html`はHTTP 404でした。
2026-12-07、PyTorch 2.11 / CUDA 12.8 / Python 3.12でMMCV 2.1.0のCUDA ops付き
ソースビルドに成功しました。2026-12-11にRTX 5070 TiでCUDA NMSと学習済みモデルのforwardを確認しました。
失敗時はビルドログを確認し、ソース改変、制約の緩和、mmcv-liteへの置換は行わず対応案を相談します。
ビルド引数`TORCH_CUDA_ARCH_LIST`は初期値`8.0;8.6;8.9;9.0+PTX`です。
対象GPUに合わせて確認してください。`MAX_JOBS`初期値は2です。

サーバイメージは`fall_detection_msgs`、`fall_detection_edge`、`fall_detection_server`を同じソースからビルドします。
ROSとOSの依存は`package.xml`を起点に標準rosdepで解決します。実機ドライバはPiの配備設定から導入するため、GPUビルドにドライバ除外オプションは不要です。
[gpu-runtime-tools.sh](src/fall_detection_server/deployment/gpu-runtime-tools.sh)はUbuntu 24.04 amd64上で、NVIDIA公式APTからCUDA 12.8.1のコンパイラ・共有ライブラリ・開発ヘッダを導入します。CUDA 12.8の必要ファイルが揃っていれば再利用します。`--cuda-only` ではToolkitだけを導入・検査します。実行時のGPUアクセスには、コンテナ起動時にNVIDIA Container Toolkitが提供するホストドライバが必要です。

Pythonの導入とノード実行には `/usr/bin/python3` を使います。UbuntuのPEP 668マーカーを保持し、イメージ構築中、スクリプトのpip導入コマンドにだけ `--break-system-packages` を指定します。pipの導入先は `/usr/local/lib/python3.12/dist-packages` です。setuptoolsの固定版は `--ignore-installed --no-deps` で導入し、APT管理のsetuptoolsと `pkg_resources` を残します。APT版NumPyが固定版1.26.4を満たす場合は再利用し、Pythonの `cv2` はpipのcontrib版を優先します。colconも同じシステムPythonで実行し、起動時は `server_entrypoint.sh` がROSとワークスペースを読み込みます。

EdgeRMの依存フックは、[Pi側の `10-edge-deps.sh`](src/fall_detection_edge/rosdep/10-edge-deps.sh) がARM64、[GPU側の `10-gpu-runtime.sh`](src/fall_detection_server/rosdep/10-gpu-runtime.sh) がamd64の `exec` 工程でだけ動作します。Pi側のフックはSDK・HailoRT・HEFを導入し、Livox JSONとFast DDS XMLを `/opt/edge-config/` に配置します。実機でLivoxを起動するときは `livox_config_path:=/opt/edge-config/MID360_config.json` を指定します。通常ROSのDockerfileは導入本体を直接呼びます。

移行時は、対象ブランチの `rosdep-install.py` がフックに `exec` を単独の引数として渡し、その工程を最終イメージが継承することを確認します。最終GPUイメージではCUDA共有ライブラリ、`/usr/local/lib/python3.12/dist-packages`、editable導入先の `/opt/mmaction2` とAPT実行時ライブラリを確認します。Pi側では `/usr/local` のSDK、HailoRTライブラリ・wheel、`/models` と `/opt/edge-config` を確認します。

GPUマシンで、センサードライバ・Hailo・Serviceブリッジを止めてエッジ処理だけ起動する例です。
記録再生や入力の配信は、このコンテナと同じROSネットワーク内で行います。

```bash
docker run --rm -it --runtime=runc --network=none --shm-size=256m \
  -e FASTRTPS_DEFAULT_PROFILES_FILE=/edge-fastdds.xml \
  --mount type=bind,src="$PWD/src/fall_detection_edge/deployment/fastdds.xml",dst=/edge-fastdds.xml,readonly \
  fall-detection-server:jazzy-cu128 \
  ros2 launch fall_detection_edge edge.launch.py \
    start_drivers:=false start_hailo_pose:=false enable_bridge:=false
```

入力は既定で`/camera/camera/color/image_raw`、`/livox/lidar`、`/pose_frame`です。
LiDAR点群には`float32`のXYZと`uint8`の`tag`が必要です。点群の`frame_id`から
`fall_detection_frame`へのTFを用意します。TFが記録に含まれる場合は、重複を避けるため
`publish_mount_tf:=false`を指定します。RGBとLiDARのstampは既定16.7msの同期範囲内にあり、
`PoseFrame.header.stamp`は該当するRGBのstampと完全一致する必要があります。
センサー入力の既定購読QoSはBest Effort、`/pose_frame`の供給にはReliableを使用します。
640×480のRGB8の再生には、上記のFast DDS共有メモリ設定を使います。
Pi起動の`start_drivers`と`start_hailo_pose`の既定値はともに`true`です。

通常ROSで`/synchronized_frame`をBest Effortにする場合は、`edge.yaml`の`frame_publisher_node`と`server.yaml`の`preprocess_node`で、起動時に`synchronized_frame_best_effort: true`を指定します。双方の既定値は`false`（Reliable）です。Best Effort試験ではReliableを要求する旧Serviceブリッジを停止します。エッジ内部、`/preprocessed/frame`、結果トピックの設定はこのパラメータの対象外です。

### 依存を追加するとき

- ノードや共通launchが直接使うROSパッケージは、該当する`package.xml`に宣言します。
- rosdepで解決できるOSライブラリは、`package.xml`のrosdepキーを通して導入します。同じ依存をDockerfileのAPT一覧に重ねて指定する必要はありません。
- 実機だけで起動する外部ドライバは、対象機器の配備設定に導入先とビルド対象を明示します。EdgeRMでは提供元手順で選ぶ対象にドライバ名を明示し、選定した提供元ソースで依存解決手順を確認します。
- 固定版SDKと特殊ランタイムは、対応する機種の導入工程でバージョン、取得先、必要なビルド条件を固定します。
- GPU推論のPython依存は、GPU用スクリプトに版・取得元・ビルド順を記録し、ノードが使うシステムPythonで `pip check` を行います。

### ビルド・段階的確認手順

依存・GPU・記録再生の検証結果は[実装履歴](docs/implementation_progress.md)を参照してください。

対象ホストと稼働中のコンテナ／センサ利用を確認し、実行許可を得てから行います。
GPUサーバにはDocker / Compose、NVIDIAドライバ／Container Toolkit、チェックポイント3ファイルが必要です。
`data/checkpoints/{camera,lidar,fusion}/best_model.pth`を用意してください。
重みはイメージにCOPYせず、`/data/checkpoints`に読み取り専用でマウントします。
ファイル不足時は推論ノードが不足パスを列挙して停止します。

1. GPUサーバでイメージをビルドします。

   ```bash
   docker compose -f compose.server.yaml build server
   ```

2. ROS・依存パッケージのimportとCUDA実演算を確認します。
   これらは実行手順であり、今回の確認結果ではありません。

   ```bash
   docker compose -f compose.server.yaml run --rm server ros2 pkg prefix fall_detection_server
   docker compose -f compose.server.yaml run --rm server python3 -c 'import sys, torch, torchvision, mmcv, mmengine, mmaction, cv2; from mmcv.ops import nms; from fall_detection_server.models.fusion_model import CameraLiDARFusionModel, HAS_MMACTION; from fall_detection_server.utils.heatmap_generation import HAS_MMACTION_TRANSFORMS; print(sys.executable, torch.__version__, torchvision.__version__, mmcv.__version__, mmengine.__version__, mmaction.__version__, cv2.__version__); assert HAS_MMACTION and HAS_MMACTION_TRANSFORMS; assert torch.cuda.is_available(); x=torch.ones((64,64),device="cuda"); y=x@x; torch.cuda.synchronize(); print(y[0,0].item(), y.device)'
   ```

   `sys.executable`が `/usr/bin/python3`、演算結果が64.0、deviceがCUDAであることを確認します。
   Heatmap変換のimportが失敗した場合も、その原因を確認してから進めます。

3. サーバの2ノードを起動します。モデルロード成功ログと使用deviceを確認します。

   ```bash
   ROS_DOMAIN_ID=0 docker compose -f compose.server.yaml up --build server
   ```

   ワークスペースを直接利用する場合の起動コマンドは以下です。

   ```bash
   ros2 launch fall_detection_server server.launch.py
   ```

4. Piでは従来どおりの構成を使い、ブリッジを無効にして起動します。
   既存のUSB・ドライバ設定は事前に必要です。両ホストの`ROS_DOMAIN_ID`を一致させます。

   ```bash
   ROS_DOMAIN_ID=0 ENABLE_BRIDGE=false docker compose up edge
   ```

5. 別端末から標準CLIでTopic・QoS・入力寸法・Header・レートを確認します。
   `docker compose exec`は起動時の環境変数を継承しないため、entrypointで環境を読み込みます。

   ```bash
   docker compose -f compose.server.yaml exec server /server_entrypoint.sh ros2 node list
   docker compose -f compose.server.yaml exec server /server_entrypoint.sh ros2 topic info /synchronized_frame --verbose
   docker compose -f compose.server.yaml exec server /server_entrypoint.sh ros2 topic info /preprocessed/frame --verbose
   docker compose -f compose.server.yaml exec server /server_entrypoint.sh ros2 topic info /fall_detection/result --verbose
   docker compose -f compose.server.yaml exec server /server_entrypoint.sh ros2 topic echo /synchronized_frame --once --field pose.header
   docker compose -f compose.server.yaml exec server /server_entrypoint.sh ros2 topic echo /preprocessed/frame --once
   docker compose -f compose.server.yaml exec server /server_entrypoint.sh ros2 topic hz /synchronized_frame
   docker compose -f compose.server.yaml exec server /server_entrypoint.sh ros2 topic hz /preprocessed/frame
   docker compose -f compose.server.yaml exec server /server_entrypoint.sh ros2 topic echo /fall_detection/result
   docker compose -f compose.server.yaml exec server /server_entrypoint.sh ros2 topic hz /fall_detection/result
   ```

   `hz`や連続`echo`はCtrl+Cで終了します。Headerは対応する同一入力のstampで比較します。
   50件目以降に`model=`を含む推論ログと結果配信が現れることを確認します。
   10Hz入力・約1Hz判定更新は目標であり、達成は未確認です。
   記録LiDARと合成骨格を使う試験は、Hailoを含む実機検証や転倒検知精度の評価とは区別します。
