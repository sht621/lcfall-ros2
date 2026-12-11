# Raspberry Pi 5 実機検証前の環境・依存準備

調査日: 2026-11-10（JST）。対象: `feature/edge-pipeline`。

**今回もMacではソース・設定修正と静的確認のみ。Docker/colconビルド、テスト、lint、構文チェック、ROS実行、Pi操作、インストールは行っていない。** ユーザーが別途Piで実施したHEF解析結果を今回の照合根拠に追加した。コミット・Pushはしない。設計v2.6、msg/srv、通信・同期・点群処理、Composeの2サービス構成は変更していない。

「確認済み」は公開ソースやメタデータで確認できた内容。「候補」は次のPi段階で評価する入力。「未確認」は配布物・非公開ソース・実機が必要な事項である。SHAが確定していることは、その組合せのビルド成功やハードウェア互換を意味しない。

## 1. 調査開始時の状態と必要ソフトウェア

初回調査時は作業ツリーがクリーンだった。HEADは`442477075621f0c5dc780a830b01e9f1947e318c`。GitHubの[`feature/edge-pipeline`先頭](https://api.github.com/repos/sht621/lcfall-ros2/commits?sha=feature%2Fedge-pipeline&per_page=1)も同じSHA（commit時刻2026-11-10 04:59:56 UTC）だった。今回のHailoRT自動取得改修開始時は`b5f56f2`、作業ツリーはクリーン。既存の依存修正を保持した。

| 要素 | 準備条件・候補 | 状態 |
|---|---|---|
| PiホストOS | Debian 13、ARM64 | ユーザーの実機確認結果。今回は実機照会していない。kernel/page sizeは未確認 |
| コンテナ | 通常版`ros:jazzy-ros-base`、EdgeRM版`ubuntu:24.04`から構築 | 現行Dockerfile。ベースdigest、aptパッケージ版は未固定 |
| ROS | Jazzy、インストール先`/opt/ros/jazzy` | Nobleのamd64/arm64向けdebがあることは[公式インストールソース](https://github.com/ros2/ros2_documentation/blob/jazzy/source/Installation/Ubuntu-Install-Debs.rst)で確認 |
| Python | コンテナのCPython 3.12系、ROSとHailo wheelで共用 | 実イメージのpatch版とNumPy ABIは未確認。Pythonを3.11へ差し替える方針ではない |
| SDK/ROSドライバ | 下表の3つのリリースcommitとLivox SDK2の上流修正commit | 公開ソースに基づく固定候補。実機未検証 |
| HailoRT/PCIe driver | Hailo-8（HAILO8）、ホストdriver/FW 4.23.0、コンテナruntime/wheel 4.23.0固定 | ホストはユーザー確認済みで変更しない。配布URLのHTTPS HEAD 200確認済み。コンテナ動作は未検証 |
| Docker/Compose | ARM64、BuildKit、Dockerfile heredoc/cache/secret mounts、Compose v2のbuild secrets（environment）を扱える環境 | Piの導入版は未確認。現在Docker操作なし |
| メモリ/並列数 | `BUILD_JOBS=1`から開始、colconは逐次 | Pi RAM/空き容量/冷却/必要swapは未確認 |

### 最新状態の観測と候補選定は分ける

GitHub APIで観測した各default branchの最新commitは以下。これは採用lockではない。RealSenseは既知の非betaリリースの対、LivoxはJazzy対応が明記されたリリースを候補にした。

| repository | 観測したdefault branch先頭SHA | commit日（UTC） |
|---|---|---|
| [realsenseai/librealsense](https://api.github.com/repos/realsenseai/librealsense/commits?per_page=1) | `c84fe6438bd14a4cc69f46deae92c993268232c6` | 2026-10-11 |
| [realsenseai/realsense-ros](https://api.github.com/repos/realsenseai/realsense-ros/commits?per_page=1) | `7a87097c499e3b0b69518d54a8e7a9ac1924e87c` | 2026-10-11 |
| [Livox-SDK/Livox-SDK2](https://api.github.com/repos/Livox-SDK/Livox-SDK2/commits?per_page=1) | `c0796f04c143143899c87a773d9f6b7136453c0b` | 2026-09-21 |
| [Livox-SDK/livox_ros_driver2](https://api.github.com/repos/Livox-SDK/livox_ros_driver2/commits?per_page=1) | `21445540f0d100dc86a7e6df312dd70bbdb4afdf` | 2026-09-21 |

## 2. ROSドライバ・SDKの固定commit候補

以下は公式ソースで確認した40文字のcommit SHA。RealSense 2件とLivox Driverはタグのcommit object、Livox SDK2はv1.3.1後のUbuntu 24.04修正commitを固定する。annotated tag objectをlockへ入れたものではない。ビルド・実機動作は未検証。

| 変数 | 正確な取得先 | tag | 固定候補SHA |
|---|---|---|---|
| `LIBREALSENSE_COMMIT` | `https://github.com/realsenseai/librealsense.git` | `v2.56.4` | `5af97a58423ec11822e8d951d37d9c6945a09a24` |
| `REALSENSE_ROS_COMMIT` | `https://github.com/realsenseai/realsense-ros.git` | `4.56.4` | `bafc21080c5c8e259dadbb309797949aee0dd950` |
| `LIVOX_SDK2_COMMIT` | `https://github.com/Livox-SDK/Livox-SDK2.git` | v1.3.1後の修正commit（SDK内表記1.3.3） | `68ae1e1dc77f61f03c95d7c2809831e198d0aedd` |
| `LIVOX_DRIVER_COMMIT` | `https://github.com/Livox-SDK/livox_ros_driver2.git` | `1.2.6` | `13eb05e4e6dd7a765b934d0c5fd6236676a57b49` |

固定根拠: [SDK tag](https://api.github.com/repos/realsenseai/librealsense/git/ref/tags/v2.56.4)、[ROS wrapper tag](https://api.github.com/repos/realsenseai/realsense-ros/git/ref/tags/4.56.4)、[Livox SDK修正commit](https://github.com/Livox-SDK/Livox-SDK2/commit/68ae1e1dc77f61f03c95d7c2809831e198d0aedd)、[Livox driver tag](https://api.github.com/repos/Livox-SDK/livox_ros_driver2/git/ref/tags/1.2.6)。

### librealsense v2.56.4

- [公式リリース](https://github.com/realsenseai/librealsense/releases/tag/v2.56.4)はUbuntu 24.04を対象に挙げ、D400系のFW条件を掲載し、D455を含む修正を記録している。FW表ではD400は5.17.0.9以降。実D455の版を確認してから判断し、自動更新はしない。
- [CMake option定義](https://github.com/realsenseai/librealsense/blob/5af97a58423ec11822e8d951d37d9c6945a09a24/CMake/lrs_options.cmake)に`FORCE_RSUSB_BACKEND`が存在。現在のRSUSB、CUDA無効、Python binding無効の構築方針と対応する。Jazzyそのものの対応は次のROS wrapperとの組合せで判断する。
- 基本依存はCMake、C/C++ compiler、pkg-config、libusb-1.0、libudev、OpenSSL。現行DockerはこれらとGL/GLFWを明示導入する。[Ubuntu向けソース構築説明](https://github.com/realsenseai/librealsense/blob/5af97a58423ec11822e8d951d37d9c6945a09a24/doc/installation.md)も参照。
- Pi 5 ARM64 + Ubuntu kernel + RSUSB + D455 RGBのみの連続取得は未検証。古いRaspbian/ARMv7手順をPi 5 Noble向け検証済み手順と同一視しない。ホストUVCパッチを今回導入する指示ではない。

### realsense-ros 4.56.4

- [公式リリース](https://github.com/realsenseai/realsense-ros/releases/tag/4.56.4)にUbuntu 24.04/Jazzy対応の変更がある。[固定ソースCMake](https://github.com/realsenseai/realsense-ros/blob/bafc21080c5c8e259dadbb309797949aee0dd950/realsense2_camera/CMakeLists.txt)はJazzy分岐と`find_package(realsense2 2.56)`を持つため、SDK 2.56.4を同時候補とした。
- [manifest](https://github.com/realsenseai/realsense-ros/blob/bafc21080c5c8e259dadbb309797949aee0dd950/realsense2_camera/package.xml)とCMakeに基づく主要依存は、ament_cmake、OpenCV/cv_bridge、image_transport、rclcpp/components、camera_msgs、sensor/std/geometry/nav系interfaces、tf2/TF、diagnostic_updater、Eigen、ROS environment。CMakeには`rclcpp_action`の必須要求もある（後述）。
- `/opt/edge_ws/src`へ配置し、camera_msgsも依存としてビルドする現行`--packages-up-to`と整合する。自作LaunchがD455のRGBのみを選択するが、ドライバ自体は汎用実装としてビルドされる。
- Pi ARM64上の実動作、ROS parameter名・出力topic・時計、USB権限、改変版ROSに対するABI適合は未確認。

### Livox SDK2 68ae1e1（SDK内表記1.3.3）+ Driver 1.2.6

- [Driver 1.2.6リリース](https://github.com/Livox-SDK/livox_ros_driver2/releases/tag/1.2.6)はUbuntu 24.04/Jazzy対応を明記する。Driverは`13eb05e4e6dd7a765b934d0c5fd6236676a57b49`を維持。SDKはROS非依存であり「SDK自身がJazzy認定」という意味ではない。
- SDKは旧v1.3.1固定`f5d9375f84efe2b15bc0a052d3e18482ed13adf4`から、その直後の公式commit `68ae1e1dc77f61f03c95d7c2809831e198d0aedd`へ更新。[公式差分](https://github.com/Livox-SDK/Livox-SDK2/compare/f5d9375f84efe2b15bc0a052d3e18482ed13adf4...68ae1e1dc77f61f03c95d7c2809831e198d0aedd)はahead=1/behind=0。commitメッセージにUbuntu 24.04ビルド修正、`sdk_core/comm/define.h`と`logger_handler/file_manager.h`に`<cstdint>`追加を確認。SDKのversion macroとCHANGELOGは1.3.3を示すが、v1.3.3タグを選定したという意味ではない。
- SDKの[CMake](https://github.com/Livox-SDK/Livox-SDK2/blob/68ae1e1dc77f61f03c95d7c2809831e198d0aedd/CMakeLists.txt)はC++11/pthreadベース。[sdk_core](https://github.com/Livox-SDK/Livox-SDK2/blob/68ae1e1dc77f61f03c95d7c2809831e198d0aedd/sdk_core/CMakeLists.txt)は従来どおりliblivox_lidar_sdk_shared.so/static.aと公開headerをlib/includeへinstallする。Driver ROS2 CMakeが要求する`/usr/local/lib/liblivox_lidar_sdk_shared.so`、livox_lidar_api.h/def.hと対応し、両DockerfileのSDK先行install・driver再ビルド方式を維持できる。
- 公開API差分はSetLivoxLidarImuRange等の追加。Driverの[初期化](https://github.com/Livox-SDK/livox_ros_driver2/blob/13eb05e4e6dd7a765b934d0c5fd6236676a57b49/src/lds_lidar.cpp)が使うLivoxLidarSdkInit/Uninit、InfoChange callback、[設定callback](https://github.com/Livox-SDK/livox_ros_driver2/blob/13eb05e4e6dd7a765b934d0c5fd6236676a57b49/src/call_back/livox_lidar_callback.cpp)が使うPclDataType/WorkMode/ImuData等の既存APIとコールバック・点群構造体は変更されていない。DirectLidarStateInfoには末尾imu_rangeが追加されるため、一般的な既存バイナリABI互換を保証しない。今回のDriverはSDK header/libraryとともにソース再ビルドする構成。
- 差分にはMID-360S向けIMU range、ログ/debug点群記録処理の変更も含む。MID-360用の既存API・設定パーサに静的な非互換は見つからず採用するが、Piでのビルド・実機通信・停止/ログ挙動は未検証。SDKソースパッチや`-include cstdint`による回避は追加しない。
- [Driver ROS2 manifest](https://github.com/Livox-SDK/livox_ros_driver2/blob/13eb05e4e6dd7a765b934d0c5fd6236676a57b49/package_ROS2.xml)の主依存はament_cmake_auto、rosidl生成/runtime、rclcpp/components、std/sensor/rcl/rcutils系、pcl_conversions、PCL、APR、git。[CMake](https://github.com/Livox-SDK/livox_ros_driver2/blob/13eb05e4e6dd7a765b934d0c5fd6236676a57b49/CMakeLists.txt)がPCL/APRとSDK共有ライブラリを参照する。現行Dockerのlibpcl-dev/libapr1-dev/rapidjson-devはこれらの準備に対応する。
- [build.sh](https://github.com/Livox-SDK/livox_ros_driver2/blob/13eb05e4e6dd7a765b934d0c5fd6236676a57b49/build.sh)のJazzy指定は`ROS_EDITION=ROS2` / `DISTRO_ROS=jazzy`。DockerがmanifestをROS2版へ置換して同じCMake値を指定することを確認した。
- [Driver README](https://github.com/Livox-SDK/livox_ros_driver2/blob/13eb05e4e6dd7a765b934d0c5fd6236676a57b49/README.md)上は`xfer_format=0`のXYZ float32 / tag uint8を含む形式が記載されている。これは実Publisherフィールドを確認した証拠ではない。
- SDKの[config parser](https://github.com/Livox-SDK/Livox-SDK2/blob/68ae1e1dc77f61f03c95d7c2809831e198d0aedd/sdk_core/parse_cfg_file.cpp)は`host_net_info`のobject旧形式とarray新形式を分岐する。今回のcommitでも同ファイルは変更されていない。保持中のJSONを新形式へ機械的に書き換える必要はソース上確認されなかった。実IP/ポートと通信・時刻同期は未確認。

## 3. 通常ROS版のビルド前提とDockerfile照合

通常版はEdgeRMの認証・モジュール・ソースビルドを要求しない。`.env`には候補4 SHA、実デバイスパス/数値GID、Domainを準備する。HailoRT配布物名の指定・事前配置は不要で、ビルド時に公式HTTPS配布先への接続が必要。`.env.example`をそのまま実機環境とみなさない。

- `git-clone()`は完全SHAをrefとしてfetchし、一致確認後にcheckoutする。SDK/driverは専用キャッシュ内、source dependencyは`--packages-up-to`で扱う。ソースSHA固定とapt/pip/ベースdigest/上流CMakeのネット取得まで固定した再現環境とは別である。
- SDKをROS driverより先にinstallし、ROSをsourceして自作msgとdriver依存を含めて構築する流れは、選定したソースの要求とおおむね対応する。
- Dockerは非root UID/GID 1000、HailoとD455の実デバイス/数値グループのみを渡す。ホストnetworkを使用。`ENABLE_BRIDGE=false`なら受信サーバがなくても最終トピックまでの検証対象を選べる。

### 調査結果に基づくDocker依存修正と残る確認点

| 指摘 | ソースから分かる事実 | 今回の修正・残る条件 |
|---|---|---|
| RealSense取得URLの移転 | [公式README](https://github.com/realsenseai/realsense-ros)も新URLへの更新を案内 | 両DockerfileのSDK/ROS取得先をrealsenseaiへ変更。第2節と.env.exampleの固定4 SHAは維持 |
| RealSenseのrclcpp_action | 4.56.4 CMakeが必須要求する一方、そのversionのcamera manifestには明示dependがない | 通常版へros-jazzy-rclcpp-action、EdgeRM underlayのtargetsへrclcpp_actionを明示。private source内に存在しなければ停止し、stock coreの追加で代替しない |
| Livoxのrosbag2 | 1.2.6 ROS2 manifestのexec_depend。ROS2 CMakeではrosbag2を直接find/linkしない | 通常版へros-jazzy-rosbag2、EdgeRM targetsへrosbag2を追加し宣言依存を満たす方針。録画の起動や処理ノードの変更はしない。private sourceの実依存は未確認 |
| SDK追加ビルド | librealsense 2.56.4ではBUILD_TOOLS/BUILD_GLSL_EXTENSIONSが既定ON、Livox SDK2 rootもsamplesを追加する。現行Dockerはこれら全部を明示OFFにしてはいない | 容量・依存削減の余地。ドライバが動かないと断定する不整合ではなく、最小構成化の後続課題 |
| Hailo pip依存 | wheel setupがNumPy等を要求する | 共通install-hailortで実配布物のmetadataを照合し、pipは--no-deps --no-index。NumPy等はapt版を保持。実wheelのnative ABIは未確認 |

上記の修正はソース上だけで実施した。**EdgeRMの依存閉包とHailo配布物が未確認のまま、両イメージを構築可能とは報告しない。**

`rclcpp_action`の公式取得元は[ros2/rclcppのJazzy manifest](https://github.com/ros2/rclcpp/blob/jazzy/rclcpp_action/package.xml)。action_msgs、rclcpp、rcl_action、rcl、rcpputils、rosidl_runtime_c等を要求する。EdgeRMでは選択したfork/submoduleにある対応ソースを使い、独立した上流rclcppのSHAは追加しない。

`rosbag2`は[ros2/rosbag2のJazzy manifest](https://github.com/ros2/rosbag2/blob/jazzy/rosbag2/package.xml)で、ros2bag、rosbag2_compression/cpp/py/storage/transport、compression_zstd、storage_default_pluginsをexec_dependに持つメタパッケージ。名前だけ存在しても依存充足とはしない。`--packages-up-to`のソース依存一式を列挙してrosdep helperへ渡し、同じroot targetsで構築する記述にした。これら公開Jazzyソースは依存関係の根拠であり、非公開forkの実構成や固定版の証明ではない。

## 4. EdgeRM版固有の前提

`https://github.com/enjoydolylab/edgerm-ros2.git`について、GitHub connectorのrepository/branch/source読出しはNot Found/404だった。非公開repoの存在・権限・refのどれが原因かは区別できない。従って次は**未確定のまま空欄を維持**する。

- `EDGERM_ROS2_REF` / `EDGERM_ROS2_COMMIT`。参考ZIPの`i047840/2026011600`を採用確定や最新版としない。
- `src/rosdep-install.py`の存在、引数の解釈、対象packageの列挙方法、COLCON_IGNOREの扱い。現行Dockerは参考ZIPの呼出し形式を記述しているが、private helper自身を読めていない。
- `rmw_edgerm_cpp` / `rmw_edgerm_py`の実package名・依存・ARM64対応と、改変rclpyの`create_client(..., middleware=...)`、Future/remove_pending_requestとの互換。
- 現行targets（rclpy、rclcpp_components/lifecycle/action、rosbag2、rmw_fastrtps_cpp、rmw_edgerm_cpp/py、ros2launch/run/service、ament_cmake_auto、rosidl_default_generators、sensor/std/geometry/nav msgs、tf2_ros/py/eigen/geometry_msgs、message_filters、cv_bridge、camera_info_manager、image_transport、diagnostic_updater、pcl_conversions）が指定commitで揃うか。

コード側は提示済みの公式Middleware APIを維持し、通常ROSへの自動fallbackは行わない。サービス種別ごとのruntime名、URL、サーバ受付型と同時要求管理は受信側と整合させる。アプリ固有C++ bindingは不要であり復活させない。

### 追加source lockが必要になる条件

| 変数 | fork内で存在確認するpackage | 不足時の取得先と扱い |
|---|---|---|
| IMAGE_COMMON_COMMIT | image_transport、camera_info_manager、camera_calibration_parsers | `https://github.com/ros-perception/image_common.git`。どれか不足した場合だけ固定commitから不足分を有効化 |
| VISION_OPENCV_COMMIT | cv_bridge | `https://github.com/ros-perception/vision_opencv.git`。不要なimage_geometry等は除外 |
| DIAGNOSTICS_COMMIT | diagnostic_updater | `https://github.com/ros/diagnostics.git`。不要なaggregator等は除外 |
| PERCEPTION_PCL_COMMIT | pcl_conversions | `https://github.com/ros-perception/perception_pcl.git`。不要なpcl_ros等は除外 |
| PCL_MSGS_COMMIT | pcl_msgs | `https://github.com/ros-perception/pcl_msgs.git` |

公開repoの存在と関連依存は過去のソース調査で確認しているが、**今回のforkに対して必要か、どの版がABI互換かは未確定**。全5変数を空欄に維持する。将来forkを閲覧できた段階で、そのcommitのpackage.xml/CMakeとJazzy releaseを照合して選ぶ。

補完処理は追加repo中の既存同名packageを先にCOLCON_IGNOREで除外し、全sourceの`colcon list --packages-up-to`から不足packageの依存集合を得る。その集合内の追加packageは推移依存の兄弟packageも保持し、集合外だけを除外する。従来の名前だけの許可リストによる依存の除外を避ける。根拠はcolconの[list verb](https://github.com/colcon/colcon-package-information/blob/master/colcon_package_information/verb/list.py)と[依存選択処理](https://github.com/colcon/colcon-package-selection/blob/master/colcon_package_selection/package_selection/dependencies.py)。既存fork側にはCOLCON_IGNOREを追加しない。

標準colconの除外と、非公開rosdep helperが同じ除外集合を使うことは別の確認事項である。helperへ渡す名前はcolconの依存集合に揃えたが、helperが直接package.xmlを全走査する方式なら重複や不要依存を再び見てしまう可能性がある。**helperの引数仕様・ソース閲覧と、fork側に元からあるCOLCON_IGNOREの確認をEdgeRMビルド前の条件**にする。公式apt ROSで埋めるためにpinを外す方針ではない。

認証は既存どおりBuildKit Secretを使う。権限あるGitHub認証をホストに用意し、トークンを.env/ARG/remote/レイヤーに保存しない。今回は認証情報の取得・変更やprivate checkoutを行っていない。

## 5. Hailo-8 runtime / HEFの準備

### HailoRT 4.23.0の固定と配布状況

ユーザーがPi 5上で確認したHAILO8、Debian 13 ARM64、ホストPCIeドライバ/FW 4.23.0を前提に、コンテナ側のruntime/wheelを**4.23.0固定**とする。以前の4.24.0ソース候補は採用しない。ホスト側への変更は行わない。

[Hailo公式コミュニティの案内](https://community.hailo.ai/t/system-freeze-using-hailo8-pcie-card-on-a-beelink-eq14-n150-with-frigate-container-on-debian-13/17726/12)は4.23.0のARM64 runtimeとcp312-cp312を含むwheel形式を列挙している。投稿内はHTTPリンクだが、今回は下記HTTPS URLに対して証明書検証を有効にしたHEAD要求を行い、2026-11-10 07:44:30 UTCに両方のHTTP/2 200を確認した。

| 用途 | 固定HTTPS URL | 観測したContent-Length |
|---|---|---|
| runtime deb | [hailort_4.23.0_arm64.deb](https://dev-public.hailo.ai/2025_10/Hailo8/hailort_4.23.0_arm64.deb) | 6,877,660 bytes |
| cp312 ARM64 wheel | [hailort-4.23.0-cp312-cp312-linux_aarch64.whl](https://dev-public.hailo.ai/2025_10/Hailo8/hailort-4.23.0-cp312-cp312-linux_aarch64.whl) | 9,932,383 bytes |

初回は公式案内・HTTPS HEADを確認した。今回のsystemd失敗対応では両実配布物をMacの一時領域へダウンロードし、deb control/maintainer script/payload、wheel metadataとELF依存を静的確認した。インストール・ARM64コード実行はしていない。上記サイズは観測値で、内容の固定checksumには使わない。配布元の公開SHA256は未確認で固定値は記載しない。multipart ETagもSHA256として扱わない。同じURLの内容不変性まで保証した再現環境ではない。

4.23.0の[公開Python setup.py](https://github.com/hailo-ai/hailort/blob/v4.23.0/hailort/libhailort/bindings/python/platform/setup.py)と、今回読んだ実wheel metadataのversion=4.23.0、linux_aarch64、依存numpy<2は対応する。Ubuntu 24.04上のnative ABI適合は実行未検証。別版・非公式ミラーへの自動切替やwheelの代替ソースビルドは行わない。

### DockerfileのHailoRT導入方針（今回記述のみ）

両DockerfileはSDK工程の後でCOPYするhailo-runtime-tools.shの`install-hailort`を呼ぶ。4.23.0と配布先は共通関数内の固定値で、環境変数やbuild argによる変更口は設けない。将来のビルドでHTTPSからdeb/wheelを取得し、失敗やHTTPエラーで停止する。リダイレクトもHTTPSに限定する。一時ディレクトリは同じRUN内の終了trapで削除し、取得ファイルをイメージへ残さない。`COPY artifacts/`と旧2変数は撤去済み。

実debのPackage=hailort/Architecture=arm64、CPython 3.12、wheelの対応タグ・Name/Version/Requires-Python/Requires-Dist、debのupstream版とwheel版が両方4.23.0であることを照合する。Debian epoch/revisionを除いた版を比較し、不整合は停止させる。今回この処理を実行したわけではない。

- NumPy・OpenCVはUbuntu aptから導入。Hailo v4.23.0の公開setup.pyが列挙するargcomplete/contextlib2/future/netaddr/netifacesもaptで準備し、metadata読出し用にpython3-packagingを使用する。numpy<2を含む実wheelの要件はmetadataから照合する。
- 実wheelの依存がapt導入済みのPython distributionと合わなければ停止し、追加依存や版を別途判断する。pipは`--no-deps --no-index`で指定wheelだけを導入し、依存解決でシステムNumPyを置換しない。
- metadata一致はnative ABIの証明ではない。実wheelのELF/libhailort/glibc/libstdc++/NumPyビルドABIと、aptのcv_bridge/OpenCV/NumPyの組合せは未確認。wheelがNumPy 2等を必要とする場合も、その場でNumPyを更新せず対応配布物を再検討する。
- 実debはDepends宣言なし。postinstはlibhailort.soリンク作成とsystemctl操作を行い、コンテナ判定に/.dockerenvを使う。この判定に依存せずdpkg-deb --extractで一時展開する方式へ変更。ライブラリ/CLI/header/CMake/copyrightだけを配置し、リンク作成とldconfigを補う。runtimeはdpkg登録せず、サービス/GStreamer plugin/ホストdriverは導入しない。
- 実ELFのDT_NEEDEDからlibc6/libstdc++6/libgcc-s1をaptで明示準備。CLIとwheelはlibhailort.so.4.23.0を参照する。公式VDevice既定multi_process_service=falseと現在の直接推論経路を静的照合した。preinstのサービス専用/run/hailo等は不要な経路だが、実際のCLI/import/ログ権限/推論は未検証。[deb静的確認記録](hailort_deb_review.md)を参照。
- Hailo関数をbuild-tools.shから後段ファイルへ移動。今回の分離時は前段ファイル変更で一度キャッシュが無効になる。以降、新ファイルだけの修正ではHailoより前の工程を再利用できる構成。通常版のdriver/app colconはHailo以後なので再実行対象。キャッシュ再利用を実測したわけではない。

### 入手・配置するファイル

HailoRTのdeb/wheelとYOLOv8m-Pose HEFはビルド時に自動取得し、manifestはリポジトリから同梱する。標準起動にホストのモデルディレクトリは不要。manifestはユーザー提供の実HEF解析と固定ソースへの静的照合を完了し、verified_for_hef=true。実推論と精度・性能は未検証。

| 用途 | 入手先・必要形式 | 配置・未確認事項 |
|---|---|---|
| ユーザー空間runtime deb | 上記4.23.0 ARM64 HTTPS URLからビルド中に取得・展開 | 実Package/Version/Architecture、payload、maintainer scriptは静的確認済み。修正後導入は未検証 |
| Python wheel | 上記4.23.0 cp312 ARM64 HTTPS URLからビルド中に取得 | 実metadata/ELF依存は静的確認済み。libhailort/NumPyの実行ABIは未検証 |
| ホストPCIe driver/FW | ユーザー確認済み4.23.0を維持 | ホスト変更・コンテナへのkernel driver導入は行わない |
| YOLOv8m-Pose HEF | 次項の公式v2.18.0 Hailo-8モデルURLから自動取得 | `/models/yolov8m_pose.hef`。Pi実測のSHA256を固定し、ビルド時不一致で停止 |
| manifest | リポジトリ管理の`src/fall_detection_edge/deployment/pose_model.yaml`をCOPY | `/models/pose_model.yaml`。実HEFメタデータ・公式前後処理・実装を静的照合済み。推論成功の保証ではない |

GStreamer/TAPPASのPython `hailo`モジュールと、今回の`hailo_platform`を混同しない。TAPPAS導入はこの直接HailoRT経路の必須条件として追加しない。

### HEFとmanifestの照合

[Model Zooの公式対応表](https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/config/config.yaml)はHailoRT 4.23.xとv2.18.0を対応付ける。[Hailo-8 pose表](https://github.com/hailo-ai/hailo_model_zoo/blob/dc402c7ae70149c516324ef9ddff32d27609ae06/docs/public_models/HAILO8/HAILO8_pose_estimation.rst)に次の配布リンクがある。

[YOLOv8m-Pose / Hailo-8 / v2.18.0 固定HEF](https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.18.0/hailo8/yolov8m_pose.hef)

前回調査で2026-11-10 07:52:00 UTCにHTTPS HEAD 200とContent-Length=31,609,032を確認。今回、ユーザーがPiのHailoRT 4.23.0で解析した結果と実測SHA256 `54f22e23ee5e161e3b5d8507add82035122f72fa6357b453eb8773c63c0eb4b7`を提供したため、取得処理とmanifestへ固定した。Macでは再取得・HEF解析・照合処理の実行をしていない。配布元公開checksumとは区別する。GitHubのtag名はv2.18、commitは`dc402c7ae70149c516324ef9ddff32d27609ae06`。URLと配布版v2.18.0は変更しない。

ユーザー解析でHAILO8、入力yolov8m_pose/input_layer1、UINT8 NHWC 640×640×3、scale=1/zero point=0、9 raw出力、NMS出力なしを確認済み。stride32はconv90/91/92、16はconv75/76/77、8はconv59/60/61で、各shapeはboxes=64/scores=1/keypoints=51 channel。boxes/scores UINT8、keypoints UINT16。HailoBackendの逆量子化FLOAT32出力は維持する。

固定ソースと照合し、rawデコーダをstrict score>0.001、公式の+1面積IoU計算・IoU>=0.7で抑制・返却順、NMS後max=300へ修正。DFL 16 binsとXY復元式は維持し、人物scoreは二重sigmoidせず、joint scoreへ安定sigmoidを適用する。前処理も公式pose letterboxの寸法切捨て・縮小INTER_AREA・中央paddingへ修正した。詳細と固定ソースへのリンクは[モデル調査記録](../models/README.md)にまとめた。

両DockerfileはmanifestをCOPY後、共通prepare-pose-modelでHEFを取得する。ダウンロード失敗・空ファイル・指定SHA256不一致で停止し、一時ファイルは同じRUN内で削除。Composeはイメージ内/modelsを使用し、既存hef_path/model_manifest/PYTHONPATHを維持する。

manifestのdecoder.typeと入力量子化・9出力名・閾値を確定し、verified_for_hef=trueとした。根拠は上記の静的仕様照合であり、verification.inference_validated/performance_validatedはfalse。静的に未確定のまま起動拒否を解除したものではない。実画像での数値一致・精度・全系性能を確認したわけでもない。

| 確認項目 | 実HEF・元モデルで照合する内容 |
|---|---|
| HEF SHA256 | Pi実測値を将来のビルドで照合する処理は未実行 |
| 前処理・逆変換 | 1280×720→640×360＋上下140、実画像のRGB/画素位置と元座標復元を確認 |
| 数値出力 | 公式とのDFL/XY/score/NMS一致を、閾値境界・同scoreを含め実画像で比較 |
| 正常0人・複数人 | `(0,56)`とNMS後最大300人の`(N,56)`、全COCO17・BBox・score保持を確認 |
| 欠損 | rawはmissing_joints=none。0座標や低scoreの関節を欠損化しない。明示的欠損を使う別契約はNaN三値を要求 |
| NMS時間 | 最大8400候補、最悪O(K²)。300件はNMS後の上限で、事前候補削減はしていない。候補数別時間・メモリとp95/p99遅延、全系10Hzを評価 |

元RGBサイズはメッセージへ追加せず、カメラ・Pose設定・GPUサーバの事前設定を一致させる。公式ベンチマークは別ホスト・PCIe条件の値であり、Pi全系10Hzの根拠には使わない。モデル/重みのライセンスも配布元の条件を確認してから利用する。

## 6. Pi本体で後から確認する項目

以下は未実施であり、今回は問い合わせコマンドも実行していない。

- ユーザー確認済みDebian 13 ARM64に対して、Pi kernelの完全版・ページサイズ、RAM・空きディスク・電源・冷却を記録。ホストkernelとコンテナのNoble userspaceは別。今回kernel/driverを変更しない。
- ユーザー確認済みHAILO8 / driver・FW 4.23.0に対して、PCIe/HAT/FPC接続と`/dev/hailo0`等の実パス・所有GIDを後の許可段階で確認する。
- D455実機/FW、USB3接続、`/dev/bus/usb/BBB/DDD`の実パスと所有GID/udev。再接続時の番号変更。コンテナの非root UID1000とgroup_addの実効権限。
- MID-360への実NIC/IP/UDPポート、JSON中の旧参照IP、host networkと競合。元stampの基準がRGBと比較可能か。TFとSDK内extrinsicの二重変換がないか。
- ROS_DOMAIN_IDとサーバの型package、サービス名、EdgeRM runtime/URLの一致。EdgeRMトークンはビルド用Secretでありruntimeへ渡さない。
- Docker localログの取得と標準ローテーション、tmpfs上のROS/Launch一時ログ、停止猶予と全系再起動時の残留。

## 7. 未解決事項・開始条件

1. **EdgeRMソースへのアクセス**。ref/commit/helper API/実依存閉包/COLCON_IGNORE整合を未確認のまま確定しない。
2. **Hailo配布物とABI**。ホストdriver/FWに合わせruntime/wheelを4.23.0固定。runtime/wheelのmetadata/ELFは静的確認済み。公開SHA256・Ubuntu 24.04上のnative ABI・修正後の展開導入は未検証。HEFはPi解析結果と実測SHA256を反映済みだが、実推論は未検証。
3. **修正したDocker依存の実確認**。RealSense移転URL、rclcpp_action/rosbag2の明示要求、依存列挙・除外、Hailoのpip依存解決禁止をソース上修正済み。private forkの依存充足と実配布物/native ABIは未確認。
4. **追加source lock**。private forkに不足するpackageと互換版が判明してから5変数を埋める。公開repoが存在するだけでは採用SHAを決定しない。
5. **実機設定・推論**。デバイス/GID、Livox IP、取付TF校正、時計、実推論・精度・10Hzは未確認。manifestの静的仕様照合は完了。

## 8. 次の実機検証の順序（今回実行しない）

ユーザーがPi段階と個々の導入・ビルド・検証を明示的に許可した後に進める。依存不足のままビルドに突入せず、各段階の結果を次の条件にする。

1. PiのOS/arch/kernel/headers/RAM/電源/冷却を記録。既存Hailo driver/FWとD455/USB、MID-360 NICの状態を確認する。
2. ホストdriver/FW 4.23.0を維持し、固定runtime/wheelと実HEFの出所・ABI・互換を確認する。HEFは提供済みPi実測SHA256を使用。runtime/wheelの配布元SHA256が入手できた場合はその照合も追加する。ホストdriverの更新はこの手順に含めない。
3. 通常版向け`.env`を候補4 SHAと実デバイス/GID/Domainで準備。HailoRT/HEFの手動配置は不要。固定HTTPS配布先への接続条件を準備し、ビルド時のHEF SHA256一致を記録する。manifestは静的照合済みだが、推論を今回自動開始する許可ではない。
4. まず通常ROS版だけをビルドする。依存解決、msg/srv生成、driver/自作ノードのビルド結果を記録し、失敗時はここで止める。
5. D455 RGBのみ、Livox PointCloud2の実topic/QoS/frame_id/tag型、元stampの時計基準を確認。TF/ROIと正常空点群、人物0人/推論エラーの区別、manifest復元を確認する。
6. `ENABLE_BRIDGE=false`で全処理経路と元stampの厳密集約を確認。到着順・欠落・期限・重複・再起動/空結果について、別途許可された検証を行う。
7. 通常ROSサービス受付を用意してブリッジを検証。最大2要求、最新1待機、accepted、拒否/例外/0.5秒期限、late response、Future解放と再送なしを確認する。
8. 権限あるEdgeRMソースでhelper/改変rclpy/全targetsと除外処理を閲覧し、ref+40桁lockと必要な追加lockを確定。通常ROSサービス基準の結果を得てから、EdgeRM版をビルドする。
9. 通常版を停止してEdgeRM版だけを起動。サーバと同じ型/runtimeを用い、新Middleware経路とFuture管理が通常ROSと同じ契約を守るか確認する。
10. それぞれ独立に全系持続10Hz・CPU/メモリ/温度・同期率・滞留・通信量・遅延/欠落を測定。ログと測定条件を残し、実測に基づいて暫定値を調整する。

この文書の調査完了は実機検証開始の許可を意味しない。ここで停止し、次の指示を待つ。
