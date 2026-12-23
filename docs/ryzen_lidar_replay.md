# worker-3 での RGB・LiDAR 再生試験

2026-12-21、Ryzen 7 9700X。5700U の実測は未実施。通常 ROS、Pi、実センサの試験は含まない。

## 適用範囲

- 従来の Dockerfile と compose.yaml は ARM64 と Hailo デバイス向け。
  .env.example、models/README.md、artifacts/README.md、edge.yaml の HEF 設定、
  pose_model.yaml と hailo_backend.py は従来用に残す。package.xml の説明も Pi 向け。
- 10-edge-deps.sh は ARM64 の exec 時だけ RealSense、Livox SDK、HailoRT と HEF を導入する。
  実機では SDK と ROS ドライバの導入を Hailo 部分から分離し、USB、MID-360 の IP と TF を確認する必要がある。
  10-gpu-runtime.sh は amd64 用なので CPU Edge の構築対象に server を含めない。
- CPU は pose_estimation_node の pose_backend を onnx にし、onnx_path を指定する。
  launch の start_pose は未指定時に旧 start_hailo_pose を継承する。
  ONNX Runtime 1.20.1、CPU 4スレッド、RGB 640角、FP32、出力 1×56×8400。
  既存の letterbox と COCO17 座標復元を共用。OpenCV NMS の閾値は 0.7、検出閾値は 0.001。
  HEF と同一の出力や精度は保証しない。trace_pose は計測時だけ有効にする。
- Edge と GPU の DDS domain は 81 と 82。EdgeRM の往路は fall_detection_frame、
  復路は fall_detection_result。両方とも提供元の NumPy 修正済み middleware.py を読み取り専用で使う。
  起動時にホストのソースをマウントするためイメージ単体では再現できない。

## 再現手順

worker-3 の保存先は ~/ryzen-lidar-1221。既存の env と cpuenv を使う。
bag.db3 は ~/data/P04_E01_bf_T02 の zstd を展開したもの。
[公開重み](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m-pose.pt)
を Ultralytics 8.4.251 で変換した。変換コマンドは
`yolo export model=yolov8m-pose.pt format=onnx simplify=False opset=17 device=cpu`。
重みのハッシュは weights.sha256 に保存した。再ビルド時は Dockerfile.replay に新しいタグを指定する。

edge.yaml と server.yaml は各パッケージの設定を複製し use_edgerm を true、
edgerm_url を http://edgerm-server-prod:8332/api/v0.5 に変更したもの。
cpu.yaml は edge.yaml の HEF 関連設定を次の項目に置き換える。

```yaml
    pose_backend: onnx
    onnx_path: /replay/yolov8m-pose.onnx
    trace_pose: true
```

リポジトリ直下で実行する。8332 番ポートと GPU の空きを事前に確認する。
検証専用サーバは既存の edgerm-server-edgerm-server-prod イメージに
ryzen1221-edgerm-server-prod タグを追加して作成済み。

```bash
docker compose -p ryzen1221 -f ~/edgerm-server/compose.yml --profile prod start
source ~/ryzen-lidar-1221/env
run_dir=$(mktemp -d "$REPLAY_DIR/run.XXXXXX")
docker compose up -d --force-recreate
# 各回で InferenceNode initialized を確認してから再生する
docker compose logs --tail 5
docker compose exec -T edge /ros_entrypoint.sh python3 /tools/replay_lidar.py --synthetic
sleep 4
docker compose logs -t > "$run_dir/synthetic.log"

source "$REPLAY_DIR/cpuenv"
for hz in 5 10; do
  docker compose up -d --force-recreate
  sleep 8
  docker compose logs --tail 5
  timeout 26 docker stats ryzenbag-edge-1 ryzenbag-server-1 > "$run_dir/$hz.stats" &
  docker compose exec -T edge /ros_entrypoint.sh python3 /tools/replay_lidar.py --hz "$hz"
  sleep 4
  docker compose logs -t > "$run_dir/$hz.log"
  wait
done
docker compose stop
docker compose -p ryzen1221 -f ~/edgerm-server/compose.yml --profile prod stop
```

## 結果

初回は RGB 配送欠落で同期できず initial.log に記録。Fast DDS の既存 XML を適用し、
記録時刻からヘッダ時刻にペア選択を変更した。再生コードはこの記録の little-endian CDR を想定し、
各点群に最も近い RGB を 1280×720 から 640×480 に伸縮して元の stamp で配信する。
全 RGB のリアルタイム再生ではない。合成姿勢は今回の固定値で、過去の試験入力との一致は未確認。

| ログ | 入力 | 姿勢出力 | 平均 / p95 ms | FPS | Edge CPU最大 / MiB最大 | CUDA結果受信 |
|---|---|---:|---:|---:|---:|---:|
| synth3-all.log | 合成 5 Hz | 合成98組送信 | — | — | — | 5 |
| cpu.log | CPU 5 Hz | 98 | 103.7 / 111.8 | 5.01 | 225% / 765 | 5 |
| ten.log | CPU 10 Hz | 98 | 106.2 / 114.3 | 9.33 | 400% / 806 | 5 |

時間は画像変換開始から PoseFrame publish 完了まで。FPS は最初と最後の出力時刻から算出。
docker stats の標本最大値は再生処理を含み、100% が論理 CPU 1個分。
GPU サーバの CPU / メモリ標本最大値は順に 21% / 1363 MiB、42% / 1272 MiB。
cpu.stats、ten.stats、summary.txt に保存。10 Hz は入力に追いつかず長時間の安定性は未確認。
姿勢候補数は複数で、転倒判定の精度、通信単独の遅延、実機性能は評価していない。
