# lcfall-ros2 開発ルール

- ROS 2 Jazzyの `fall_detection_msgs`、`fall_detection_edge`、`fall_detection_server` を通常ROSとEdgeRMで共用する。通常ROSはDDSを使い、EdgeRM Topic通信は設定で選択する。
- Pi ARM64のセンサ・Hailo依存と、GPUサーバamd64のCUDA依存は配備側で管理する。GPUでの記録入力試験では実機ドライバとHailoを無効にできる構成を保つ。
- エッジ設計は [設計v2.6](docs/edge_pipeline_design_v2.6.md)、現行の構成と起動方法は [README](README.md) を参照する。設計書と現行のソース・設定に差があれば、変更前に経緯を確認し、判断できない場合はユーザーに確認する。
- 通常ROSでの検証、EdgeRM通信の検証、Pi実機での検証は区別する。
- 作業対象のブランチだけを変更する。他のブランチはユーザーの明示的な指示がある場合に限り変更する。
