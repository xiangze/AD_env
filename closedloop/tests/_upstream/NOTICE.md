# 上流ファイルのコピー（テスト専用）

| | |
|---|---|
| ファイル | `pid_controller.py` |
| 出典 | [Thinklab-SJTU/Bench2DriveZoo](https://github.com/Thinklab-SJTU/Bench2DriveZoo) の `team_code/pid_controller.py` |
| コミット | `498c1f799dd90faf840dedb3f0d3234ec2e567db`（このリポジトリの Bench2DriveZoo サブモジュールが固定している SHA） |
| sha256 | `397881ba9dee58cee8f2daa30cb73483ce8c25e778261bf2f20559ab6d9ae891` |
| ライセンス | [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)（Bench2DriveZoo の LICENSE） |
| 改変 | なし（上流のファイルをそのままコピー。コメントの追加もしていない） |

## なぜここにあるか
`closedloop/team_code/trajectory_tracker.py` と `closedloop/tests/test_tracker.py` は、Bench2DriveZoo の
`PIDController` を import する（CARLA のリーダーボードでは `team_code/` が sys.path にある）。
CPU だけの CI はサブモジュールを取らないので、そのままだとテストが収集の段階で落ちる。

`test_tracker.py` は、`Bench2DriveZoo/team_code/pid_controller.py` が無いときだけこのディレクトリを sys.path に足す。
サブモジュールが checkout されていれば（コンテナ内の `make b2d-test` など）上流のファイルを使う。

## 更新するとき
Bench2DriveZoo サブモジュールの SHA を変えたら、そのコミットの `team_code/pid_controller.py` で置き換え、
上の表のコミットと sha256 を更新する。ファイル自体は改変しないこと（ライセンスが改変を禁じている）。
