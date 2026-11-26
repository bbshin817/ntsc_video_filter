# NTSC Video Filter

ゲームのNTSCコンポジットフィルタを動画に適用します。Windows・macOS・Linux対応。

プロジェクトのディレクトリで次を実行します。uvが初回の環境構築を行い、変換結果は入力動画と同じディレクトリの `input.ntsc.mkv` に保存されます。[uvの導入手順](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv run --python 3.12 ntsc-filter "input.mov"
```

変換中は端末の1行に進捗率と処理済みの再生時間を表示します。完了すると保存先だけが残ります。

MKVは処理後のRGBを可逆圧縮します。MP4で保存するには出力名を指定します。

```sh
uv run --python 3.12 ntsc-filter "input.mov" "output.mp4"
```

既定はゲームのノッチ分離と60 Hzの位相変化です。`--separation comb` でくし形分離、`--static-phase` で位相固定、`--native-size` で入力解像度のまま信号処理できます。

## 依存関係

- Python 3.12以上
- NumPy（NTSC信号処理）
- PyAV（FFmpegによる動画・音声の読み書き。配布wheelにFFmpegとlibx264を同梱）
- setuptools（ビルド時）

依存は `pyproject.toml` に定義しています。pipを使う場合は仮想環境内で `python -m pip install .` を実行すると、`ntsc-filter` を直接使えます。
