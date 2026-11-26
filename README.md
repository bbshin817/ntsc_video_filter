# NTSC Video Filter

ゲームのNTSCコンポジットフィルタを動画に適用します。Windows・macOS・Linux対応。

プロジェクトのディレクトリで次を実行すると、入力動画の隣に `input.ntsc.mov` を作成します。uvが初回の環境構築を行います。[uvの導入手順](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv run --python 3.12 ntsc-filter "input.mov"
```

OpenGL 3.3以上のGPUでゲームと同じ3段のシェーダーを実行し、GPUが使えない環境ではCPUに切り替えます。`--device gpu` でGPUを必須に、`--device cpu` でCPUに固定できます。LinuxではEGL、次にX11を試します。

入力の拡張子・コンテナ・映像コーデックを引き継ぎ、主映像だけを再圧縮します。音声・字幕はコピーします。エンコーダーがない場合は理由を表示して終了します。出力名を指定する場合も入力と同じ拡張子を使います。

```sh
uv run --python 3.12 ntsc-filter --device gpu "input.mov" "output.mov"
```

進捗は端末の1行に表示します。既定はノッチ分離と60 Hzの位相変化です。`--separation comb` でくし形分離、`--static-phase` で位相固定、`--native-size` で入力解像度のまま信号処理できます。

## 依存関係

- Python 3.12以上
- ModernGL・glcontext（GPU描画）
- NumPy（画素配列・CPU版フィルタ）
- PyAV（FFmpegによる動画の読み書き・圧縮）
- imageio-ffmpeg（字幕などのトラックや非正方画素の多重化用FFmpegを同梱）
- setuptools（ビルド時）

依存は `pyproject.toml` に定義しています。pipを使う場合は仮想環境内で `python -m pip install .` を実行すると、`ntsc-filter` を直接使えます。
