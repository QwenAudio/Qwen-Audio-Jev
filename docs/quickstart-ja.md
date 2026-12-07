# 自分の録音で Qwen-Audio-Jev を試す

Jev は音声と質問を受け取り、候補ごとの確率（Choice）、問いに「はい」と答える確率（Noul）、または評価値（Score）を返します。ここでは Tiny に「audio_0 で話されている言語は何ですか？」と聞き、日本語と英語の 2 択で試します。

## ブラウザーで試す

1. [日本語の録音を開く](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=tiny-japanese)。音声を再生してから判定を実行し、「日本語」と「英語」の確率を確認します。[同じ質問で英語の録音も試せます](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=tiny-english)。
2. 自分の声を試すには、音声欄のファイルを 30 秒以内の録音に差し替えて、もう一度判定します。ファイルは公開デモのサーバーに送信されます。手元で処理したい場合は [Tiny を CPU で動かす手順](environment.md#run-jev-tiny-on-cpu)を使えます。

この質問では 2 候補のどちらかを選びます。他の言語や無音を入力しても、どちらかに高い確率が付くことがあります。

## ローカルの HTTP サーバーに同時に問い合わせる

Linux と NVIDIA GPU を使う場合は、[Flide の起動手順](flide.md#start-the-server)に従い、Tiny をローカルホストで起動します。別のターミナルで SDK のリポジトリのルートに移り、次を実行してください。クライアント側は Python の標準ライブラリだけで動きます。

```bash
curl -fL 'https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev/resolve/736e81f1dea2988a900935aca909b73b6f7b14d4/examples/language/10020345318418093976.wav' -o japanese.wav
python examples/japanese_language_http.py japanese.wav examples/audios/tasks/1b5c5fd5692b6bd3498997be.wav
```

[クライアントのコード](../examples/japanese_language_http.py)は、まず 2 本の WAV を 1 本ずつ送り、次に同じ 2 件を別々の HTTP 接続から同時に送ります。出力は 1 ファイルにつき 1 行です。`clip_1` と `clip_2` はそれぞれの質問 ID、`sequential` と `concurrent` は順番に送った場合と同時に送った場合の応答です。引数を自分の WAV ファイルに替えて比較できます。

Flide 0.2.3 と Tiny を NVIDIA L20Z で動かした結果です。2 件とも質問 ID と応答が対応し、同時に送った場合も各候補の確率は順番に送った場合と一致しました。

| 録音 | 質問 ID | 日本語の確率 | 英語の確率 |
| --- | --- | ---: | ---: |
| 日本語（10.44 秒） | `clip_1` | 0.973241 | 0.026759 |
| 英語（10.56 秒） | `clip_2` | 0.001701 | 0.998299 |

上の値はこの 2 本の録音と指定の質問 ID での測定値です。ブラウザー版は CPU と質問 ID `q1` を使います。

録音は Google と FLEURS 著者による [FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）の日本語と英語のサンプルです。
