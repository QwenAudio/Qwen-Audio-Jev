# Canton Bite: check two Cantonese word cards on CPU

In *Canton Bite: A Day with Liu* (《揾食广东：刘看山的一天》), the player hears a word and tries saying it. This example uses two of the 27 built-in word cards. MengyaoLiao81192's game first asks whether the player said the target word in Cantonese (Noul). Below the pass threshold of 0.5, these cards ask a second question (Choice) to distinguish two listed mishearings from other speech or sounds. ViolaStuart published the game's fine-tuned Tiny ONNX weights. [Game source](https://github.com/MengyaoLiao81192/CantonBiteADaywithLiu/tree/a753fcedc0d079618d83699e2ea1de3b05526931) · [Model and export files](https://huggingface.co/ViolaStuart/canton-bite-jev-finetuned-onnx/tree/29202f67ff16e6d3c8af05e313a451d9cc9d372e)

## Try both words against both recordings

This runs the author's Python HTTP server locally with ONNX Runtime on CPU. Use Python 3.12, Git and FFmpeg on your PATH. The model download is 3.74 GB. Run these commands in a terminal.

```bash
git clone --filter=blob:none --no-checkout https://github.com/MengyaoLiao81192/CantonBiteADaywithLiu.git game
cd game
git sparse-checkout set scripts jev/Qwen-Audio-Jev site/play/game-assets/audio/voicebank/npc_mama
git checkout --detach a753fcedc0d079618d83699e2ea1de3b05526931
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch torchaudio onnxruntime numpy soundfile huggingface-hub \
  "transformers>=5.3.0" safetensors accelerate regex tqdm einops packaging psutil pyyaml
python -m pip check
model_dir=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('ViolaStuart/canton-bite-jev-finetuned-onnx', revision='29202f67ff16e6d3c8af05e313a451d9cc9d372e', token=False))")
PYTHONPATH=jev/Qwen-Audio-Jev/src python scripts/jev_onnx_server.py \
  --onnx-dir "$model_dir" --provider cpu --host 127.0.0.1 --port 3005
```

The game includes its own Jev processor. Its bundled HF requirements file fixes the original environment, including Transformers 5.3.0. To reproduce that run in a separate environment, use the bundled file with ONNX Runtime 1.32.0.

Once the server is listening, open a second terminal in the same `game` directory. This sends each of the author's two `npc_mama` voicebank recordings twice. Only the target card changes.

```bash
python3 - <<'PY'
import base64
import json
from pathlib import Path
from contextlib import closing
from http.client import HTTPConnection

def local_request(path, payload=None):
    with closing(HTTPConnection("127.0.0.1", 3005, timeout=120)) as connection:
        if payload is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, json.dumps(payload).encode(),
                               headers={"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.reason}")
            return json.load(response)

health = local_request("/health")
assert health["engine"] == "qwen-audio-jev-tiny-onnx"
assert health["providers"] == ["CPUExecutionProvider"]

cards = ["C1_01", "C1_03"]
voice = Path("site/play/game-assets/audio/voicebank/npc_mama")
for spoken in cards:
    mp3 = (voice / f"card_{spoken}.mp3").read_bytes()
    for target in cards:
        body = {"audio_base64": base64.b64encode(mp3).decode("ascii"),
                "target_card_id": target, "threshold": 0.5}
        result = local_request("/evaluate", body)
        print(spoken, target, result["stage1"], result["stage2"])
PY
```

## What the four requests returned

Both clips are synthesized examples from the same game character. The original Tiny column uses the same stage-one Chinese question, criteria and question ID (`q1`) with native CPU inference. The game columns come from the fine-tuned Python HTTP server. [Listen to 虾饺](https://github.com/MengyaoLiao81192/CantonBiteADaywithLiu/blob/a753fcedc0d079618d83699e2ea1de3b05526931/site/play/game-assets/audio/voicebank/npc_mama/card_C1_01.mp3) · [Listen to 叉烧包](https://github.com/MengyaoLiao81192/CantonBiteADaywithLiu/blob/a753fcedc0d079618d83699e2ea1de3b05526931/site/play/game-assets/audio/voicebank/npc_mama/card_C1_03.mp3) · [Original Tiny snapshot](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d) · [Exact server questions](https://github.com/MengyaoLiao81192/CantonBiteADaywithLiu/blob/a753fcedc0d079618d83699e2ea1de3b05526931/scripts/jev_onnx_server.py#L256-L300)

| Recording | Requested word | Original Tiny P(true) | Fine-tuned P(true) | Stage one | Stage two |
| --- | --- | ---: | ---: | --- | --- |
| 虾饺 (C1_01) | 虾饺 | 0.998591 | 0.9296 | Pass | Skipped |
| 虾饺 (C1_01) | 叉烧包 | 0.999353 | 0.1034 | Reject | other 0.8760 |
| 叉烧包 (C1_03) | 虾饺 | 0.998350 | 0.6882 | Pass (wrong word) | Skipped |
| 叉烧包 (C1_03) | 叉烧包 | 0.999965 | 0.9496 | Pass | Skipped |

The two matching cards passed. Swapping the target rejected one recording and accepted the other. For the rejected pair (虾饺 recording, 叉烧包 target), changing only ONNX Runtime from 1.32.0 to 1.23.2 in the same Python CPU server changed the second-stage choice from `other` (0.8760) to `mishear_1` (0.7932). The desktop Node engine with ONNX Runtime 1.23.2 also selected `mishear_1` (0.9309). The `other` category covers several possibilities, so it cannot establish which language someone spoke. Four requests on two game clips illustrate those decisions. Estimating pronunciation accuracy would require independent recordings and listener judgments. [Desktop engine](https://github.com/MengyaoLiao81192/CantonBiteADaywithLiu/blob/a753fcedc0d079618d83699e2ea1de3b05526931/server/lib/jevOnnxEngine.js)
