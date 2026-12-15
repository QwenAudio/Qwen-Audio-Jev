import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import wave
import zipfile

from nbclient import NotebookClient
import nbformat


notebook = nbformat.read("finetune/speaker_splits.ipynb", as_version=4)
nbformat.validate(notebook)
assert all(not cell.outputs for cell in notebook.cells if cell.cell_type == "code")
with tempfile.TemporaryDirectory(prefix="Jev example ") as tmp:
    root = Path(tmp)
    NotebookClient(notebook, kernel_name="python3", timeout=180).execute(cwd=str(root))
    work, = root.glob("jev-split-*")
    archive, = work.rglob("jev-speaker-example.zip")
    outputs = {cell.id: cell.outputs for cell in notebook.cells if cell.cell_type == "code"}
    link, = [item.data["text/html"] for item in outputs["download"] if "text/html" in item.get("data", {})]
    encoded = re.search(r'href="data:application/zip;base64,([^"]+)"', link)[1]
    data = base64.b64decode(encoded, validate=True)
    assert data == archive.read_bytes()
    unpacked = root / "moved example"
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        expected = {"calls/wav.scp", "calls/utt2spk", "calls/targets", "calls/request.json",
                    "pool.jsonl", "split/train.jsonl", "split/validation.jsonl"}
        expected.update(f"calls/audio/session-{n:02d}-{tone}.wav"
                        for n in range(1, 9) for tone in ("low", "high"))
        if importlib.util.find_spec("pyarrow"):
            expected.update({"calls/part-0.parquet", "calls/part-1.parquet"})
        assert len(z.namelist()) == len(expected) and names == expected and z.testzip() is None
        z.extractall(unpacked)

    def rows(file):
        return [json.loads(line) for line in file.read_text().splitlines()]

    groups = {}
    hashes = set()
    assignments = set()
    for name, count in [("train", 12), ("validation", 4)]:
        path = unpacked / "split" / f"{name}.jsonl"
        records = rows(path)
        assert len(records) == count
        groups[name] = {r["provenance"]["speaker_id"] for r in records}
        assert len(groups[name]) * 2 == count
        for r in records:
            assert r["split"] == name and r["id"] not in assignments
            assignments.add(r["id"])
            audio = (path.parent / r["request"]["audio"][0]).resolve()
            assert audio == unpacked.resolve() / "calls/audio" / (r["id"] + ".wav")
            with wave.open(str(audio)) as w:
                assert w.getframerate() == 16000 and w.getnframes() == 8000
                hashes.add(hashlib.sha256(w.readframes(8000)).hexdigest())
    assert len(hashes) == 16 and groups["train"].isdisjoint(groups["validation"])
    assert assignments == {r["id"] for r in rows(unpacked / "pool.jsonl")}
    sdk = work / "Qwen-Audio-Jev"
    recipe = work / "FunASR/examples/qwen_audio_jev/finetune"
    args = ["--train", unpacked / "split/train.jsonl", "--validation", unpacked / "split/validation.jsonl"]
    valid = json.loads(subprocess.check_output([sys.executable, recipe / "train.py", "--jev-source", sdk,
                                               "--validate-only", *args]))
    assert valid == {"status": "VALID", "active_heads": ["choice"]}
    check = sdk / "benchmark/check_splits.py"
    result = json.loads(subprocess.check_output([sys.executable, check, *args, "--group-key", "speaker_id"]))
    assert result["status"] == "NO_OVERLAP_DETECTED"
    shuffled = [rows(next(work.rglob(f"shuffle-*-{s}.jsonl"))) for s in ("train", "validation")]
    first = {r["provenance"]["speaker_id"] for r in shuffled[0]}
    affected = sum(r["provenance"]["speaker_id"] in first for r in shuffled[1])
    assert affected == 4
    print(json.dumps(dict(bytes=len(data), files=len(names), audio=len(hashes), shuffled=affected,
                          grouped=result["comparisons"][0]["affected_records"]["validation"],
                          validated=valid["status"])))
