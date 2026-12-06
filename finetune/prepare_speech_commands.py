"""Prepare balanced Speech Commands v0.02 subsets using publisher splits and a held-out test archive."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import re
import struct
import tarfile
import tempfile
import wave

DEMO = Path(__file__).resolve().parents[1] / "examples/tasks/speech_command/demo.json"
BASE_URL = "https://storage.googleapis.com/download.tensorflow.org/data/"
ARCHIVES = ("speech_commands_v0.02.tar.gz", "speech_commands_test_set_v0.02.tar.gz")
HASHES = ("af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58",
          "cc2a00c1147c2254e9be3fa0f779d8c17421dc349b86366567a8edfa9acd51df")
SPEECH_FILE = re.compile(r"(?P<speaker>[a-zA-Z0-9]+)_nohash_[0-9]+\.wav")
RATE = 16000


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rank(seed, *fields):
    return sha256("\0".join([str(seed), *fields]).encode())


def members(archive):
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            if member.isfile():
                yield member.name.removeprefix("./"), tar.extractfile(member)


def speaker(name, companion=False):
    filename = PurePosixPath(name).name
    if companion and name.startswith("_unknown_/"):
        # The companion prefixes the original word and appends another .wav.
        _, filename = filename.split("_", 1)
        filename = filename.removesuffix(".wav")
    match = SPEECH_FILE.fullmatch(filename)
    if not match:
        raise ValueError(f"Unexpected Speech Commands filename: {name}")
    return match["speaker"]


def pcm_digest(data):
    with wave.open(io.BytesIO(data)) as f:
        n = f.getnframes()
        if (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getcomptype()) != (RATE, 1, 2, "NONE") or not 0 < n <= RATE:
            raise ValueError("Expected a mono 16 kHz PCM16 WAV up to one second long")
        pcm = f.readframes(n)
        if len(pcm) != 2 * n:
            raise ValueError("Incomplete PCM waveform")
    # A short utterance and its right-zero-padded copy have the same identity.
    return sha256(pcm.ljust(2 * RATE, b"\0"))


def inventory(archive):
    clips, split_lists, notices = {}, {}, {}
    for name, stream in members(archive):
        if name in ("validation_list.txt", "testing_list.txt"):
            if name in split_lists:
                raise ValueError(f"Duplicate split list: {name}")
            split_lists[name] = stream.read()
        elif name in ("README.md", "LICENSE"):
            notices[name] = stream.read()
        elif name.endswith(".wav") and not name.startswith("_background_noise_/"):
            parts = PurePosixPath(name).parts
            if len(parts) != 2 or not re.fullmatch("[a-z]+", parts[0]) or name in clips:
                raise ValueError(f"Unexpected or duplicate speech path: {name}")
            clips[name] = (parts[0], speaker(name), pcm_digest(stream.read()))
    if set(split_lists) != {"validation_list.txt", "testing_list.txt"} or "LICENSE" not in notices:
        raise ValueError("Missing publisher split lists or license")
    groups = [set(split_lists[n].decode().splitlines()) for n in ("validation_list.txt", "testing_list.txt")]
    validation, testing = groups
    if not validation or not testing or validation & testing or (validation | testing) - clips.keys():
        raise ValueError("Invalid validation or testing membership")
    return clips, validation, testing, {n: sha256(b) for n, b in split_lists.items()}, notices


def held_out(archive):
    speakers, waveforms = set(), set()
    for name, stream in members(archive):
        if name.endswith(".wav"):
            waveforms.add(pcm_digest(stream.read()))
            if not name.startswith("_silence_/"):
                speakers.add(speaker(name, companion=True))
    if not speakers or not waveforms:
        raise ValueError("Missing test recordings")
    return speakers, waveforms


def noise_wav(seed, split, n):
    generator = random.Random(int(rank(seed, "procedural-background-v1", split, str(n)), 16))
    kind = n % 4
    shift = generator.randint(2, 7)
    phase, freq = generator.randrange(RATE), generator.choice((50, 60, 100, 120))
    pcm = bytearray(2 * RATE)
    slow = fast = 0
    for i in range(RATE):
        white = generator.getrandbits(16) - 32768
        slow = (31 * slow + white) // 32
        fast = (3 * fast + white) // 4
        triangle = 4 * abs(((phase + i * freq) % RATE) - RATE // 2) - RATE
        value = (white, slow * 3, triangle + fast // 4, fast - slow)[kind]
        struct.pack_into("<h", pcm, 2 * i, value >> shift)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", ""))
        f.writeframes(pcm)
    return buf.getvalue()


def select(clips, validation, testing, test_speakers, test_pcm, named, sizes, seed):
    by_speaker = lambda paths: {clips[n][1] for n in paths}
    validation_speakers = by_speaker(validation)
    test_speakers = test_speakers | by_speaker(testing)
    forbidden = test_pcm | {clips[n][2] for n in testing}
    validation_pcm = {clips[n][2] for n in validation}
    pools = defaultdict(list)
    unknown = sorted({v[0] for v in clips.values()} - set(named))
    if len(unknown) != 25 or any(not any(c[0] == k for c in clips.values()) for k in named):
        raise ValueError("Expected ten named commands and 25 other words")
    for name, (word, person, digest) in clips.items():
        if person in test_speakers or digest in forbidden:
            continue
        split = "validation" if name in validation else "train"
        if split == "train" and (person in validation_speakers or digest in validation_pcm):
            continue
        pools[split, word].append(name)
    used = set(forbidden)
    selected = {}
    for split, size in sizes.items():
        # Round robin across the 25 words prevents common unknown words from dominating.
        word_order = sorted(unknown, key=lambda w: rank(seed, split, "unknown-words", w))
        quotas = Counter(word_order[i % len(word_order)] for i in range(size))
        for word, quota in {**dict.fromkeys(named, size), **quotas}.items():
            candidates = sorted(pools[split, word], key=lambda n: rank(seed, split, "recording", n))
            count = 0
            for name in candidates:
                digest = clips[name][2]
                if digest not in used:
                    used.add(digest)
                    selected[name] = split, word if word in named else "unknown"
                    count += 1
                    if count == quota:
                        break
            if count != quota:
                raise ValueError(f"Insufficient distinct {split} recordings for {word}: {count}/{quota}")
    return selected, used, test_speakers, validation_speakers


def prepare(archive, test_archive, output, train_per_class=64, validation_per_class=16, seed=42, expected_hashes=HASHES):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    sizes = {"train": train_per_class, "validation": validation_per_class}
    if min(sizes.values()) <= 0:
        raise ValueError("Per-class counts must be positive")
    for path, expected in zip((archive, test_archive), expected_hashes):
        if hash_file(path) != expected:
            raise ValueError(f"Unexpected SHA-256 for {path}")
    template = json.loads(DEMO.read_text(encoding="utf-8"))
    named = [k for k in template["criteria"] if k not in ("silence", "unknown")]
    clips, validation, testing, list_hashes, notices = inventory(archive)
    test_speakers, test_pcm = held_out(test_archive)
    selected, used, test_speakers, validation_speakers = select(clips, validation, testing, test_speakers, test_pcm, named, sizes, seed)
    recorded_pcm = {entry[2] for entry in clips.values()}
    rows = {split: [] for split in sizes}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()

        def add(split, name, label, wav, provenance):
            relative = "audio/" + name
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(wav)
            rows[split].append({"id": name, "split": split, "task_id": "speech_command",
                                "request": {**template, "audio": [relative]}, "target": label,
                                "provenance": {**provenance, "wav_sha256": sha256(wav)}})

        for name, stream in members(archive):
            if name in selected:
                split, label = selected[name]
                word, person, digest = clips[name]
                add(split, name, label, stream.read(), {"source": ARCHIVES[0], "path": name, "source_word": word,
                                                        "speaker_id": person, "pcm_sha256": digest})
        for split, size in sizes.items():
            for i in range(size):
                wav = noise_wav(seed, split, i)
                digest = pcm_digest(wav)
                if digest in used or digest in recorded_pcm:
                    raise ValueError("Generated audio collided with an existing waveform")
                used.add(digest)
                add(split, f"procedural/{split}/{i:04d}.wav", "silence", wav,
                    {"source": "procedural-background-v1", "pcm_sha256": digest})
            rows[split].sort(key=lambda r: rank(seed, split, "manifest-order", r["id"]))
            if Counter(r["target"] for r in rows[split]) != dict.fromkeys(template["criteria"], size):
                raise ValueError(f"Incomplete {split} selection")
            with (stage / (split + ".jsonl")).open("w", encoding="utf-8", newline="\n") as f:
                for row in rows[split]:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        source_dir = stage / "source"
        source_dir.mkdir()
        for name, data in notices.items():
            (source_dir / name).write_bytes(data)
        report = {"sources": [{"url": BASE_URL + n, "sha256": h} for n, h in zip(ARCHIVES, expected_hashes)],
                  "speech_license": "CC-BY-4.0", "speech_attribution": "Pete Warden and the Speech Commands contributors",
                  "seed": seed, "per_class": sizes, "request": {k:v for k,v in template.items() if k != "audio"},
                  "split_list_sha256": list_hashes, "excluded_test_speakers": len(test_speakers),
                  "official_validation_speakers": len(validation_speakers),
                  "pcm_identity": "SHA-256 of mono PCM16 samples padded with trailing zeros to 16000 frames",
                  "silence": "Script-generated white, low-pass, hum and band-pass noise with split-specific seeds. No recorded backgrounds are used. These synthetic backgrounds differ from the test distribution.",
                  "splits": {}}
        for split, group in rows.items():
            report["splits"][split] = {"rows": len(group), "manifest_sha256": hash_file(stage / (split + ".jsonl")),
                                       "speakers": len({r["provenance"]["speaker_id"] for r in group if r["target"] != "silence"}),
                                       "unknown_words": dict(sorted(Counter(r["provenance"]["source_word"] for r in group if r["target"] == "unknown").items()))}
        (stage / "protocol.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
        stage.rename(output)
    return report



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help=ARCHIVES[0])
    parser.add_argument("--test-archive", required=True, type=Path, help=ARCHIVES[1] + " (held-out speakers and audio only)")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for train.jsonl, validation.jsonl and audio")
    parser.add_argument("--train-per-class", type=int, default=64)
    parser.add_argument("--validation-per-class", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = prepare(args.archive, args.test_archive, args.output_dir, args.train_per_class, args.validation_per_class, args.seed)
    for split, group in result["splits"].items():
        print(f"{split}: {group['rows']} rows ({group['manifest_sha256']})")
