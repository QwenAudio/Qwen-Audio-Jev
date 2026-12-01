# Audio sources and attribution

The task tutorials use public-source recordings and generated examples. The
repository code license does not replace individual audio licenses. Per-file
dataset IDs, source links, authors, transformations and SHA256 hashes are listed
in [audio_manifest.json](audio_manifest.json) and each task's `audio_sources.json`.
Audio is converted to mono PCM16 WAV at 16 kHz with input metadata removed.
Generated SNR examples combine a public LibriSpeech recording with seeded
Gaussian noise and are separate from the DNS5 benchmark.

| Dataset | Attribution | Source terms |
| --- | --- | --- |
| [AMI](https://groups.inf.ed.ac.uk/ami/download/) | AMI Meeting Corpus Consortium | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) | Houwei Cao, David G. Cooper, Michael K. Keutmann, Ruben C. Gur, Ani Nenkova and Ragini Verma | [ODbL-1.0 / DbCL-1.0](https://github.com/CheyneyComputerScience/CREMA-D#license) |
| [CochlScene](https://zenodo.org/records/7080122) | Il-Young Jeong and Jeongsoo Park, Cochl, Inc. | [CC-BY-SA-3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | Google and the FLEURS authors | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| [LibriSpeech](https://www.openslr.org/12/) | Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| [MINDS-14](https://huggingface.co/datasets/PolyAI/minds14) | PolyAI, MINDS-14 authors | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| [MMSU](https://huggingface.co/datasets/ddwang2000/MMSU) | MMSU authors | [MIT](https://opensource.org/license/mit) |
| [NISQA_TEST_LIVETALK](https://github.com/gabrielmittag/NISQA/wiki/NISQA-Corpus#nisqa_test_livetalk) | Gabriel Mittag, Babak Naderi, Assmaa Chehadi and Sebastian Moller | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| [NSynth](https://magenta.tensorflow.org/datasets/nsynth) | Google Magenta; Jesse Engel et al. | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| [NonSpeech7k](https://zenodo.org/records/6967442) | Muhammad Mamunur Rashid, Guiqing Li and Chengrui Du | [CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| [PodSarc](https://github.com/Abel1802/PodSarc) | Zhu Li, Yuqing Zhang, Xiyuan Gao, Shekhar Nayak and Matt Coler | [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [Samromur](https://www.openslr.org/112/) | Reykjavik University Language and Voice Lab and Almannaromur | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Smart Turn v3.2](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train) | Pipecat AI and dataset contributors | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Speech Commands v2](https://www.tensorflow.org/datasets/catalog/speech_commands) | Pete Warden and the Speech Commands contributors | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| [SpeechOcean762](https://huggingface.co/datasets/mispeech/speechocean762) | SpeechOcean and Xiaomi Speech Team | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| [TMHINT-QI](https://github.com/yuwchen/InQSS) | Yu-Wen Chen and Yu Tsao | Publisher download only; audio is not redistributed here |
| [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) | Justin Salamon, Christopher Jacoby and Juan Pablo Bello | [CC-BY-NC-3.0](https://creativecommons.org/licenses/by-nc/3.0/) |

Retain the attribution and applicable conditions when reusing audio, including
non-commercial and share-alike terms where specified. CREMA-D tutorial labels
are the actors' intended emotions encoded in publisher filenames, not
listener-majority emotion ratings. Derived speech and age tasks describe their
label protocols in sample provenance.

## Publisher-only audio

TMHINT-QI audio is not bundled. Obtain it from the
[publisher](https://github.com/yuwchen/InQSS), review the source terms, and import
the five selected original files into the ignored cache:

```bash
python examples/import_publisher_audio.py --task intelligibility --source-dir data/tmhint
```

The importer checks the expected publisher SHA256 before copying. The cache is
local data and is excluded from Git.

## Original four interface clips

The original `audios/choice.wav` is NSynth note `bass_electronic_018-022-100`.
The original speaker pair is LibriSpeech test-clean `6930-75918-0000` and
`6930-76324-0000`. `audios/score.wav` is NISQA_TEST_LIVETALK `c01_f1.wav`.
These clips use the source-specific CC BY 4.0 terms and the attributions above.
