# Four-task decision walkthrough

The README GIF walks through task selection, prompts, answer specifications,
audio input, and structured results:

| Scene | Answer specification | Example output |
| --- | --- | --- |
| Choice / audio QA | Four candidate answers | Selected answer and candidate probabilities |
| Noul / speaker verification | True = same speaker; false = different speakers | Proposition probability for two recordings |
| Score / speech quality | Five ordered levels and `score_values: [1, 2, 3, 4, 5]` | Level probabilities and mapped expected rating |
| Streaming decisions / speech activity | Noul true/false criteria, `streaming: true` | Qwen-Audio-3.1-Jev-Tiny speech activity probabilities every 160 ms |

Questions, criteria, waveform envelopes, and example outputs are in
[decision-demo.json](decision-demo.json).

The [GIF](decision-demo.gif) and [static preview](decision-demo.png) are silent.
[Play the recordings](https://qwenaudio.github.io/qwen-audio-jev/request-examples.html?lang=en#full-clip-demos) under **Choice**, **Noul**, and **Score**.
The first sample in each tab matches the corresponding scene.
For the final scene, [open Tiny’s speech activity example](https://qwenaudio.github.io/qwen-audio-jev/request-examples.html?lang=en#streaming)
and move the timeline to 12.80 seconds. The animation follows the recording
through 19.20 seconds.

To regenerate both images, install the optional authoring dependency Pillow
in a separate environment and run from the repository root:

```bash
python -m pip install 'Pillow>=10'
python scripts/render_decision_demo.py
```

The renderer searches system font directories for Alibaba Sans, DejaVu Sans,
or Arial. Use `--font-dir /path/to/fonts` to supply another location containing
one of these families. Fonts are not embedded in the repository. No inference
dependency or model weight is required to render the animation.
