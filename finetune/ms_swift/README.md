# Train and resume all three Jev-Tiny heads with ms-swift

Use [six included Speech Commands recordings](#recordings-and-license) to run two CPU training steps, reload the result in the Jev SDK and check that resuming from step one reproduces step two. Each batch contains a Choice, a Noul and a Score question. You can also [use your own labelled data](#use-your-own-data).

The external plugin uses the ms-swift decision trainer through `swift sft`. It applies reinforcement learning for calibrated decisions (RLCD) during training and computes the exact calibration loss on validation data. The example starts from the original Tiny weights. For post-SFT calibration, start from a compatible supervised export.

[Paper, §3.2](https://arxiv.org/abs/2610.21614) · [ms-swift decision training](https://github.com/modelscope/ms-swift/blob/36aa1d348f907508026deb510a954cc3325159fa/docs/source_en/BestPractices/Decision.md) · [Community request](https://github.com/modelscope/ms-swift/issues/10581)

## Install

Run the Bash blocks in the same shell from the root of the [Jev repository](https://github.com/QwenAudio/Qwen-Audio-Jev). Use a fresh Python 3.12 environment with FFmpeg on `PATH`. On Linux without a GPU, add `--index-url https://download.pytorch.org/whl/cpu` to the first install command. Allow about 1.9 GB for Tiny and 3.8 GB per full checkpoint. The example saves two checkpoints and the optional resume check saves a third. Only the decision heads are trainable.

```bash
python -m pip install torch torchaudio
python -m pip install -e '.[hf]' pyarrow \
  'ms-swift @ https://github.com/modelscope/ms-swift/archive/36aa1d348f907508026deb510a954cc3325159fa.tar.gz'
python -m pip check
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d --local-dir jev-tiny
```

## Prepare train and validation data

The plugin uses the decision trainer from the linked ms-swift commit. The CI reference environment pairs PyTorch and TorchAudio 2.10.0 with PyArrow 21.0.0.

The two manifests each contain three examples from different speakers. The converter resolves audio paths relative to the manifest and preserves the order of Choice options. Keep the recordings in place after conversion.

```bash
WORK=$(mktemp -d "$PWD/jev-swift.XXXXXXXX")
echo "$WORK"
python finetune/ms_swift/prepare.py --data finetune/ms_swift/examples/train.jsonl \
  --split train --output "$WORK/train.jsonl"
python finetune/ms_swift/prepare.py --data finetune/ms_swift/examples/validation.jsonl \
  --split validation --output "$WORK/validation.jsonl"
wc -l "$WORK/train.jsonl" "$WORK/validation.jsonl"
```

Expect three lines per file. `WORK` is a new directory for this run. Keep its path if you want to resume in a later shell.

## Run on CPU

```bash
train_jev_heads() {
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 ACCELERATE_USE_CPU=true \
  swift sft --external_plugins finetune/ms_swift/plugin.py \
    --model ./jev-tiny --model_type qwen_audio_jev --task_type decision --loss_type jev_rlcd \
    --dataset "$WORK/train.jsonl" --val_dataset "$WORK/validation.jsonl" \
    --tuner_type full --freeze_parameters_ratio 1 --trainable_parameters jev_decision_head. \
    --use_cpu true --device_map cpu --torch_dtype float32 --attn_impl sdpa \
    --bf16 false --fp16 false --gradient_checkpointing false \
    --strict true --max_length 2048 --lazy_tokenize true \
    --dataloader_num_workers 0 --dataset_num_proc 1 \
    --per_device_train_batch_size 3 --per_device_eval_batch_size 3 \
    --gradient_accumulation_steps 1 --seed 42 --num_train_epochs 2 \
    --lr_scheduler_type constant --learning_rate 0.001 --warmup_ratio 0 \
    --logging_steps 1 --eval_strategy steps --eval_steps 1 --save_strategy steps --save_steps 1 \
    --report_to none --add_version false "$@"
}

train_jev_heads --output_dir "$WORK/run"
```

Look for `eval_loss` after steps 1 and 2. It measures Brier discrepancy with an additional ordinal term for Score. Training uses the sampled objective with 32 draws per question and 5% uniform exploration. If multiprocessing exits with `AF_UNIX path too long`, set `export TMPDIR="$(mktemp -d /tmp/jev.XXXXXXXX)"` and retry with a fresh output directory.

## Reload the checkpoint

Run the same Choice question on the validation recording of “down” with the native SDK.

```bash
python -m qwen_audio_jev --gpus 0 --checkpoint "$WORK/run/checkpoint-2" \
  --audio finetune/ms_swift/examples/down/28ef2a01_nohash_0.wav \
  --task choice --question 'Which command word is spoken?' \
  --criteria '{"up":null,"down":null,"go":null}'
```

On the reference CPU run, `answers.q1.choice` was `down`, with probability 0.9983 among the three supplied choices.

## Resume from step one

Run this optional check in the same shell. The trainer restores the model, optimizer and random state from `checkpoint-1`. The two-epoch target includes the first epoch. A successful `cmp` prints nothing.

```bash
train_jev_heads --output_dir "$WORK/resumed" --resume_from_checkpoint "$WORK/run/checkpoint-1"
cmp "$WORK/run/checkpoint-2/model.safetensors" "$WORK/resumed/checkpoint-2/model.safetensors"
```

## Use your own data

Replace the input files in the preparation step with two [native JSONL manifests](../README.md). Use `split: "train"` and `split: "validation"` respectively. The plugin accepts complete recordings, including paired audio. [Check for speaker or session overlap](../check-splits.md) and reserve separate test recordings. For supervised weights, set `--model` to the full checkpoint exported by the [FunASR training recipe](../README.md). Adjust the batch size and learning rate for your data.

## Verified CPU run

With four CPU threads on an Apple M4 and Tiny in float32, the mean validation loss was 0.266260 before training, 0.033166 after step one and 0.001425 after step two. The native SDK and the plugin produced identical valid logits on the three validation recordings before and after training. The six decision-head tensors changed. The other 384 tensors matched the original after conversion to float32.

The resumed and continuous runs produced identical 3,707,719,812-byte weights with SHA-256 `1dba3d1850ae4f3d52ce60b4f1e5f33736660035eae448c695a4608763381bef`. Results can vary across hardware or package versions. **Each task has just one training example and the same target on validation.** This checks training, export and resume. Evaluate calibration and accuracy on a held-out test set before deployment.

## Recordings and license

[Speech Commands v0.02](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz) by Pete Warden and the Speech Commands contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The WAV files retain their original bytes, names and [train](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands/blob/a7f4f2df774fbcbfa5099535b817b558f9412c2f/training/train.jsonl) or [validation](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands/blob/a7f4f2df774fbcbfa5099535b817b558f9412c2f/training/validation.jsonl) assignment. The questions and targets below are specific to this exercise. See the [full Speech Commands recipe](../speech_commands.md) for the larger classification task.

| Question and reference | [Training](examples/train.jsonl) | [Validation](examples/validation.jsonl) |
| --- | --- | --- |
| Choice, word among up, down, go → down | [down](examples/down/f839238a_nohash_0.wav) | [down](examples/down/28ef2a01_nohash_0.wav) |
| Noul, does the speaker say up? → true | [up](examples/up/9151f184_nohash_0.wav) | [up](examples/up/099d52ad_nohash_1.wav) |
| Score, number of words → one (index 1) | [go](examples/go/c1d39ce8_nohash_8.wav) | [go](examples/go/c6ee87a7_nohash_2.wav) |
