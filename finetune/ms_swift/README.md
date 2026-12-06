# Post-SFT audio decision training with ms-swift

Use the official Jev-Tiny checkpoint or a compatible supervised export to train the Choice, Noul and Score heads with sampled reinforcement learning for calibrated decisions (RLCD). This external plugin runs inside ms-swift's `swift sft` command. That command selects the decision trainer. The `jev_rlcd` loss applies RLCD during training and the exact calibration objective on validation data. The Jev processor reads the audio and the model scores the same decision position as native inference. [Qwen-Audio-Jev paper, §3.2](https://arxiv.org/abs/2610.21614) · [ms-swift decision training](https://github.com/modelscope/ms-swift/blob/36aa1d348f907508026deb510a954cc3325159fa/docs/source_en/BestPractices/Decision.md) · [Community request](https://github.com/modelscope/ms-swift/issues/10581)

## Install

Start in the Jev SDK repository with Python 3.12, FFmpeg on your path and a fresh virtual environment. The CPU example uses one process. Install a matching PyTorch and torchaudio build for your platform.

```bash
python -m pip install 'torch==2.10.0' 'torchaudio==2.10.0'
python -m pip install -e '.[hf]' 'pyarrow==21.0.0' \
  'ms-swift @ https://github.com/modelscope/ms-swift/archive/36aa1d348f907508026deb510a954cc3325159fa.tar.gz'
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --local-dir jev-tiny
```

## Prepare train and validation data

Use two manifests in the [native labelled JSONL format](../README.md). Each training record must have `split: "train"` and each validation record must have `split: "validation"`. Supply your own held-out recordings. The converter validates the references, keeps the Choice option order and resolves local audio paths relative to the source manifest. Keep those recordings accessible on the training machine. This plugin accepts offline requests, including paired audio.

```bash
python finetune/ms_swift/prepare.py --data train.jsonl --split train --output swift-train.jsonl
python finetune/ms_swift/prepare.py --data validation.jsonl --split validation --output swift-val.jsonl
```

## Run on CPU

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 ACCELERATE_USE_CPU=true \
swift sft --external_plugins finetune/ms_swift/plugin.py \
  --model ./jev-tiny --model_type qwen_audio_jev --task_type decision --loss_type jev_rlcd \
  --dataset swift-train.jsonl --val_dataset swift-val.jsonl \
  --tuner_type full --freeze_parameters_ratio 1 --trainable_parameters jev_decision_head. \
  --use_cpu true --device_map cpu --torch_dtype float32 --attn_impl sdpa \
  --bf16 false --fp16 false --gradient_checkpointing false \
  --strict true --max_length 2048 --lazy_tokenize true \
  --dataloader_num_workers 0 --dataset_num_proc 1 \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 1 --num_train_epochs 1 --learning_rate 0.0001 \
  --eval_strategy epoch --save_strategy epoch --report_to none --output_dir jev-rlcd
```

The full-checkpoint setting preserves the native tensor names. The freeze and trainable-parameter flags select only the decision heads for optimization. Allow about 3.8 GB for each float32 Tiny checkpoint, plus the original checkpoint. The trainer writes optimizer and random-generator state for resumption. Pass a saved `checkpoint-N` directory with `--resume_from_checkpoint` to continue the same run. Use the resulting checkpoint directory as the native SDK's `--checkpoint` for inference.

Inspect `eval_loss` for the exact validation objective. A lower value means the predicted distribution is closer to the reference under Brier discrepancy, with an additional ordinal term for Score. Sampled training loss and the trainer's argmax accuracy have different meanings. This recipe uses the SDK defaults of 32 samples and 0.05 clipping.

## Verified CPU run

A four-thread Apple M4 ran two optimizer steps with Tiny in float32. The smoke test used three Speech Commands v2 training recordings and three different validation recordings from the [published training split](../speech_commands.md). Each row below uses one recording per split.

| Head and reference | Training file | Validation file |
| --- | --- | --- |
| Choice, spoken word `down` among `up, down, go` | `down/f839238a_nohash_0.wav` | `down/28ef2a01_nohash_0.wav` |
| Noul, “Does the speaker say up?” (true) | `up/9151f184_nohash_0.wav` | `up/099d52ad_nohash_1.wav` |
| Score, number of spoken words (zero, one, two or more), index 1 | `go/c1d39ce8_nohash_8.wav` | `go/c6ee87a7_nohash_2.wav` |

With seed 42, batch size 3, constant learning rate 0.001 and two epochs, validation loss was 0.266260 before training, 0.033166 after step one and 0.001425 after step two. Native inference and the plugin produced identical valid logits on all three validation recordings, before and after training. The six decision-head tensors changed. The other 384 weight tensors matched the original after conversion to float32.

Resuming from the first checkpoint reproduced the uninterrupted run’s final 3,707,719,812-byte weights, SHA-256 `1dba3d1850ae4f3d52ce60b4f1e5f33736660035eae448c695a4608763381bef`. These six recordings check training, export and resume. Measure calibration and accuracy separately on a held-out test corpus before deploying a model.
