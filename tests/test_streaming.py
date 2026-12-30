"""Streaming prompt, native 160 ms frontend, causal prefix and resident-session checks."""
import copy
import json
from pathlib import Path
import unittest
import tempfile
from unittest import mock

from qwen_audio_jev.protocol import (bundle_for, normalize_request, stream_response_for,
                                     validate_stream_response)
import test_hf as hf_tests
from streaming_fixtures import aligned_tokenizer

AUDIO = str(Path(__file__).resolve().parents[1] / 'examples/audios/noul-reference.wav')


class StreamingProtocolTests(unittest.TestCase):
    def test_reject_malformed_steps_and_boolean_chunk_metadata(self):
        request = normalize_request(dict(task="score", question="SNR?", criteria=["low", "high"],
                                        audio=AUDIO, streaming=True))
        data = bundle_for(request)
        response = stream_response_for(data, [[.8, .2]], 2559)
        step = response["steps"][0]
        for steps in (None, [None], [{}], [{**step, "step": True}],
                      [{**step, "padded_samples": True}], [{**step, "score_level": False}]):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                validate_stream_response(data, {**response, "steps": steps})
        with self.assertRaises(ValueError):
            validate_stream_response(data, {**response, "padded_samples": True})

    def test_stream_validation_uses_criteria_order_after_json_round_trip(self):
        for task, criteria in (("choice", ["speech", "music"]), ("score", ["low", "high"])):
            with self.subTest(task=task):
                request = normalize_request(dict(task=task, question="Rate this clip", criteria=criteria,
                                                audio=AUDIO, streaming=True))
                data = bundle_for(request)
                response = stream_response_for(data, [[.8, .2], [.3, .7]], 3000)
                for step in response["steps"]:
                    answer = step["response"]["answers"]["q1"]
                    answer["probabilities"] = dict(reversed(answer["probabilities"].items()))
                decoded = json.loads(json.dumps(response))
                self.assertEqual(validate_stream_response(data, decoded), response)
                decoded["steps"][0]["end_sample"] += 1
                with self.assertRaises(ValueError):
                    validate_stream_response(data, decoded)

    def test_one_stream_and_explicit_padding_are_required(self):
        base = dict(task="noul", question="Speech?", audio=AUDIO, streaming=True)
        for changes in ({"streaming": "true"}, {"audio": [AUDIO, AUDIO]},
                        {"pad_final_chunk": "yes"}, {"streaming": False, "pad_final_chunk": True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                normalize_request({**base, **changes})

    def test_prompt_and_timestamps_preserve_all_decisions(self):
        request = normalize_request(dict(task="score", question="SNR?", criteria=["low", "high"],
                                        score_values=[-10, 30], audio=AUDIO, streaming=True))
        data = bundle_for(request)
        data["checkpoint"] = {"variant": "tiny"}
        system = data["example"]["messages"][0]["content"]
        self.assertEqual(json.loads(system.split("\n\n", 1)[1])["questions"]["q1"]["criteria"],
                         {"0": "low", "1": "high"})
        self.assertEqual(data["example"]["messages"][1]["content"], "<|audio_start|>")
        response = stream_response_for(data, [[.8, .2], [.3, .7]], 3000)
        self.assertEqual(response["steps"][0]["response"]["model"], "qwen-audio-3.1-jev-tiny")
        self.assertEqual(response["padded_samples"], 2120)
        self.assertEqual([s["score_level"] for s in response["steps"]], [0, 1])
        self.assertEqual([s["end_sample"] for s in response["steps"]], [2560, 3000])
        self.assertEqual(validate_stream_response(data, response), response)
        for changes in ({"sample_rate": 8000}, {"padded_samples": 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_stream_response(data, {**response, **changes})
        bad = copy.deepcopy(response)
        bad["steps"][0]["time_seconds"] = 99
        with self.assertRaises(ValueError):
            validate_stream_response(data, bad)


@unittest.skipUnless(hf_tests.hf_available(), "Optional torch and Transformers")
class NativeStreamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from qwen_audio_jev.hf import JevForAudioDecision
        from qwen_audio_jev.hf.processing_jev import JevProcessor
        torch.manual_seed(17)
        cls.tokenizer = aligned_tokenizer()
        import numpy as np
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        filters = Path(cls.temp.name) / 'mel_filters.npz'
        np.savez(filters, mel_128=np.ones((128, 201), dtype=np.float32))
        cls.processor = JevProcessor(cls.tokenizer, filters, audio_downsample=16)
        config = hf_tests.NativeHFTests.config("tiny")
        config.text_config.vocab_size = len(cls.tokenizer)
        config.audio_config["input_size"] = 128
        cls.model = JevForAudioDecision(config).eval().requires_grad_(False)

    def test_chunk_frontend_and_token_layout_match_current_streaming_contract(self):
        import torch
        from qwen_audio_jev.hf.streaming_jev import chunk_features, packed_stream, stream_prefix
        request = normalize_request(dict(task="noul", question="Is human speech active now?",
                                        audio=AUDIO, question_id="vad", streaming=True))
        prefix, marker = stream_prefix(self.processor, request)
        self.assertEqual(marker, self.tokenizer.convert_tokens_to_ids('<decide_streaming>'))
        wave = torch.randn(2560 * 3)
        speech = chunk_features(self.processor, wave)
        for i, features in enumerate(speech):
            self.assertEqual(tuple(features.shape), (16, 128))
            torch.testing.assert_close(features, chunk_features(self.processor, wave[i*2560:(i+1)*2560])[0])
        data = packed_stream(prefix, marker, speech, 2048)
        self.assertEqual(data["input_ids"][0].tolist(), prefix + [0, marker] * 3)
        self.assertEqual(data["decision_positions"], [len(prefix) + 1 + i * 2 for i in range(3)])
        self.assertEqual(data["fake_token_len"], [1, 1, 1])
        with torch.inference_mode():
            full = self.model(**data)
            short = self.model(**packed_stream(prefix, marker, speech[:2], 2048))
            altered = list(speech[:2]) + chunk_features(self.processor, torch.randn(2560) * 4)
            future = self.model(**packed_stream(prefix, marker, altered, 2048))
        for name in ("choice_logits", "noul_logits", "score_logits"):
            torch.testing.assert_close(getattr(full, name)[:, :2], getattr(short, name), rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(getattr(full, name)[:, :2], getattr(future, name)[:, :2], rtol=0, atol=0)

    def test_session_scales_pcm16_and_preserves_float_packets(self):
        import numpy as np
        import torch
        from qwen_audio_jev.hf.streaming_jev import JevStreamingSession

        def session():
            return JevStreamingSession(self.model, self.processor, task="noul", question="Speech?")

        pcm = np.array([-32768, -1, 0, 1, 32767], dtype=np.int16)
        encoded, reference = session(), session()
        self.assertEqual(encoded.push(pcm), [])
        self.assertEqual(reference.push(pcm.astype(np.float32) / 32768), [])
        torch.testing.assert_close(encoded.buffer, reference.buffer, rtol=0, atol=0)
        # The same scale applies even when an entire packet is very quiet.
        quiet = torch.ones(2560, dtype=torch.int16)
        self.assertEqual(encoded.push(quiet), reference.push(quiet.float() / 32768))
        self.assertEqual(encoded.finish(pad_final_chunk=True), reference.finish(pad_final_chunk=True))
        original = session()
        original.push(torch.tensor([0.5, -1.25], dtype=torch.float64))
        self.assertEqual(original.buffer.tolist(), [0.5, -1.25])

    def test_session_rejects_ambiguous_sample_formats_before_buffering(self):
        import torch
        from qwen_audio_jev.hf.streaming_jev import JevStreamingSession

        session = JevStreamingSession(self.model, self.processor, task="noul", question="Speech?")
        session.push([0.25])
        for packet in (torch.tensor([1], dtype=torch.uint8), torch.tensor([1], dtype=torch.int32),
                       [1, 0], [True], torch.tensor([1+2j])):
            with self.subTest(packet=packet), self.assertRaisesRegex(ValueError, "PCM16"):
                session.push(packet)
            self.assertEqual(session.buffer.tolist(), [0.25])

    def test_resident_session_emits_per_chunk_and_matches_file_decoding(self):
        import torch
        from qwen_audio_jev.hf.streaming_jev import (JevStreamingSession, chunk_features,
                                                   packed_stream, probabilities_for)
        for task, criteria in (("choice", {"B": "bird", "A": "dog"}),
                               ("noul", None), ("score", ["low", "high"])):
            with self.subTest(task=task):
                session = JevStreamingSession(self.model, self.processor, task=task,
                                              question="Question?", criteria=criteria)
                wave = torch.randn(2560 * 2 + 123)
                self.assertEqual(session.push(wave[:1000]), [])
                steps = session.push(wave[1000:5120])
                self.assertEqual(len(steps), 2)
                self.assertEqual(steps[0]["response"]["model"], "qwen-audio-3.1-jev-tiny")
                session.push(wave[5120:])
                with self.assertRaisesRegex(ValueError, "Partial"):
                    session.finish()
                tail = session.finish(pad_final_chunk=True)
                self.assertEqual(tail[0]["end_sample"], len(wave))
                self.assertEqual(tail[0]["padded_samples"], 2437)
                padded = torch.nn.functional.pad(wave, (0, 2437))
                speech = chunk_features(self.processor, padded)
                with torch.inference_mode():
                    out = self.model(**packed_stream(session.prefix, session.marker, speech, 2048))
                count = len(session.bundle["request"]["questions"]["q1"]["criteria"])
                probabilities = probabilities_for(out, task, count, streaming=True)
                expected = stream_response_for(session.bundle, probabilities, len(wave))
                for actual, wanted in zip(steps + tail, expected["steps"]):
                    a, b = actual["response"]["answers"]["q1"], wanted["response"]["answers"]["q1"]
                    if task == "noul":
                        self.assertAlmostEqual(a["noul"], b["noul"], places=5)
                    else:
                        torch.testing.assert_close(torch.tensor(list(a["probabilities"].values())),
                                                   torch.tensor(list(b["probabilities"].values())), rtol=1e-4, atol=1e-5)
                with self.assertRaisesRegex(ValueError, "closed"):
                    session.push(torch.zeros(2560))

    def test_encoder_restores_attachment_and_window_order_after_length_sort(self):
        import torch

        chunks = [torch.randn(n, 128) for n in (77, 16, 48, 33)]
        with mock.patch.dict(self.model.config.audio_config, window_size=32, max_windows_per_batch=2):
            with torch.inference_mode():
                # Short tails get encoded before earlier full windows.
                expected = [self.model.encode_audio([value])[0] for value in chunks]
                actual = self.model.encode_audio(chunks)
        self.assertEqual(len(actual), len(chunks))
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)

    def test_multi_window_packet_batches_the_frontend_without_changing_step_order(self):
        import torch
        from qwen_audio_jev.hf.streaming_jev import JevStreamingSession, CHUNK_SAMPLES

        self.processor._prepare_frontend()
        frontend = self.processor.frontend
        samples = torch.randint(-32768, 32768, (18 * CHUNK_SAMPLES + 135,), dtype=torch.int16)
        for use_cache in (False, True):
            def session():
                return JevStreamingSession(self.model, self.processor, task="noul",
                                           question="Speech?", use_cache=use_cache)

            with self.subTest(use_cache=use_cache):
                reference = session()
                expected = []
                for packet in samples.split(CHUNK_SAMPLES):
                    expected.extend(reference.push(packet))
                expected.extend(reference.finish(pad_final_chunk=True))

                burst = session()
                with mock.patch.object(frontend, "log_mel_spectrogram",
                                       wraps=frontend.log_mel_spectrogram) as mel:
                    self.assertEqual(burst.push(samples[:120]), [])
                    mel.assert_not_called()
                    steps = burst.push(samples[120:])
                    sizes = [call.args[0].shape[0] for call in mel.call_args_list]
                    self.assertEqual(sum(sizes), 18)
                    self.assertLess(len(sizes), 18)
                    self.assertLess(max(sizes), 18)
                steps.extend(burst.finish(pad_final_chunk=True))
                self.assertEqual(steps, expected)

    def test_session_reuses_only_complete_audio_batches_and_retries_atomically(self):
        import torch
        from qwen_audio_jev.hf.streaming_jev import JevStreamingSession, chunk_features, packed_stream, probabilities_for
        from qwen_audio_jev.protocol import stream_step_for

        windows = torch.randn(5, 2560)
        session = JevStreamingSession(self.model, self.processor, task="noul", question="Speech?")
        encode = self.model.encode_audio
        batch_sizes = []

        def counting(speech):
            batch_sizes.append(len(speech))
            if len(batch_sizes) == 3:
                raise RuntimeError("interrupted push")
            return encode(speech)

        with mock.patch.dict(self.model.config.audio_config, max_windows_per_batch=2):
            with mock.patch.object(self.model, "encode_audio", side_effect=counting):
                with self.assertRaisesRegex(RuntimeError, "interrupted push"):
                    session.push(-windows[:3].flatten())
                actual = session.push(windows.flatten())
            self.assertEqual(batch_sizes, [1, 2, 1, 1, 2, 1, 2, 1])
            self.assertEqual(session.finish(), [])
            features = []
            with torch.inference_mode():
                for index, window in enumerate(windows, 1):
                    features.extend(chunk_features(self.processor, window))
                    batch = packed_stream(session.prefix, session.marker, features, 2048, all_positions=False)
                    output = self.model(**batch)
                    probability = probabilities_for(output, "noul", 2)
                    self.assertEqual(actual[index-1], stream_step_for(session.bundle, probability, index, index*2560))

    def test_original_forward_contract_for_custom_models_and_audio_batch_sizes(self):
        import torch
        from qwen_audio_jev.hf import JevForAudioDecision
        from qwen_audio_jev.hf.streaming_jev import JevStreamingSession

        class CustomModel(JevForAudioDecision):
            def forward(self, input_ids, speech, feature_beg, fake_token_len, decision_position):
                return super().forward(input_ids, speech, feature_beg, fake_token_len, decision_position)

        custom = CustomModel(self.model.config).eval()
        with self.assertRaisesRegex(ValueError, "native Jev"):
            JevStreamingSession(custom, self.processor, task="noul", question="Speech?", use_cache=True)
        with mock.patch.dict(self.model.config.audio_config, max_windows_per_batch=2.0):
            for model in (self.model, custom):
                with self.subTest(model=type(model).__name__):
                    session = JevStreamingSession(model, self.processor, task="noul", question="Speech?")
                    self.assertEqual(len(session.push(torch.randn(3 * 2560))), 3)
        session = JevStreamingSession(custom, self.processor, task="noul", question="Speech?")
        self.assertEqual(len(session.push(torch.randn(2560))), 1)

    def test_open_session_recomputes_history_when_encoder_settings_change(self):
        from contextlib import nullcontext
        import torch
        from qwen_audio_jev.hf.streaming_jev import JevStreamingSession

        windows = torch.randn(4, 2560)
        for setting in ("batch size", "dtype", "autocast"):
            with self.subTest(setting=setting):
                model = copy.deepcopy(self.model)
                model.config.audio_config["max_windows_per_batch"] = 2
                cached = JevStreamingSession(model, self.processor, task="noul", question="Speech?")
                original = JevStreamingSession(model, self.processor, task="noul", question="Speech?")
                original._audio_groups = None  # Run the complete-prefix model on identical frontend features.
                before = windows[:2].flatten()
                self.assertEqual(cached.push(before), original.push(before))
                if setting == "batch size":
                    model.config.audio_config["max_windows_per_batch"] = 3
                elif setting == "dtype":
                    model.bfloat16()
                amp = torch.autocast("cpu", dtype=torch.bfloat16) if setting == "autocast" else nullcontext()
                with amp:
                    with mock.patch.object(model, "encode_audio", wraps=model.encode_audio) as encode:
                        actual = cached.push(windows[2:].flatten())
                        self.assertEqual([len(args[0]) for args, _ in encode.call_args_list], [3, 4])
                    self.assertEqual(actual, original.push(windows[2:].flatten()))

    def test_incremental_decoder_consumes_each_token_once_and_keeps_session_histories_separate(self):
        import torch
        from qwen_audio_jev import JevStreamingSession

        question = dict(task="score", question="Quality?", criteria=["poor", "okay", "good"],
                        score_values=[1, 3, 5])

        def new():
            return JevStreamingSession(self.model, self.processor, **question, use_cache=True)

        audio = torch.randn(3 * 2560 + 93)
        first, second = new(), new()
        decoder = self.model._decoder
        with mock.patch.object(decoder, "forward", wraps=decoder.forward) as forward:
            self.assertEqual(first.push(audio[:320]), [])
            steps = first.push(audio[320:5120])
            lengths = [call.kwargs["inputs_embeds"].shape[1] for call in forward.call_args_list]
            self.assertEqual(lengths, [len(first.prefix) + 2, 1, 1])
        other = second.push(-audio)
        steps.extend(first.push(audio[5120:]))
        steps.extend(first.finish(pad_final_chunk=True))
        self.assertEqual(steps[-1]["end_sample"], len(audio))
        self.assertEqual(steps[-1]["padded_samples"], 2560 - 93)
        alone = new()
        self.assertEqual(other, alone.push(-audio))
        whole = new()
        self.assertEqual(steps, whole.push(audio) + whole.finish(pad_final_chunk=True))
        reference = JevStreamingSession(self.model, self.processor, **question)
        expected = reference.push(audio) + reference.finish(pad_final_chunk=True)
        for actual, matched in zip(steps, expected):
            a = actual["response"]["answers"]["q1"]
            b = matched["response"]["answers"]["q1"]
            torch.testing.assert_close(torch.tensor(list(a["probabilities"].values())),
                                       torch.tensor(list(b["probabilities"].values())), atol=1e-4, rtol=1e-4)
            self.assertAlmostEqual(a["mapped_score"], b["mapped_score"], places=3)

    def test_incremental_session_replays_under_new_precision(self):
        import torch
        from qwen_audio_jev import JevStreamingSession

        question = dict(task="noul", question="Speech?")
        with self.assertRaisesRegex(ValueError, "boolean"):
            JevStreamingSession(self.model, self.processor, **question, use_cache=1)
        initial = JevStreamingSession(self.model, self.processor, **question, use_cache=True)
        fresh = JevStreamingSession(self.model, self.processor, **question, use_cache=True)
        samples = torch.randn(3 * 2560)
        initial.push(samples[:2560])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            # Replay the actual FP32 feature received before autocast was enabled.
            with mock.patch("qwen_audio_jev.hf.streaming_jev.chunk_features", return_value=initial.speech):
                fresh.push(samples[:2560])
            self.assertEqual(initial.push(samples[2560:]), fresh.push(samples[2560:]))

    def test_incremental_session_recovers_after_a_partially_advanced_decoder(self):
        import torch
        from qwen_audio_jev import JevStreamingSession

        question = dict(task="noul", question="Speech?", use_cache=True)
        actual = JevStreamingSession(self.model, self.processor, **question)
        expected = JevStreamingSession(self.model, self.processor, **question)
        audio = torch.randn(4 * 2560)
        self.assertEqual(actual.push(audio[:2750]), expected.push(audio[:2750]))
        decoder = self.model._decoder
        forward = decoder.forward
        calls = []

        def interrupt(**kwargs):
            response = forward(**kwargs)
            calls.append(response)
            if len(calls) == 3:
                raise RuntimeError("interrupted with decoder history partially updated")
            return response

        with mock.patch.object(decoder, "forward", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                actual.push(-audio[2750:])
        self.assertEqual(actual.push(audio[2750:]), expected.push(audio[2750:]))
        self.assertEqual(actual.finish(), [])

    def test_file_padding_and_context_overflow_are_explicit(self):
        import torch
        from qwen_audio_jev.hf.streaming_jev import streaming_inputs, JevStreamingSession
        self.processor._prepare_frontend()
        request = dict(task="noul", question="Speech?", audio=AUDIO, streaming=True)
        with mock.patch("qwen_audio_jev._vendor.funasr.utils.load_utils.load_audio", return_value=torch.ones(3000)):
            with self.assertRaisesRegex(ValueError, "partial"):
                streaming_inputs(self.processor, request)
            inputs, samples = streaming_inputs(self.processor, request, pad_final_chunk=True)
            self.assertEqual(samples, 3000)
            self.assertEqual(len(inputs["decision_positions"]), 2)
        session = JevStreamingSession(self.model, self.processor, task="noul", question="Speech?")
        old_cap = self.processor.max_length
        try:
            self.processor.max_length = len(session.prefix) + 2
            with self.assertRaisesRegex(ValueError, "context"):
                session.push(torch.zeros(5120))
            self.assertEqual(session.speech, [])
            self.assertEqual(session.buffer.numel(), 0)
        finally:
            self.processor.max_length = old_cap
