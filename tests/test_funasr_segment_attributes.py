import struct
import tempfile
import unittest
import wave
from pathlib import Path

from examples.annotate_funasr_segments import annotate


class SegmentAttributesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.wav = Path(self.temp.name) / 'original.wav'
        # A stereo ramp makes an off-by-one or a channel mix-up observable.
        self.pcm = b''.join(struct.pack('<hh', i, -i) for i in range(11026))
        with wave.open(str(self.wav), 'wb') as audio:
            audio.setparams((2, 2, 11025, 0, 'NONE', 'not compressed'))
            audio.writeframes(self.pcm)

    @staticmethod
    def row(start, end, spk=0):
        return dict(text='transcript-only marker', spk=spk, start=start, end=end)

    def test_boundaries_and_independent_requests(self):
        rows = [self.row(1, 501), self.row(501, 1001, 'A'), self.row(420, 620)]
        calls = []

        def classify(request):
            with wave.open(request['audio'][0]) as segment:
                self.assertEqual(segment.getparams()[:3], (2, 2, 11025))
                data = segment.readframes(segment.getnframes())
            self.assertNotIn('transcript-only marker', str(request))
            calls.append((request['question_id'], data))
            return {'tested': True}

        result = annotate(self.wav, [{'sentence_info': rows}], classify)
        self.assertEqual([r['spk'] for r in result], [0, 'A', 0])
        for i, (start, end) in enumerate([(12, 5524), (5524, 11026), (4631, 6836)]):
            expected = self.pcm[4 * start:4 * end]
            self.assertEqual(calls[2*i:2*i+2], [('emotion', expected), ('variety', expected)])
            self.assertEqual(result[i]['status'], 'ok')
            self.assertEqual(result[i]['emotion'], {'tested': True})
            self.assertEqual(result[i]['variety'], {'tested': True})
            self.assertEqual(result[i]['text'], rows[i]['text'])

    def test_empty_and_short(self):
        def unexpected(_):
            self.fail('a skipped segment should not invoke the model')
        result = annotate(self.wav, {'sentence_info': [self.row(4, 4), self.row(4, 16)]}, unexpected)
        self.assertEqual([r['status'] for r in result], ['empty', 'too_short'])
        self.assertTrue(all('emotion' not in r and 'variety' not in r for r in result))
        self.assertEqual(annotate(self.wav, {'sentence_info': []}, unexpected), [])

    def test_thirteen_milliseconds_at_non_native_rate_is_scored(self):
        result = annotate(self.wav, {"sentence_info": [self.row(0, 13)]}, lambda _: {})
        self.assertEqual(result[0]["status"], "ok")

    def test_wrong_transcript_rejected_before_inference(self):
        for item in [[], [{}, {}], {}, {'sentence_info': [dict(start=0, end=1)]},
                     *[{'sentence_info': [self.row(1, 201), self.row(a, b)]}
                       for a, b in [(-1, 5), (7, 6), (5, 1002), (1.5, 8), (True, 8)]]]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                annotate(self.wav, item, lambda _: self.fail('invalid input reached the model'))
