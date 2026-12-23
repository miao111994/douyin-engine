import unittest
from unittest.mock import patch

from editing.transcribe import parse_groq_response, transcribe


class TestGroqTranscribe(unittest.TestCase):
    def test_parse_word_and_segment_timestamps(self):
        data = {"segments": [{"start": 0.0, "end": 2.0, "text": " 直接两个巴子 "}],
                "words": [{"start": 0.7, "end": 1.1, "word": "直接"},
                          {"start": 1.1, "end": 2.0, "word": "两个巴子"}],
                "language": "zh", "duration": 25.0,
                "_model": "whisper-large-v3", "_latency_s": 2.08}
        r = parse_groq_response(data)
        self.assertEqual(r["backend"], "groq")
        self.assertEqual(r["segments"][0]["text"], "直接两个巴子")
        self.assertEqual(r["words"][1]["start"], 1.1)

    def test_groq_failure_falls_back_local(self):
        local = {"segments": [], "words": [], "backend": "local"}
        with patch("editing.transcribe.transcribe_groq",
                   side_effect=RuntimeError("429")), \
             patch("editing.transcribe._transcribe_local", return_value=local):
            r = transcribe("x.mp4", backend="groq")
        self.assertEqual(r["backend"], "local")
        self.assertIn("fallback_from", r)

    def test_local_backend_skips_groq(self):
        local = {"segments": [], "words": [], "backend": "local"}
        with patch("editing.transcribe.transcribe_groq") as g, \
             patch("editing.transcribe._transcribe_local", return_value=local):
            transcribe("x.mp4", backend="local")
        g.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class SenseVoiceConsensusTest(unittest.TestCase):
    def test_parse_sensevoice_segments(self):
        from editing.transcribe import parse_sensevoice_result
        r = parse_sensevoice_result(
            "我都不好意思。其实里面穿了个背心。",
            ["我", "都", "不", "好", "意", "思", "。",
             "其", "实", "里", "面", "穿", "了", "个", "背", "心", "。"],
            [39.6, 39.84, 39.96, 40.08, 40.2, 40.32, 40.5,
             45.72, 45.84, 46.02, 46.14, 46.32, 46.5, 46.62, 46.74, 46.9, 47.1])
        self.assertEqual([s["text"] for s in r["segments"]],
                         ["我都不好意思", "其实里面穿了个背心"])
        self.assertEqual(r["backend"], "sensevoice")

    def test_consensus_audit_flags_zero_duration_and_disagreement(self):
        from editing.transcribe import consensus_audit
        primary = {"segments": [{"start": 39.6, "end": 40.6,
                                 "text": "我都不好意思"}]}
        cross = {"segments": [{"start": 39.5, "end": 40.6,
                               "text": "老婆都不好意思"}],
                 "words": [{"start": 39.78, "end": 39.78, "word": "婆"}]}
        audit = consensus_audit(primary, cross)
        self.assertFalse(audit["agree"])
        types = [i["type"] for i in audit["issues"]]
        self.assertIn("zero_duration_word", types)
        self.assertIn("text_disagreement", types)
