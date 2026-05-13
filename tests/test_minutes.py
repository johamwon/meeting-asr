import unittest

from app.schemas import Segment
from app.services.diarization import speaker_stats
from app.services.summarizer import LocalMinutesGenerator


class MinutesTests(unittest.TestCase):
    def test_generates_local_minutes(self):
        segments = [
            Segment(start=0, end=3, speaker="发言人 1", text="我们今天确认采用本地小模型完成录音转写。"),
            Segment(start=4, end=8, speaker="发言人 2", text="会后请张三整理测试音频，并在下周提交验证结果。"),
            Segment(start=9, end=12, speaker="发言人 1", text="是否需要支持更多音频格式？"),
        ]
        stats = speaker_stats(segments)
        minutes = LocalMinutesGenerator().generate(segments, stats, "demo.wav")

        self.assertIn("本地小模型", minutes.summary)
        self.assertEqual(len(minutes.speaker_stats), 2)
        self.assertTrue(minutes.decisions)
        self.assertTrue(minutes.action_items)
        self.assertTrue(minutes.open_questions)


if __name__ == "__main__":
    unittest.main()
