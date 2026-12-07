import io
import sys
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speech import prepare_recording, transcribe_audio
from text_utils import simplified


def sample_recording(amplitude=100, seconds=1.0):
    samples = (np.sin(np.arange(int(16000 * seconds)) * (2 * np.pi * 220 / 16000)) * amplitude).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(16000)
        recording.writeframes(samples.tobytes())
    return buffer.getvalue()


class SpeechTests(unittest.TestCase):
    def test_quiet_recording_gains_volume_without_clipping(self):
        prepared, gain = prepare_recording(sample_recording())
        with wave.open(io.BytesIO(prepared), "rb") as recording:
            self.assertEqual(recording.getframerate(), 16000)
            samples = np.frombuffer(recording.readframes(recording.getnframes()), dtype="<i2")
        self.assertGreater(gain, 1)
        self.assertGreater(np.max(np.abs(samples)), 1000)
        self.assertLess(np.max(np.abs(samples)), 32767)

    def test_enhancement_can_be_disabled(self):
        _, gain = prepare_recording(sample_recording(), enhance=False)
        self.assertEqual(gain, 1)

    def test_silence_and_short_audio_do_not_call_transcription(self):
        def forbidden(**kwargs):
            self.fail("Invalid recording must not reach an external model")
        client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=forbidden)))
        for audio in (sample_recording(amplitude=0), sample_recording(seconds=0.1)):
            with self.assertRaises(ValueError):
                transcribe_audio(client, audio, "test-model", "测试")

    def test_transcription_uses_chinese_hints_and_returns_simplified(self):
        requests = []
        def create(**kwargs):
            requests.append(kwargs)
            return SimpleNamespace(text="餵了3隻蟋蟀，還沒有看到它吃。")
        client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
        result, gain = transcribe_audio(client, sample_recording(), "test-model", "测试守宫")
        self.assertEqual(result, "喂了3只蟋蟀，还没有看到它吃。")
        self.assertEqual(requests[0]["language"], "zh")
        self.assertEqual(requests[0]["temperature"], 0)
        self.assertIn("蟋蟀", requests[0]["prompt"])
        self.assertIn("简体中文", requests[0]["prompt"])
        self.assertGreater(gain, 1)

    def test_empty_transcript_reports_failure(self):
        client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(text=" "))))
        with self.assertRaisesRegex(ValueError, "没有识别到文字"):
            transcribe_audio(client, sample_recording(), "test-model", "测试")

    def test_conversion_preserves_numbers_and_negation(self):
        self.assertEqual(simplified("體重51.5克，還沒餵食。"), "体重51.5克，还没喂食。")


if __name__ == "__main__":
    unittest.main()
