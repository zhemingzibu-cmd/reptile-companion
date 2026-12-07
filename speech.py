"""In-memory recording preparation and Simplified Chinese transcription."""
from __future__ import annotations

import io
import wave
from typing import Any

import numpy as np

from text_utils import simplified


def prepare_recording(data: bytes, enhance: bool = True) -> tuple[bytes, float]:
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("录音较长，请控制在 8 MB 内。")
    try:
        with wave.open(io.BytesIO(data), "rb") as recording:
            channels = recording.getnchannels()
            rate = recording.getframerate()
            if recording.getsampwidth() != 2 or channels not in (1, 2) or recording.getcomptype() != "NONE":
                raise ValueError("请用页面中的麦克风重新录音。")
            raw = recording.readframes(recording.getnframes())
    except (wave.Error, EOFError) as error:
        raise ValueError("没有读取到完整录音，请重新录一次。") from error
    if rate <= 0 or len(raw) / (2 * channels * rate) < 0.3:
        raise ValueError("录音太短，请说完一句话后再停止录音。")
    if len(raw) % (2 * channels):
        raise ValueError("录音数据不完整，请重新录一次。")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, channels).mean(axis=1) / 32768.0
    samples -= samples.mean()
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples * samples)))
    if peak < 2 / 32768 or rms < 1 / 32768:
        raise ValueError("录音接近静音，请检查麦克风输入设备，靠近一点再说。")
    gain = min(max(1.0, 0.075 / rms), 12.0, 0.9 / peak) if enhance else 1.0
    processed = np.clip(samples * gain, -0.99, 0.99)
    pcm = (processed * 32767).astype("<i2").tobytes()
    output = io.BytesIO()
    with wave.open(output, "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(rate)
        recording.writeframes(pcm)
    return output.getvalue(), gain


def transcribe_audio(client: Any, data: bytes, model: str, pet_name: str, enhance: bool = True) -> tuple[str, float]:
    audio, gain = prepare_recording(data, enhance)
    if not model.strip():
        raise ValueError("请填写语音转写模型。")
    prompt = simplified(
        "普通话，简体中文。爬宠照护术语：豹纹守宫、蜥蜴、蟋蟀、杜比亚、钙虫、"
        "面包虫、躲避屋、蜕皮、投喂、换水、称重。宠物名字：" + pet_name[:30] +
        "。保留原话里的数字、否定词和时间，不补充没有说出的经历。"
    )
    result = client.audio.transcriptions.create(model=model.strip(), file=("recording.wav", audio, "audio/wav"),
        language="zh", prompt=prompt, temperature=0)
    text = result if isinstance(result, str) else getattr(result, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("这次没有识别到文字，请先回听录音，再重录或重试。")
    return simplified(text.strip()), gain
