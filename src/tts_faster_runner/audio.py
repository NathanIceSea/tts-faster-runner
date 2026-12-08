import io
import math
import wave

import numpy as np

from .messages import Text

RATE = 24000
MAX_SAMPLE_BYTES = 12 * 1024 * 1024
# Samples serve as reference audio, so their length is bounded; generations longer than this cannot be kept as samples.
SAMPLE_SECONDS = (0.25, 120)


def sample_length_ok(seconds):
    return SAMPLE_SECONDS[0] <= seconds <= SAMPLE_SECONDS[1]


def read_wav(data):
    try:
        with wave.open(io.BytesIO(data), "rb") as source:
            channels, width, rate, count = (
                source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getnframes()
            )
            if channels not in (1, 2) or width != 2 or not 8000 <= rate <= 96000:
                raise ValueError(Text("error.wavFormat"))
            if not sample_length_ok(count / rate):
                raise ValueError(Text("error.wavDuration"))
            frames = source.readframes(count)
            if len(frames) != count * channels * width:
                raise ValueError(Text("error.wavIncomplete"))
    except (wave.Error, EOFError) as exc:
        raise ValueError(Text("error.wavInvalid")) from exc
    samples = np.frombuffer(frames, dtype="<i2").reshape(-1, channels)
    return samples.astype(np.float32).mean(axis=1) / 32768.0, rate


def resample(samples, source_rate, rate=RATE):
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if source_rate == rate:
        return samples
    from scipy.signal import resample_poly
    divisor = math.gcd(source_rate, rate)
    return resample_poly(samples, rate // divisor, source_rate // divisor)


def pcm16(samples):
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError(Text("error.noAudio"))
    return np.rint(np.clip(samples, -1, 32767 / 32768) * 32768).astype("<i2").tobytes()


def wav_bytes(pcm, rate=RATE):
    target = io.BytesIO()
    with wave.open(target, "wb") as sink:
        sink.setparams((1, 2, rate, 0, "NONE", ""))
        sink.writeframes(pcm)
    return target.getvalue()


def time_stretch(samples, speed):
    """Change duration with waveform-similarity overlap and add."""
    if speed == 1:
        return samples
    length = max(1, round(len(samples) / speed))
    hop = RATE // 50
    window = 2 * hop
    radius = RATE // 125
    padded = np.pad(samples, (0, window + radius))
    out = np.zeros(length + window, dtype=np.float32)
    out[:window] = padded[:window]
    fade = np.linspace(0, 1, hop, endpoint=False, dtype=np.float32)
    for offset in range(hop, length, hop):
        target = min(round(offset * speed), len(samples))
        left, right = max(0, target - radius), min(len(samples), target + radius)
        overlap = out[offset:offset + hop]
        search = padded[left:right + hop]
        corr = np.correlate(search, overlap, mode="valid")
        energy = np.cumsum(np.concatenate(([0.0], np.square(search, dtype=np.float64))))
        scores = corr / np.sqrt(energy[hop:] - energy[:-hop] + 1e-12)
        # Prefer the requested time when the overlap is silent or equally good.
        scores -= 1e-5 * np.abs(np.arange(left, right + 1) - target)
        start = left + int(scores.argmax())
        out[offset:offset + hop] = overlap * (1 - fade) + padded[start:start + hop] * fade
        out[offset + hop:offset + window] = padded[start + hop:start + window]
    return out[:length]


def encode(samples, response_format, speed=1.0):
    pcm = pcm16(time_stretch(samples, speed))
    if response_format == "wav":
        return wav_bytes(pcm), "audio/wav"
    if response_format == "pcm":
        return pcm, "audio/pcm"
    import lameenc
    encoder = lameenc.Encoder()
    encoder.set_in_sample_rate(RATE)
    encoder.set_channels(1)
    encoder.set_bit_rate(64)
    encoder.set_quality(2)
    return bytes(encoder.encode(pcm) + encoder.flush()), "audio/mpeg"
