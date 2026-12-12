"""Extract segment-level acoustic features. Requires NumPy and Python 3.

Run: python extract_features.py
Features use 25 ms Hann frames with a 10 ms hop, a 2048-point FFT,
64 area-normalized HTK-scale triangular mel bands from 0 to Nyquist, and 13 MFCCs.
Means and population standard deviations summarize each segment.
Log mel values are natural-log powers (not dB). Audio is not normalized.
"""
import csv
import math
import wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'segment' / 'segments_manifest.csv'
OUTPUT = ROOT / 'acoustic_features.csv'
N_FFT, N_MELS, N_MFCC = 2048, 64, 13
EPS = 1e-12

def features(path):
    with wave.open(str(path), 'rb') as f:
        sr, channels, width, n = f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes()
        if width != 2 or channels != 1:
            raise ValueError(f'Expected mono 16-bit PCM WAV: {path}')
        x = np.frombuffer(f.readframes(n), dtype='<i2').astype(np.float64) / 32768.0
    frame_len, hop = round(.025 * sr), round(.010 * sr)
    if len(x) < frame_len:
        raise ValueError(f'Audio shorter than one frame: {path}')
    frames = np.lib.stride_tricks.sliding_window_view(x, frame_len)[::hop]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(frame_len), n=N_FFT, axis=1))
    power = spectrum ** 2
    freqs = np.fft.rfftfreq(N_FFT, 1 / sr)
    # HTK mel scale, area-normalized triangular filters.
    hz_to_mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    mel_to_hz = lambda mel: 700 * (10 ** (mel / 2595) - 1)
    edges = mel_to_hz(np.linspace(hz_to_mel(0), hz_to_mel(sr / 2), N_MELS + 2))
    rising = (freqs[None, :] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    falling = (edges[2:, None] - freqs[None, :]) / (edges[2:] - edges[1:-1])[:, None]
    filters = np.maximum(0, np.minimum(rising, falling)) * (2 / (edges[2:] - edges[:-2]))[:, None]
    logmel = np.log(np.maximum(power @ filters.T, EPS))
    k = np.arange(N_MFCC)[:, None]
    j = np.arange(N_MELS)[None, :]
    dct = np.cos(np.pi / N_MELS * (j + .5) * k) * np.sqrt(2 / N_MELS)
    dct[0] /= np.sqrt(2)
    mfcc = logmel @ dct.T
    mag_sum = np.maximum(spectrum.sum(axis=1), EPS)
    centroid = (spectrum @ freqs) / mag_sum
    bandwidth = np.sqrt((spectrum * (freqs[None, :] - centroid[:, None]) ** 2).sum(axis=1) / mag_sum)
    cumulative = np.cumsum(spectrum, axis=1)
    rolloff = freqs[np.minimum((cumulative < .85 * cumulative[:, -1, None]).sum(axis=1), len(freqs)-1)]
    flatness = np.exp(np.mean(np.log(np.maximum(power, EPS)), axis=1)) / np.maximum(power.mean(axis=1), EPS)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    zcr = np.mean(np.signbit(frames[:, 1:]) != np.signbit(frames[:, :-1]), axis=1)
    result = {}
    def summarize(name, values):
        result[name + '_mean'] = float(np.mean(values))
        result[name + '_std'] = float(np.std(values))
    for i in range(N_MELS): summarize(f'logmel_{i+1:02}', logmel[:, i])
    for i in range(N_MFCC): summarize(f'mfcc_{i:02}', mfcc[:, i])
    for name, value in [('rms', rms), ('spectral_centroid_hz', centroid), ('spectral_bandwidth_hz', bandwidth), ('spectral_rolloff_85_hz', rolloff), ('spectral_flatness', flatness), ('zero_crossing_rate', zcr)]:
        summarize(name, value)
    return result

def main():
    with MANIFEST.open(newline='', encoding='utf-8-sig') as source, OUTPUT.open('w', newline='', encoding='utf-8') as dest:
        reader = csv.DictReader(source)
        writer = None
        for i, row in enumerate(reader, 1):
            row['condition'] = Path(row['source_file']).stem.split('_', 1)[-1]
            row.update(features(MANIFEST.parent / Path(row['segment_file'])))
            if writer is None:
                writer = csv.DictWriter(dest, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if i % 250 == 0: print(f'Processed {i} segments', flush=True)
    print(f'Saved {i} segments to {OUTPUT}')

if __name__ == '__main__':
    main()
