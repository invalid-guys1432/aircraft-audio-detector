"""Train or run the AeroSense aircraft sound classifier."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np


WINDOW_SECONDS = 5
N_FFT = 2048
WINDOW = np.hanning(N_FFT)
BAND_EDGES = np.geomspace(45, 7500, 33)


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        channels = wav.getnchannels()
        if wav.getsampwidth() != 2 or rate < 16000:
            raise ValueError(f"Expected 16-bit PCM WAV at 16 kHz or higher: {path}")
        data = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return rate, data.reshape(-1, channels).mean(axis=1) / 32768


def read_audio(path):
    if path.suffix.lower() != ".mp3":
        return read_wav(path)
    path = path.resolve(strict=True)
    ffmpeg = shutil.which("ffmpeg")
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "decoded.wav"
        decoder_options = {}
        if ffmpeg:
            command = [ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
                       "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", str(output)]
        elif os.name == "nt":
            source = Path(directory) / "source.mp3"
            shutil.copyfile(path, source)
            output.touch()
            powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            script = Path(__file__).resolve().with_name("decode_mp3.ps1")
            command = [str(powershell), "-NoProfile", "-NonInteractive", "-Command", "-"]
            decoder_options = {
                "input": "& {\n" + script.read_text(encoding="utf-8")
                         + "\n} $env:AEROSENSE_MP3_INPUT $env:AEROSENSE_WAV_OUTPUT\n\n",
                "env": {**os.environ, "AEROSENSE_MP3_INPUT": str(source),
                        "AEROSENSE_WAV_OUTPUT": str(output)},
            }
        else:
            raise ValueError("MP3 prediction requires FFmpeg on PATH on this platform.")
        result = subprocess.run(command, capture_output=True, text=True, errors="replace",
                                **decoder_options)
        if result.returncode or not output.exists() or not output.stat().st_size:
            detail = result.stderr.strip() or result.stdout.strip()
            raise ValueError(f"Could not decode MP3: {detail}")
        return read_wav(output)


def features(samples, rate):
    size = round(N_FFT * rate / 22050)
    hop = size // 2
    taper = WINDOW if size == N_FFT else np.hanning(size)
    if len(samples) < size:
        samples = np.pad(samples, (0, size - len(samples)))
    frames = np.lib.stride_tricks.sliding_window_view(samples, size)[::hop]
    power = abs(np.fft.rfft(frames * taper)) ** 2
    bins = np.fft.rfftfreq(size, 1 / rate)
    edges = np.searchsorted(bins, BAND_EDGES)
    cumulative = np.pad(np.cumsum(power, axis=1), ((0, 0), (1, 0)))
    bands = np.maximum(cumulative[:, edges[1:]] - cumulative[:, edges[:-1]], 0)
    spectrum = np.log1p(1000 * bands / (bands.sum(axis=1, keepdims=True) + 1e-10))
    rms = np.sqrt(np.mean(frames**2, axis=1))
    peak_ratio = power[:, edges[0]:edges[-1]].max(axis=1) / (power.sum(axis=1) + 1e-10)
    frame_features = np.column_stack((spectrum, np.log(rms + 1e-6), peak_ratio))
    return np.concatenate((frame_features.mean(axis=0), frame_features.std(axis=0)))


def windows(samples, rate):
    if not len(samples):
        raise ValueError("Audio segment is empty")
    size = WINDOW_SECONDS * rate
    starts = list(range(0, max(len(samples) - size + 1, 1), size))
    tail = len(samples) - size
    if tail > starts[-1]:
        starts.append(tail)
    return np.stack([features(samples[start:start + size], rate) for start in starts])


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -60, 60)))


def fit(x, y, seed):
    rng = np.random.default_rng(seed)
    mean, scale = x.mean(axis=0), x.std(axis=0).clip(1e-5)
    x = np.clip((x - mean) / scale, -10, 10)
    w1 = rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], 32))
    b1 = np.zeros(32)
    w2 = rng.normal(0, np.sqrt(2 / 32), 32)
    b2 = np.zeros(())
    params = (w1, b1, w2, b2)
    class_indices = [np.flatnonzero(y == label) for label in (0, 1)]
    for epoch in range(80):
        step = 0.035 / np.sqrt(1 + epoch / 12)
        for _ in range((len(y) + 63) // 64):
            indices = np.concatenate([rng.choice(group, 32) for group in class_indices])
            xb, yb = x[indices], y[indices]
            hidden = np.maximum(xb @ w1 + b1, 0)
            residual = (sigmoid(hidden @ w2 + b2) - yb) / len(yb)
            delta = residual[:, None] * w2 * (hidden > 0)
            gradients = (xb.T @ delta + 0.002 * w1, delta.sum(axis=0),
                         hidden.T @ residual + 0.002 * w2, residual.sum())
            for param, grad in zip(params, gradients):
                param -= step * grad
    return dict(mean=mean, scale=scale, w1=w1, b1=b1, w2=w2, b2=b2)


def scores(x, model):
    x = np.clip((x - model["mean"]) / model["scale"], -10, 10)
    hidden = np.maximum(x @ model["w1"] + model["b1"], 0)
    return sigmoid(hidden @ model["w2"] + model["b2"])


def metrics(y, score, threshold):
    predicted = score >= threshold
    positive = y == 1
    tp = int(np.sum(predicted & positive))
    fp = int(np.sum(predicted & ~positive))
    tn = int(np.sum(~predicted & ~positive))
    fn = int(np.sum(~predicted & positive))
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, recall=recall, specificity=specificity,
                accuracy=(tp + tn) / len(y), balanced_accuracy=(recall + specificity) / 2,
                precision=tp / max(tp + fp, 1), f1=2 * tp / max(2 * tp + fp + fn, 1))


def train(root, output):
    with (root / "sample_meta.csv").open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    paths = {}
    for path in sorted((root / "audio").rglob("*.wav")):
        if path.name in paths:
            raise ValueError(f"Duplicate WAV filename: {path.name}")
        paths[path.name] = path

    eligible = [row for row in rows if row["train-test"] == "train"]
    test = [row for row in rows if row["train-test"] == "test"]
    validation = [row for row in eligible if row["fold"] == "5"]
    training = [row for row in eligible if row["fold"] != "5"]

    def extract(group, annotated):
        clips = []
        for row in group:
            rate, samples = read_wav(paths[row["filename"]])
            if annotated and row["class"] == "1":
                start = round(float(row["offset"]) * rate)
                stop = start + round(float(row["duration"]) * rate)
                samples = samples[start:stop]
            clips.append(windows(samples, rate))
        return clips, np.array([int(row["class"]) for row in group])

    print(f"Extracting audio features from {len(training)} training clips", flush=True)
    train_x, train_y = extract(training, annotated=True)
    window_labels = np.repeat(train_y, [len(clip) for clip in train_x])
    model = fit(np.concatenate(train_x), window_labels, seed=42)

    print(f"Selecting the threshold on {len(validation)} validation clips", flush=True)
    val_x, val_y = extract(validation, annotated=False)
    val_scores = np.array([scores(clip, model).max() for clip in val_x])
    candidates = np.unique(np.r_[0, val_scores, 1])
    threshold = float(max(candidates, key=lambda t: metrics(val_y, val_scores, t)["balanced_accuracy"]))

    print(f"Evaluating {len(test)} held-out test clips", flush=True)
    test_x, test_y = extract(test, annotated=False)
    test_scores = np.array([scores(clip, model).max() for clip in test_x])
    report = dict(training_clips=len(training), training_windows=len(window_labels),
                  validation_clips=len(validation), test_clips=len(test), threshold=threshold,
                  validation=metrics(val_y, val_scores, threshold),
                  test=metrics(test_y, test_scores, threshold))
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "aircraft_detector.npz", **model, threshold=threshold)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def predict(path, model_path):
    rate, samples = read_audio(path)
    window_features = windows(samples, rate)
    with np.load(model_path, allow_pickle=False) as model:
        score = float(scores(window_features, model).max())
        threshold = float(model["threshold"])
    aircraft = score >= threshold
    result = dict(label="aircraft" if aircraft else "background", score=score, threshold=threshold)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("--data", type=Path, default=Path("."))
    trainer.add_argument("--output", type=Path, default=Path("models"))
    predictor = commands.add_parser("predict")
    predictor.add_argument("audio", type=Path, help="WAV or MP3 recording")
    predictor.add_argument("--model", type=Path, default=Path("models/aircraft_detector.npz"))
    args = parser.parse_args()
    if args.command == "train":
        train(args.data, args.output)
    else:
        try:
            predict(args.audio, args.model)
        except (OSError, ValueError, wave.Error, EOFError) as error:
            predictor.exit(2, f"Prediction failed: {error}\n")


if __name__ == "__main__":
    main()
