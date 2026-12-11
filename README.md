# Aircraft Audio Detector

A CPU-based machine learning project that detects audible aircraft in WAV or MP3 recordings. The command-line tool labels a recording as `aircraft` or `background`.

## Quick start

Use Python 3.10 or newer.

```sh
python -m pip install -r requirements.txt
python aerosense.py predict "path/to/recording.wav"
```

The trained weights are included, so prediction works without the training dataset. WAV files must be 16-bit PCM at 16 kHz or higher. For MP3, the tool uses FFmpeg on PATH if available and can also use the Windows media decoder. Install FFmpeg for MP3 input on other platforms.

The command returns a label, a score, and a threshold. The score is the highest score across the recording's five-second windows. It is an uncalibrated model output.

## How it works

1. Convert the audio to mono and divide it into five-second windows.
2. Compute short-time spectral features for each window. These summarize energy across frequency bands, signal level, and how concentrated the spectrum is around a strong tone.
3. Score each window with a neural network with one 32-unit hidden layer. If any window reaches the decision threshold, label the clip `aircraft`.

## Evaluation

The model trained on 1,129 clips from AeroSonicDB folds 1–4. The threshold was selected by balanced accuracy on 350 validation clips from fold 5. The final evaluation used the official 416-clip test split.

| Held-out metric | Result |
| --- | ---: |
| Accuracy | 99.3% |
| Balanced accuracy | 98.8% |
| Aircraft precision | 99.0% |
| Aircraft recall | 98.0% |
| Aircraft F1 | 98.5% |

The model detected **97 of 99** aircraft clips and flagged **1 of 317** background clips. Full results are in [evaluation.json](models/evaluation.json).

These are clip-level results on the dataset's test split. Transfer to other locations, microphones, and continuous recordings has not been measured. Longer recordings have more windows and therefore more opportunities for a false alarm.

## Reproduce training

Download the original AeroSonicDB (YPAD-0523) release and extract `sample_meta.csv` and the `audio` directory into a local dataset folder. The data is available from [AeroSonicDB on Zenodo](https://doi.org/10.5281/zenodo.10215080).

```sh
python aerosense.py train --data "path/to/dataset" --output "retrained-models"
```

The training command writes the fitted weights and test metrics to the output directory. Use `--model retrained-models/aircraft_detector.npz` to run those weights.

## Dataset credit

Training and evaluation use AeroSonicDB (YPAD-0523), created by Blake Downward. The dataset has noncommercial terms. See the [dataset release and terms](https://zenodo.org/records/10215080) and the [companion paper by Downward and Nordby](https://arxiv.org/abs/2311.06368). Recordings and metadata are distributed by the dataset authors.
