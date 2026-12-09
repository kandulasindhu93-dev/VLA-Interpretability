# Interpretable Latent Reasoning for Vision-Language-Action Driving

This research prototype explores how a vision-language-action (VLA) driving model can expose intermediate factors behind steering, braking, and lane-choice predictions. It combines image, instruction, and temporal features in a sparse interpretable latent reasoning module (ILRM), then provides per-frame evidence and sequence-level analysis.

## What is included

- Flexible Flask dashboard for driving videos, multi-image batches, local folders, and supported nuScenes/Talk2Car inputs.
- CNN visual encoder, language GRU, temporal GRU, adjacent-frame visual differences, and a sparse latent bottleneck.
- Frame-level steering, brake, and lane-choice outputs; concept probes; input-gradient saliency; timeline and CSV export.
- Synthetic demo checkpoint, training and evaluation code, and a scene-held-out proxy benchmark summary.
- Dataset adapters, training and evaluation code, human-study protocol, and response template.
- [Point-by-point output guide](docs/ILRM_VLA_Output_Guide.pdf).

## Quick start

Use Python 3.9 or newer. Install the dependencies in a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5002`. The dashboard analyzes videos, image sequences, or locally installed dataset scenes and exports an annotated H.264 MP4 plus per-frame CSV. See `DATASETS.md` for dataset setup. The datasets themselves are not included in this repository; download them from their official sources and follow their licenses and terms.

## Current real-data run

The reported local run inspected 128 sequential nuScenes v1.0-mini CAM_FRONT images. It used a locally trained ego-motion proxy checkpoint, which is intentionally not included in this repository. The bundled demo checkpoint is synthetic-trained. Neither checkpoint represents measured steering-wheel or brake-pedal controls or a validated autonomous-driving controller. Recreate the real-data run locally after obtaining the dataset and generating a local manifest.

| Evaluation | Result | Meaning |
| --- | ---: | --- |
| Steering proxy MAE | 0.1711 | Error against normalized ego-pose yaw-rate proxy |
| Brake proxy MAE | 0.0999 | Error against normalized ego-pose deceleration proxy |
| Steering faithfulness margin | -0.0610 | Ranked deletion did not outperform random deletion |
| Brake faithfulness margin | +0.1520 | Ranked deletion raised proxy error more than random deletion |

The benchmark used 252 training windows and 62 held-out windows from two scenes. Lane-change accuracy was not measured because this run has no lane-change labels. The values are preliminary and should not be interpreted as road-safety results.

Talk2Car annotations were found locally, but they did not align with the installed nuScenes mini sample tokens and referenced image files were unavailable. BDD100K was not installed. No matched command-image training data or human ratings are claimed. See `FINAL_REPORT.md` and `results/nuscenes_proxy_benchmark.json` for details.

## Reading explanations carefully

Named latent probes such as `pedestrian_intent` are labels for model channels, not validated object detections. Saliency is an input-gradient attribution view, not proof of causation. The dashboard auto-scales timeline traces for visibility; use the CSV for exact values. Steering and braking are normalized proxy outputs, and the lane head is not supervised in the included nuScenes proxy run.

## Repository contents and data handling

This repository contains source code, a compact reference checkpoint, aggregate evaluation summaries, and the PDF guide. Raw dataset media, dataset-derived manifests and weights, virtual environments, uploaded images, generated video jobs, and personal data are excluded. Download datasets yourself and follow their terms; create local manifests and weights on your machine.
