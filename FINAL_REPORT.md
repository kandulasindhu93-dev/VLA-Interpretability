# Interpretable Latent Reasoning for VLA Driving Models

## Run scope
Executed with Python 3.9 and PyTorch 2.8 CPU using local nuScenes v1.0-mini. The model trained on real camera frames with ego-motion-derived proxy targets. These are not measured steering wheel angles or brake pedal values. This report does not claim Talk2Car visual-command training or BDD100K results.

## Dataset preparation
- nuScenes mini: 404 front camera keyframes in 10 scenes.
- Temporal windows: 314 total; 252 training windows from scene-disjoint training scenes and 62 held-out windows across two scenes.
- Talk2Car: 8,349 local train commands were inspected; zero sample-token overlap with this mini split. The local repo contains command JSON but no referenced image files beyond the single static example. No commands were falsely paired.
- BDD100K is deferred/unavailable per DATASETS.md.

## Target construction and model
A nine-keyframe front-camera window maps to the final frame. Steering target is wrapped ego-pose yaw rate, normalized by 0.35 rad/s. Braking target is positive normalized deceleration from successive ego-pose translational speeds. The ILRM bottleneck feeds steering, brake, and lane-change heads; only steering and braking were supervised. Training used 5 epochs and a scene-disjoint split.

## Held-out results
- Steering proxy MAE: 0.1711
- Braking proxy MAE: 0.0999
- Lane-change accuracy: not evaluated; no lane-change labels exist in these records.
- Steering faithfulness margin (ranked error-increase AUC minus random): -0.0610
- Braking faithfulness margin: 0.1520

A positive deletion margin means removing ILRM-ranked evidence increased proxy-target error more than removing random dimensions. Steering is negative here; ranked evidence deletion did not outperform random deletion. Braking is positive in this small run. The validation set contains only two held-out scenes, so these measurements are preliminary.

## Video demonstration
results/nuscenes_real_clip.mp4 contains nine consecutive real nuScenes frames. results/nuscenes_proxy_video_inference.json records inference using the nuScenes-proxy-trained checkpoint and a neutral instruction. The lane-change output is an unsupervised head and should not be interpreted as a valid lane-change prediction.

## Human evaluation
A blinded human study has not been conducted. The generated protocol and empty response sheet are in results/human_evaluation_protocol.json and results/human_evaluation_template.csv. Collect ratings from participants before reporting explanation usefulness.

## Reproducibility artifacts
- Preparation: prepare_nuscenes_proxy.py; generated splits in manifests/.
- Training/evaluation: train_nuscenes_proxy.py.
- Checkpoint: checkpoints/ilrm_vla_nuscenes_proxy.pt.
- Metrics: results/nuscenes_proxy_benchmark.json.
- Training history: results/nuscenes_proxy_train_history.json.
- Figure: results/nuscenes_proxy_benchmark.png.
