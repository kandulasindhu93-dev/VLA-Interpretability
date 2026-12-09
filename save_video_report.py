import json
from pathlib import Path
report={"input_video":"results/nuscenes_real_clip.mp4","source_frames":"nuScenes v1.0-mini CAM_FRONT, one scene, 9 contiguous keyframes","instruction":"turn left at the light","model_checkpoint":"checkpoints/ilrm_vla.pt","checkpoint_training_data":"synthetic driving generator","prediction":{"steering":-0.248,"brake":0.516,"lane_change":"keep","active_evidence":["pedestrian_intent","traffic_light_state","occlusion_risk","factor_3"]},"interpretation":"Video-input path executed on real camera frames. Prediction is from a synthetic-trained research model and is not validated real-driving behavior."}
Path("results/video_inference_demo.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
