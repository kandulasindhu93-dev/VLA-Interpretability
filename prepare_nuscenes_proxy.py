"""Build transparent ego-motion proxy labels from nuScenes mini.

Steering proxy = normalized wrapped yaw rate over the next keyframe interval.
Brake proxy = normalized deceleration of ego speed over adjacent intervals.
These are logged-motion proxies, not driver pedal/steering ground truth.
"""
import json, math
from pathlib import Path
NU=Path(r"C:\Users\Admin\datasets\nuscenes")
META=NU/"v1.0-mini"
OUT=Path("manifests"); OUT.mkdir(exist_ok=True)
def load(name): return json.loads((META/f"{name}.json").read_text(encoding="utf-8"))
samples=load("sample"); data=load("sample_data"); poses={x["token"]:x for x in load("ego_pose")}
cal={x["token"]:x for x in load("calibrated_sensor")}; sensor={x["token"]:x for x in load("sensor")}
front_by_sample={}
for d in data:
    if not d.get("is_key_frame") or d.get("fileformat") not in ("jpg","jpeg"): continue
    channel=sensor[cal[d["calibrated_sensor_token"]]["sensor_token"]]["channel"]
    if channel=="CAM_FRONT": front_by_sample[d["sample_token"]]=d
scenes={}
for sample in samples:
    d=front_by_sample.get(sample["token"])
    if d and (NU/d["filename"]).is_file():
        scenes.setdefault(sample["scene_token"],[]).append((sample,d,poses[d["ego_pose_token"]]))
def yaw(q):
    w,x,y,z=map(float,q)
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
def wrap(a): return (a+math.pi)%(2*math.pi)-math.pi
records=[]
for scene,items in scenes.items():
    items.sort(key=lambda z:z[0]["timestamp"])
    for end in range(8,len(items)-1):
        window=items[end-8:end+1]
        cur,nxt=items[end],items[end+1]
        dt=(nxt[0]["timestamp"]-cur[0]["timestamp"])/1e6
        if dt<=0: continue
        a,b=cur[2]["translation"],nxt[2]["translation"]
        speed=math.dist(a,b)/dt
        prev=items[end-1]
        dt0=(cur[0]["timestamp"]-prev[0]["timestamp"])/1e6
        p0,p1=prev[2]["translation"],cur[2]["translation"]
        speed0=math.dist(p0,p1)/max(dt0,1e-6)
        steering=max(-1.,min(1.,wrap(yaw(nxt[2]["rotation"])-yaw(cur[2]["rotation"]))/dt/0.35))
        brake=max(0.,min(1.,(speed0-speed)/max(dt,1e-6)/4.0))
        records.append({"id":cur[0]["token"],"scene_token":scene,"frames":[str(x[1]["filename"]).replace("\\","/") for x in window],"instruction":"","action":{"steering":steering,"brake":brake},"metadata":{"sample_token":cur[0]["token"],"speed_proxy_mps":speed,"steering_target":"ego_pose_yaw_rate_proxy","brake_target":"ego_pose_deceleration_proxy"}})
# scene-disjoint deterministic split
scene_order=sorted(scenes)
holdout=set(scene_order[-2:])
for split in ("train","validation"):
    subset=[r for r in records if (r["scene_token"] in holdout)==(split=="validation")]
    (OUT/f"nuscenes_mini_{split}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in subset),encoding="utf-8")
summary={"dataset":"nuScenes v1.0-mini","front_keyframe_count":sum(map(len,scenes.values())),"scenes":len(scenes),"windows":len(records),"train_windows":sum(r["scene_token"] not in holdout for r in records),"validation_windows":sum(r["scene_token"] in holdout for r in records),"heldout_scenes":sorted(holdout),"label_semantics":"steering is normalized ego yaw-rate proxy; brake is normalized ego deceleration proxy; neither is pedal/actuator ground truth.","talk2car_join":"Talk2Car train split has no sample-token matches with this installed mini split; no command labels are attached."}
Path("results").mkdir(exist_ok=True)
Path("results/nuscenes_proxy_preparation.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
print(json.dumps(summary,indent=2))
