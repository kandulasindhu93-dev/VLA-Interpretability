import json
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
NU=Path(r"C:\Users\Admin\datasets\nuscenes"); T2C=Path(r"C:\Users\Admin\datasets\talk2car\repo"); META=NU/"v1.0-mini"
def load(base,name): return json.loads((base/f"{name}.json").read_text(encoding="utf-8"))
samples=load(META,"sample"); sdrows=load(META,"sample_data"); cal={x["token"]:x for x in load(META,"calibrated_sensor")}; sensors={x["token"]:x for x in load(META,"sensor")}; scenes={x["token"]:x for x in load(META,"scene")}
front={}
for x in sdrows:
    if not x.get("is_key_frame") or x.get("fileformat") not in ("jpg","jpeg"): continue
    channel=sensors[cal[x["calibrated_sensor_token"]]["sensor_token"]]["channel"]
    if channel=="CAM_FRONT": front[x["sample_token"]]=x
commands=json.loads((T2C/"data/commands/train_commands.json").read_text(encoding="utf-8"))["commands"]
by_sample={}
for c in commands: by_sample.setdefault(c["sample_token"],[]).append(c)
valid=[]
for s in samples:
    sd=front.get(s["token"])
    if sd:
        p=NU/sd["filename"]
        if p.is_file(): valid.append((s,sd,p))
matches=[x for x in valid if x[0]["token"] in by_sample]
if not valid: raise RuntimeError("No nuScenes front camera keyframes resolved")
out=Path("results"); out.mkdir(exist_ok=True); chosen=matches[:6] if matches else valid[:6]
fig,axes=plt.subplots(len(chosen),1,figsize=(12,4*len(chosen)),squeeze=False)
for ax,(s,sd,p) in zip(axes[:,0],chosen):
    im=Image.open(p).convert("RGB"); ax.imshow(im); cs=by_sample.get(s["token"],[])
    if cs:
        c=cs[0]; b=c.get("2d_box")
        if b and len(b)==4: x,y,w,h=b; ax.add_patch(plt.Rectangle((x,y),w,h,fill=False,edgecolor="lime",linewidth=3))
        title=c["command"]
    else: title="(no Talk2Car command)"
    name=scenes.get(s["scene_token"],{}).get("name",s["scene_token"][:8])
    ax.set_title(f"{name} | {s['token'][:8]} | {title}",fontsize=10); ax.axis("off")
fig.tight_layout(); f=out/"nuscenes_talk2car_real_preview.png"; fig.savefig(f,dpi=130,bbox_inches="tight"); plt.close(fig)
r={"source":"local real dataset files","nuScenes_version":"v1.0-mini","nuScenes_samples":len(samples),"resolved_front_camera_keyframes":len(valid),"Talk2Car_train_commands":len(commands),"Talk2Car_commands_aligned_to_mini":len(matches),"preview_samples":len(chosen),"visualization":str(f.resolve()),"training_note":"No canonical steering/brake/lane-change targets in these records; action metrics are not computed."}
(out/"real_dataset_run.json").write_text(json.dumps(r,indent=2),encoding="utf-8"); print(json.dumps(r,indent=2))
