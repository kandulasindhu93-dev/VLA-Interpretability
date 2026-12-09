"""Flexible sequence dashboard for ILRM-VLA research prototypes."""
from pathlib import Path
from typing import List, Tuple
import csv, json, math, os, re, shutil, uuid
import imageio.v2 as imageio
import cv2
import numpy as np
import torch
from PIL import Image
from flask import Flask, jsonify, render_template, request, send_from_directory, abort
from model import InterpretableVLA
from synthetic_data import CONCEPT_NAMES, MAX_LANG_LEN, VOCAB2IDX
from data.transforms import image_to_tensor

ROOT=Path(__file__).resolve().parent
NU_ROOT=Path(r"C:\Users\Admin\datasets\nuscenes")
T2C_ROOT=Path(r"C:\Users\Admin\datasets\talk2car\repo")
MODEL_CANDIDATES=[
    (ROOT/"checkpoints"/"ilrm_vla_nuscenes_proxy.pt","nuScenes ego-motion proxy"),
    (ROOT/"checkpoints"/"ilrm_vla.pt","synthetic prototype"),
]
MODEL_PATH,MODEL_DOMAIN=next(((p,d) for p,d in MODEL_CANDIDATES if p.exists()),(MODEL_CANDIDATES[-1][0],"unavailable"))
STATIC=ROOT/"static"; JOBS=ROOT/"results"/"dashboard_jobs"
JOBS.mkdir(parents=True,exist_ok=True)
app=Flask(__name__)
app.config["MAX_CONTENT_LENGTH"]=1024*1024*1024
app.config["MAX_SEQUENCE_FRAMES"]=3000
model=InterpretableVLA()
model_available=MODEL_PATH.is_file()
if model_available:
    model.load_state_dict(torch.load(MODEL_PATH,map_location="cpu",weights_only=True)); model.eval()
torch.set_num_threads(max(1,min(4,torch.get_num_threads())))

def tokenize(text):
    words=[w.strip(".,!?;:").lower() for w in text.split()]
    aliases={"brake":"stop","braking":"stop","halt":"stop","slow":"slow","slowing":"slow","decelerate":"slow","deceleration":"slow","accelerate":"go","forward":"ahead","straight":"ahead","continue":"proceed","continuing":"proceed","leftward":"left","rightward":"right","turning":"turn","pedestrian":"pedestrian","crosswalk":"crossing","crossing":"crossing","signal":"light","traffic-light":"light"}
    words=[aliases.get(w,w) for w in words]
    tokens=[w for w in words if w in VOCAB2IDX][:MAX_LANG_LEN] or ["proceed","ahead","clear"]
    ids=[VOCAB2IDX[t] for t in tokens]+[VOCAB2IDX["<pad>"]]*(MAX_LANG_LEN-len(tokens))
    return tokens,torch.tensor(ids,dtype=torch.long)

def chronological_key(path):
    name=Path(path).name
    # nuScenes camera filenames end with a microsecond timestamp.
    match=re.search(r"__(\d+)",name)
    if match: return (0,int(match.group(1)),name.lower())
    return (1,[int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)",name)],name.lower())

def safe_job():
    jid=uuid.uuid4().hex
    path=JOBS/jid; path.mkdir(parents=True)
    return jid,path

def add_pil_frame(im,path):
    im=im.convert("RGB")
    im.thumbnail((960,540))
    im.save(path,"JPEG",quality=88)
    return image_to_tensor(im,32)

def get_video_frames(file,path):
    ext=Path(file.filename or "clip.mp4").suffix.lower()
    if ext not in {".mp4",".avi",".mov",".m4v"}: raise ValueError("Video format must be MP4, AVI, or MOV.")
    src=path/("source"+ext); file.save(src)
    cap=cv2.VideoCapture(str(src))
    if not cap.isOpened(): raise ValueError("Could not read the uploaded video.")
    fps=float(cap.get(cv2.CAP_PROP_FPS) or 0) or 30.0
    count_hint=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    tensors=[]; files=[]; i=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        if i>=app.config["MAX_SEQUENCE_FRAMES"]: cap.release(); raise ValueError("Video exceeds the 3,000-frame dashboard limit.")
        frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        im=Image.fromarray(frame); out=path/f"frame_{i:06d}.jpg"
        tensors.append(add_pil_frame(im,out)); files.append(out); i+=1
    cap.release()
    if not tensors: raise ValueError("Video contains no readable frames.")
    return tensors,files,fps,{"duration_seconds":round(i/fps,3),"source_frame_count":count_hint or i}

def get_upload_images(files,path):
    valid=[f for f in files if f and f.filename]
    valid.sort(key=lambda f:chronological_key(f.filename))
    if len(valid)>app.config["MAX_SEQUENCE_FRAMES"]: raise ValueError("Upload is limited to 3,000 images per analysis.")
    tensors=[]; paths=[]
    for i,f in enumerate(valid):
        try:
            im=Image.open(f.stream); dest=path/f"frame_{i:06d}.jpg"
            tensors.append(add_pil_frame(im,dest)); paths.append(dest)
        except Exception as e: raise ValueError(f"Cannot read {f.filename}: {e}")
    if not tensors: raise ValueError("Select one or more image files.")
    return tensors,paths,2.0,{"duration_seconds":None,"source_frame_count":len(tensors)}

def dataset_scene(scene_token):
    meta=NU_ROOT/"v1.0-mini"
    def read(name): return json.loads((meta/f"{name}.json").read_text(encoding="utf-8"))
    scenes={x["token"]:x for x in read("scene")}
    if scene_token not in scenes: raise ValueError("Unknown nuScenes mini scene.")
    sample_scene={s["token"]:s["scene_token"] for s in read("sample")}
    data=read("sample_data"); calibrations={x["token"]:x for x in read("calibrated_sensor")}; sensors={x["token"]:x for x in read("sensor")}
    rows=[]; seen=set()
    for d in data:
        if d.get("fileformat") not in ("jpg","jpeg") or sample_scene.get(d.get("sample_token"))!=scene_token: continue
        channel=sensors[calibrations[d["calibrated_sensor_token"]]["sensor_token"]]["channel"]
        if channel!="CAM_FRONT" or d["filename"] in seen: continue
        path=NU_ROOT/d["filename"]
        if path.is_file():
            rows.append((path,d["sample_token"],"",d["timestamp"])); seen.add(d["filename"])
    rows.sort(key=lambda x:x[3])
    return rows

def talk2car_items(split,limit):
    p=T2C_ROOT/"data"/"commands"/f"{split}_commands.json"
    if not p.is_file(): raise ValueError(f"Talk2Car {split} command file is unavailable.")
    data=json.loads(p.read_text(encoding="utf-8"))
    commands=data.get("commands",[])
    # Resolve only actual referenced images, never fabricate image-command pairs.
    image_dirs=[T2C_ROOT/"data",T2C_ROOT/"static",T2C_ROOT]
    found={}
    for base in image_dirs:
        if base.exists():
            for image in base.rglob("*"):
                if image.is_file() and image.suffix.lower() in {".jpg",".jpeg",".png"}: found.setdefault(image.name,image)
    matched=[]
    for c in commands:
        name=c.get("t2c_img")
        image=found.get(name) if name else None
        if image: matched.append((image,c.get("sample_token",""),c.get("command",""),c))
        if len(matched)>=limit: break
    if not matched:
        raise ValueError(f"No Talk2Car images referenced by {split}_commands.json were found locally; command records cannot be shown as image-command pairs.")
    return matched

def analyze_sequence(tensors,frame_files,fps,meta,instruction,job_id,job_path,source_rows=None):
    if not model_available: raise RuntimeError("No trained checkpoint is available.")
    n=len(tensors); _,ids=tokenize(instruction)
    # bounded sliding-window batches keep CPU/GPU memory independent of sequence length
    out_video=job_path/"annotated.mp4"; rows=[]; preview=[]
    faith_top_total=0.0; faith_random_total=0.0
    writer=None
    segment_starts=[0]*n
    if source_rows:
        current=None; begin=0
        for i,row_info in enumerate(source_rows):
            group=row_info[3] if len(row_info)>3 else ("pair:"+str(i) if len(row_info)>2 and row_info[2] else "sequence")
            if group!=current: current=group; begin=i
            segment_starts[i]=begin
    for start in range(0,n,4):
        stop=min(n,start+4); windows=[]
        for i in range(start,stop):
            if source_rows and len(source_rows[i])>2 and source_rows[i][2]:
                windows.append(torch.stack([tensors[i]]*9))
            else:
                idx=[max(segment_starts[i],i-8+j) for j in range(9)]
                windows.append(torch.stack([tensors[k] for k in idx]))
        x=torch.stack(windows).requires_grad_(True)
        texts=[(source_rows[i][2] if source_rows and len(source_rows[i])>2 and source_rows[i][2] else instruction) for i in range(start,stop)]
        lang=torch.stack([tokenize(text)[1] for text in texts])
        out=model(x,lang)
        concepts=out["concept_sparse"][:,-1]
        concept_logits=out["concept_logits"][:,-1]
        selected=concepts.abs().argmax(-1)
        scores=concepts.gather(1,selected[:,None]).sum()
        model.zero_grad(set_to_none=True); scores.backward()
        grad=x.grad[:,-1].abs().sum(1)
        for j,i in enumerate(range(start,stop)):
            steer=float(out["steering"][j].detach()); brake=float(out["brake"][j].detach())
            probs=torch.softmax(out["lane_change_logits"][j],-1).detach().numpy()
            lane_idx=int(np.argmax(probs)); lane=["left","keep","right"][lane_idx]
            sparse_vals=concepts[j].detach().numpy()
            vals=torch.sigmoid(concept_logits[j]).detach().numpy()
            top=np.argsort(np.abs(sparse_vals))[::-1][:3]
            sparse=out["sparse_full"][j,-1].detach().clone()
            top_latent=int(torch.argmax(sparse[:len(CONCEPT_NAMES)].abs()).item())
            with torch.no_grad():
                baseline=model.action_head(sparse.unsqueeze(0))
                ablated=sparse.clone(); ablated[top_latent]=0
                random_idx=(i*7+3)%len(sparse); random_ablated=sparse.clone(); random_ablated[random_idx]=0
                top_out=model.action_head(ablated.unsqueeze(0)); random_out=model.action_head(random_ablated.unsqueeze(0))
                base_values=torch.cat([baseline[0],baseline[1],torch.softmax(baseline[2],-1)[0]])
                top_values=torch.cat([top_out[0],top_out[1],torch.softmax(top_out[2],-1)[0]])
                random_values=torch.cat([random_out[0],random_out[1],torch.softmax(random_out[2],-1)[0]])
                faith_top_total+=float((base_values-top_values).abs().mean())
                faith_random_total+=float((base_values-random_values).abs().mean())
            concept_names=[CONCEPT_NAMES[k] for k in top if abs(sparse_vals[k])>1e-7]
            heat=grad[j].detach().numpy()
            im=cv2.imread(str(frame_files[i]))
            h,w=im.shape[:2]; heat=cv2.resize(heat,(w,h)); heat=cv2.normalize(heat,None,0,255,cv2.NORM_MINMAX).astype(np.uint8); heat=cv2.applyColorMap(heat,cv2.COLORMAP_JET)
            overlay=cv2.addWeighted(im,.72,heat,.28,0)
            cv2.putText(overlay,f"Frame {i+1}/{n}  steer {steer:+.2f}  brake {brake:.2f}  lane {lane}",(12,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
            cv2.putText(overlay,"Evidence: "+", ".join(concept_names),(12,55),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
            if writer is None:
                if w%2 or h%2:
                    overlay=cv2.copyMakeBorder(overlay,0,h%2,0,w%2,cv2.BORDER_REPLICATE); h,w=overlay.shape[:2]
                writer=imageio.get_writer(str(out_video),fps=max(1.,float(fps)),codec="libx264",quality=7,macro_block_size=2,ffmpeg_params=["-movflags","+faststart"])
            if overlay.shape[1]%2 or overlay.shape[0]%2:
                overlay=cv2.copyMakeBorder(overlay,0,overlay.shape[0]%2,0,overlay.shape[1]%2,cv2.BORDER_REPLICATE)
            writer.append_data(cv2.cvtColor(overlay,cv2.COLOR_BGR2RGB))
            timestamp=(source_rows[i][4]-source_rows[segment_starts[i]][4]) if source_rows and len(source_rows[i])>4 and len(source_rows[segment_starts[i]])>4 else i/fps
            row={"frame":i+1,"timestamp_seconds":round(float(timestamp),3),"steering":round(steer,5),"brake":round(brake,5),"lane_change":lane,"lane_left_probability":round(float(probs[0]),5),"lane_keep_probability":round(float(probs[1]),5),"lane_right_probability":round(float(probs[2]),5),"top_concepts":"|".join(concept_names),"concept_activations":"|".join(f"{CONCEPT_NAMES[k]}:{float(vals[k]):.5f}" for k in range(len(CONCEPT_NAMES))),"instruction":texts[j]}
            if source_rows and i<len(source_rows): row["source_id"]=source_rows[i][1]
            rows.append(row)
            if i%max(1,n//80)==0:
                p=job_path/f"preview_{i:06d}.jpg"; cv2.imwrite(str(p),overlay); preview.append({"frame":i+1,"url":f"/jobs/{job_id}/{p.name}"})
        del x
    if writer: writer.close()
    with (job_path/"predictions.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer_csv=csv.DictWriter(f,fieldnames=list(rows[0].keys())); writer_csv.writeheader(); writer_csv.writerows(rows)
    # sequence summary and client-side chart data
    lane_counts={k:sum(r["lane_change"]==k for r in rows) for k in ("left","keep","right")}
    concepts={}
    for r in rows:
        for item in r["concept_activations"].split("|"):
            if item:
                name,val=item.split(":"); concepts.setdefault(name,[]).append(float(val))
    faith_drop={"top_latent_action_drop":round(faith_top_total/max(1,n),6),"random_latent_action_drop":round(faith_random_total/max(1,n),6),"margin":round((faith_top_total-faith_random_total)/max(1,n),6),"note":"Mean prediction sensitivity to one latent ablation; not label-based causal faithfulness."}
    summary={"job_id":job_id,"count":n,"fps":fps,"duration_seconds":meta.get("duration_seconds"),"steering_mean":round(float(np.mean([r["steering"] for r in rows])),4),"brake_mean":round(float(np.mean([r["brake"] for r in rows])),4),"brake_frames":sum(r["brake"]>=.5 for r in rows),"lane_counts":lane_counts,"top_concepts":sorted(((k,float(np.mean(np.abs(v)))) for k,v in concepts.items()),key=lambda z:z[1],reverse=True)[:6],"faithfulness_drop":faith_drop,"model_domain":MODEL_DOMAIN,"source_frame_count":meta.get("source_frame_count")}
    summary["chart"]={"frames":[r["frame"] for r in rows],"steering":[r["steering"] for r in rows],"brake":[r["brake"] for r in rows],"lane_left":[r["lane_left_probability"] for r in rows],"lane_keep":[r["lane_keep_probability"] for r in rows],"lane_right":[r["lane_right_probability"] for r in rows],"concepts":{k:[next((float(v.split(":")[1]) for v in r["concept_activations"].split("|") if v.startswith(k+":")),0.) for r in rows] for k,_ in summary["top_concepts"]}}
    summary["video_url"]=f"/jobs/{job_id}/annotated.mp4"; summary["csv_url"]=f"/jobs/{job_id}/predictions.csv"; summary["preview"]=preview
    (job_path/"summary.json").write_text(json.dumps(summary),encoding="utf-8")
    return summary

@app.get("/")
def home():
    return render_template("index.html",model_available=model_available,model_domain=MODEL_DOMAIN)

@app.get("/api/datasets")
def datasets():
    try:
        meta=NU_ROOT/"v1.0-mini"
        scenes=json.loads((meta/"scene.json").read_text(encoding="utf-8")) if meta.is_dir() else []
        talk={}
        for split in ("train","val","test"):
            p=T2C_ROOT/"data"/"commands"/f"{split}_commands.json"
            if p.is_file(): talk[split]=len(json.loads(p.read_text(encoding="utf-8")).get("commands",[]))
        return jsonify({"nuscenes_scenes":[{"token":s["token"],"name":s.get("name",s["token"])} for s in scenes],"talk2car_commands":talk})
    except Exception as e: return jsonify({"error":str(e)}),500

@app.post("/analyze")
def analyze():
    jid,path=safe_job()
    try:
        mode=request.form.get("mode","video")
        instruction=request.form.get("instruction","").strip()
        if mode=="video":
            f=request.files.get("video")
            if not f or not f.filename: raise ValueError("Choose a driving video.")
            tensors,files,fps,meta=get_video_frames(f,path); source_rows=None
        elif mode=="images":
            tensors,files,fps,meta=get_upload_images(request.files.getlist("images"),path); source_rows=None
        elif mode=="folder":
            folder=Path(request.form.get("folder_path","")).expanduser().resolve()
            allowed=[Path(r"C:\Users\Admin\datasets").resolve(),ROOT.resolve()]
            if not any(folder==base or base in folder.parents for base in allowed): raise ValueError("Folder path must be inside the configured datasets folder or project folder.")
            if not folder.is_dir(): raise ValueError("Folder path does not exist.")
            candidates=[p for p in folder.rglob("*") if p.suffix.lower() in {".jpg",".jpeg",".png"}]
            if candidates and all("__CAM_FRONT__" in p.name for p in candidates):
                candidates.sort(key=lambda p:(p.name.split("__CAM_FRONT__")[0].lower(),chronological_key(p)))
            else: candidates.sort(key=chronological_key)
            if not candidates: raise ValueError("No images found in that folder.")
            if len(candidates)>app.config["MAX_SEQUENCE_FRAMES"]: candidates=candidates[:app.config["MAX_SEQUENCE_FRAMES"]]
            files=[]; tensors=[]
            for i,p in enumerate(candidates):
                im=Image.open(p); out=path/f"frame_{i:06d}.jpg"; tensors.append(add_pil_frame(im,out)); files.append(out)
            if not instruction: instruction="proceed ahead clear"
            source_rows=[]
            for source in candidates:
                group=source.name.split("__CAM_FRONT__")[0] if "__CAM_FRONT__" in source.name else "folder-sequence"
                match=re.search(r"__(\d+)",source.name)
                stamp=float(match.group(1))/1e6 if match else None
                source_rows.append((source,"","",group,stamp))
            intervals=[source_rows[i][4]-source_rows[i-1][4] for i in range(1,len(source_rows)) if source_rows[i][3]==source_rows[i-1][3] and source_rows[i][4] is not None and source_rows[i-1][4] is not None and source_rows[i][4]>source_rows[i-1][4]]
            fps=1./float(np.median(intervals)) if intervals else 2.
            duration=sum(source_rows[i][4]-source_rows[i-1][4] for i in range(1,len(source_rows)) if source_rows[i][3]==source_rows[i-1][3] and source_rows[i][4] is not None and source_rows[i-1][4] is not None and source_rows[i][4]>source_rows[i-1][4])
            meta={"duration_seconds":round(duration,3) if duration else round((len(files)-1)/fps,3),"source_frame_count":len(files)}
        elif mode=="nuscenes":
            items=dataset_scene(request.form.get("scene_token",""))
            if not items: raise ValueError("This nuScenes scene has no resolved front camera frames.")
            if len(items)>app.config["MAX_SEQUENCE_FRAMES"]: items=items[:app.config["MAX_SEQUENCE_FRAMES"]]
            files=[]; tensors=[]; source_rows=[]
            for i,item in enumerate(items):
                p,token,cmd=item[:3]
                out=path/f"frame_{i:06d}.jpg"; tensors.append(add_pil_frame(Image.open(p),out)); files.append(out); source_rows.append((p,token,cmd))
            if len(items)>1:
                elapsed=max(1e-3,(items[-1][3]-items[0][3])/1e6); fps=(len(items)-1)/elapsed
            else: fps=2.
            meta={"duration_seconds":round((len(files)-1)/fps,3),"source_frame_count":len(files)}
            if not instruction: instruction="proceed ahead clear"
        elif mode=="talk2car":
            split=request.form.get("split","train"); limit=min(3000,max(1,int(request.form.get("limit","100"))))
            items=talk2car_items(split,limit); files=[]; tensors=[]; source_rows=[]
            for i,(p,token,cmd,record) in enumerate(items):
                out=path/f"frame_{i:06d}.jpg"; tensors.append(add_pil_frame(Image.open(p),out)); files.append(out); source_rows.append((p,token,cmd))
            fps=2.; meta={"duration_seconds":None,"source_frame_count":len(files)}
            # each Talk2Car row has its own command; sequence-level model uses command for all rows
            instruction=request.form.get("instruction","").strip() or source_rows[0][2]
        else: raise ValueError("Unknown input mode.")
        if not model_available: raise RuntimeError("No compatible trained checkpoint found.")
        summary=analyze_sequence(tensors,files,fps,meta,instruction,jid,path,source_rows)
        return render_template("index.html",model_available=model_available,model_domain=MODEL_DOMAIN,summary=summary)
    except Exception as e:
        shutil.rmtree(path,ignore_errors=True)
        return render_template("index.html",model_available=model_available,model_domain=MODEL_DOMAIN,error=str(e)),400

@app.get("/jobs/<job_id>/<path:filename>")
def job_file(job_id,filename):
    folder=(JOBS/job_id).resolve()
    if JOBS.resolve() not in folder.parents: abort(404)
    response=send_from_directory(folder,filename,as_attachment=filename.endswith(".csv"),mimetype="video/mp4" if filename.lower().endswith(".mp4") else None,conditional=True)
    if filename.lower().endswith(".mp4"): response.headers["Accept-Ranges"]="bytes"
    return response

@app.get("/health")
def health(): return jsonify({"model_available":model_available,"checkpoint":str(MODEL_PATH),"training_domain":MODEL_DOMAIN,"max_frames":app.config["MAX_SEQUENCE_FRAMES"]})

if __name__=="__main__": app.run(host="127.0.0.1",port=int(os.environ.get("VLA_PORT","5002")),debug=False,use_reloader=False)




