"""Train/evaluate ILRM on nuScenes mini ego-motion proxy targets."""
import json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from model import InterpretableVLA
from synthetic_data import VOCAB2IDX,MAX_LANG_LEN
from data.transforms import image_to_tensor
NU=Path(r"C:\Users\Admin\datasets\nuscenes")
class NuProxy(Dataset):
    def __init__(self, split):
        self.rows=[json.loads(x) for x in Path(f"manifests/nuscenes_mini_{split}.jsonl").read_text(encoding="utf-8").splitlines()]
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        fs=[image_to_tensor(Image.open(NU/p),32) for p in r["frames"]]
        tokens=[w for w in r["instruction"].lower().split() if w in VOCAB2IDX][:MAX_LANG_LEN] or ["proceed","ahead","clear"]
        ids=[VOCAB2IDX[t] for t in tokens]+[0]*(MAX_LANG_LEN-len(tokens))
        return {"frames":torch.stack(fs),"lang_ids":torch.tensor(ids),"steering":torch.tensor(r["action"]["steering"],dtype=torch.float32),"brake":torch.tensor(r["action"]["brake"],dtype=torch.float32)}
torch.set_num_threads(1); torch.manual_seed(17); np.random.seed(17); random.seed(17)
train=NuProxy("train"); val=NuProxy("validation")
tl=DataLoader(train,batch_size=8,shuffle=True); vl=DataLoader(val,batch_size=8)
model=InterpretableVLA(); opt=torch.optim.Adam(model.parameters(),lr=8e-4); hist=[]
for ep in range(1,6):
    model.train(); losses=[]
    for b in tl:
        opt.zero_grad(); o=model(b["frames"],b["lang_ids"])
        loss=F.smooth_l1_loss(o["steering"],b["steering"])+F.smooth_l1_loss(o["brake"],b["brake"])+1e-3*o["sparse_full"].abs().mean()
        loss.backward(); opt.step(); losses.append(float(loss.item()))
    model.eval(); se=be=0.; n=0
    with torch.no_grad():
        for b in vl:
            o=model(b["frames"],b["lang_ids"]); se+=(o["steering"]-b["steering"]).abs().sum().item(); be+=(o["brake"]-b["brake"]).abs().sum().item(); n+=len(b["steering"])
    row={"epoch":ep,"train_loss":float(np.mean(losses)),"validation_steering_mae":se/n,"validation_brake_mae":be/n}
    hist.append(row); print(json.dumps(row))
Path("checkpoints").mkdir(exist_ok=True); torch.save(model.state_dict(),"checkpoints/ilrm_vla_nuscenes_proxy.pt")
Path("results/nuscenes_proxy_train_history.json").write_text(json.dumps(hist,indent=2),encoding="utf-8")
# Held-out control + proxy-label deletion faithfulness (error increase AUC)
model.eval(); control={"n":0,"steer_abs":0.,"brake_abs":0.}; curves={"steering":{"ranked":[],"random":[]},"brake":{"ranked":[],"random":[]}}
rng=np.random.default_rng(17)
with torch.no_grad():
    for b in vl:
        o=model(b["frames"],b["lang_ids"])
        for j in range(len(b["steering"])):
            control["n"]+=1; control["steer_abs"]+=abs(float(o["steering"][j]-b["steering"][j])); control["brake_abs"]+=abs(float(o["brake"][j]-b["brake"][j]))
            sparse=torch.cat([o["concept_sparse"][j,-1],o["factor_sparse"][j,-1]]).clone()
            ranked=torch.argsort(sparse.abs(),descending=True).tolist(); rand=list(range(len(sparse))); rng.shuffle(rand)
            for act,target in (("steering",b["steering"][j]),("brake",b["brake"][j])):
                pred=float(o[act][j]); base=abs(pred-float(target))
                for name,order in (("ranked",ranked),("random",rand)):
                    x=sparse.clone(); vals=[0.]
                    for k in order:
                        x[k]=0.; st,br,_=model.action_head(x.unsqueeze(0)); pp=float(st.item() if act=="steering" else br.item()); vals.append(abs(pp-float(target))-base)
                    curves[act][name].append(vals)
def auc(curves):
    m=np.asarray(curves).mean(0); return float(np.trapz(m,dx=1)/max(1,len(m)-1))
faith={}
for a,c in curves.items():
    ra,rr=auc(c["ranked"]),auc(c["random"]); faith[a]={"ilrm_error_increase_auc":ra,"random_error_increase_auc":rr,"margin":ra-rr}
n=control["n"]
report={"dataset":"nuScenes v1.0-mini","training_windows":len(train),"heldout_windows":len(val),"heldout_scenes":json.loads(Path("results/nuscenes_proxy_preparation.json").read_text())["heldout_scenes"],"control":{"steering_mae":control["steer_abs"]/n,"brake_mae":control["brake_abs"]/n,"lane_change":"not evaluated; no lane-change labels"},"faithfulness":faith,"label_semantics":"ego-pose-derived steering yaw-rate and braking deceleration proxies; not actuator ground truth","language":"no Talk2Car commands aligned to mini sample tokens; placeholder neutral prompt only","checkpoint":"checkpoints/ilrm_vla_nuscenes_proxy.pt"}
Path("results/nuscenes_proxy_benchmark.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
print(json.dumps(report,indent=2))
