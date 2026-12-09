"""Protocol and analysis for a future human evaluation; contains no fabricated participants."""
from pathlib import Path
from typing import Dict
import csv, json
QUESTIONS = ["usefulness", "clarity", "action_understanding", "trust_calibration", "decision_agreement"]
CONDITIONS = ["no_explanation", "random_explanation", "ilrm_explanation"]
def write_human_study_template(output_dir: str = "results") -> Dict[str,str]:
    path=Path(output_dir); path.mkdir(parents=True,exist_ok=True); csv_path=path/"human_evaluation_template.csv"; fields=["participant_id","scenario_id","condition","response_time_seconds",*QUESTIONS]
    with csv_path.open("w",newline="") as f: csv.DictWriter(f,fieldnames=fields).writeheader()
    protocol={"design":"Within- or between-subject counterbalanced comparison of no explanation, randomized explanation, and ILRM explanation.","stimulus":"Driving scene, model action, and condition-specific explanation.","scale":"Five-point Likert scale (1 strongly disagree, 5 strongly agree).","questions":QUESTIONS,"warning":"Collect consent/ethics approval as appropriate. This project provides no human-study results."}; json_path=path/"human_evaluation_protocol.json"; json_path.write_text(json.dumps(protocol,indent=2)); return {"template":str(csv_path),"protocol":str(json_path)}
def analyze_human_responses(csv_path: str) -> Dict:
    import statistics
    with open(csv_path,newline="") as f: rows=list(csv.DictReader(f))
    if not rows: return {"status":"No responses collected; no human-study results to report."}
    out={"n":len(rows),"conditions":{}}
    for condition in CONDITIONS:
        subset=[r for r in rows if r["condition"]==condition]; out["conditions"][condition]={q:(statistics.mean(float(r[q]) for r in subset if r.get(q)) if any(r.get(q) for r in subset) else None) for q in QUESTIONS}
    return out
