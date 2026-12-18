"""Frozen 0–500 ms inference and per-case closed-ring scoring for the fixed v10 splits."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[1]
FORECAST = PROJECT / "models/Pure_ODE/run_ablation_anchor.py"
METRICS = PROJECT / "configs/metrics.py"
RANGES = np.array([150., .0012])
SPLIT_N = {"train":600, "val":60, "test":90}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, obj):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)


def identity(record):
    batch, sample = record["batch"], int(record["sample"])
    index = int(Path(batch).stem.removeprefix("batch_"))
    split = "train" if index < 20 else ("val" if index < 22 else "test")
    if batch != f"batch_{index:03d}.npz" or not (0 <= index < 25 and 0 <= sample < 30):
        raise ValueError(f"Invalid v10 batch/sample {batch}/{sample}")
    key = f"batch_{index:03d}_s{sample:02d}"
    if record["split"] != split or record.get("key", key) != key:
        raise ValueError(f"Manifest split/key disagreement for {key}")
    return key


def records(args):
    if args.manifest:
        rows = read(args.manifest)["cases"]
    else:
        directory = args.reference.resolve()
        meta = read(directory/"report.json")
        batch, sample = meta["case"]
        rows = [dict(batch=batch, sample=sample, split=meta["split"], prefix=str(directory/"prefix.npy"),
                     pieces=[dict(field=str(directory/"closed_ring.npy"),start_ms=700,end_ms=2000)])]
    keyed = {identity(row):row for row in rows}
    if len(rows) != len(keyed):
        raise ValueError("Duplicate case keys in reference manifest")
    selected = sorted((k,r) for k,r in keyed.items() if r["split"] == args.split)
    if args.case:
        selected = [(k,r) for k,r in selected if k in args.case]
        if set(args.case) != {k for k,r in selected}:
            raise ValueError("Requested cases do not match the input manifest and split")
    if not selected:
        raise ValueError("Empty selection")
    return selected


def signature(pre, post):
    return dict(pre_sha256=sha(pre), event_sha256=sha(post), forecast_sha256=sha(FORECAST),
                control_sha256=sha(FORECAST.with_name("controlled_ablation.py")),
                metrics_sha256=sha(METRICS), evaluator_sha256=sha(HERE))


def lock_test(args, ident):
    if args.split == "test":
        if not args.weights_lock:
            raise ValueError("Test evaluation requires a frozen weights lock from the freeze command")
        found = read(args.weights_lock)
        if not found.get("frozen_for_test") or found.get("model_and_evaluator") != ident:
            raise ValueError("Test lock does not match the submitted weights and evaluator")


def locate(record):
    prefix = Path(record["prefix"]).resolve()
    pieces = [(prefix, 0, 700, prefix.parent/"prefix_times_ms.npy")]
    for item in record["pieces"]:
        field = Path(item["field"]).resolve()
        pieces.append((field,int(item["start_ms"]),int(item["end_ms"]),field.parent/"branch_times_ms.npy"))
    coords = Path(record.get("coords", prefix.parent/"coords.npy")).resolve()
    mask = Path(record.get("alive", prefix.parent/"alive_closed_ring.npy")).resolve()
    return pieces, coords, mask


def reference_fields(record):
    pieces,coords,mask = locate(record)
    arrays, names = [], []
    expected = 0
    for field, start, end, time_path in pieces:
        info = read(field.parent/"report.json")
        if info.get("status") != "completed" or info.get("case") != [record["batch"],record["sample"]]:
            raise ValueError(f"Reference report incomplete or belongs to a different case: {field}")
        if info.get("split",record["split"]) != record["split"]:
            raise ValueError(f"Incorrect reference split: {field}")
        for flag in ("passed_reference_integrity","passed_software_and_reference_integrity"):
            if flag in info and not info[flag]:
                raise ValueError(f"Reference integrity check failed: {field}")
        t = np.load(time_path,allow_pickle=False)
        a = np.load(field,mmap_mode="r",allow_pickle=False)
        if start != expected or not np.array_equal(t,np.arange(start,end+1,2)) or a.shape != (len(t),43573,2):
            raise ValueError(f"Reference time grid or shape does not match: {field}")
        if arrays and not np.array_equal(arrays[-1][-1],a[0]):
            raise ValueError(f"Discontinuous reference fields at {start} ms: {field}")
        arrays.append(a)
        names.append(dict(field=str(field),start_ms=start,end_ms=end,time_sha=sha(time_path),report_sha=sha(field.parent/"report.json")))
        expected = end
    if expected != 2000 or len(arrays[0]) != 351:
        raise ValueError("Expected a 0–700 prefix and a continuous reference ending at 2000 ms")
    xy=np.load(coords,allow_pickle=False); alive=np.load(mask,allow_pickle=False)
    if xy.shape!=(43573,2) or alive.dtype!=np.bool_ or alive.shape!=(43573,) or int(alive.sum())!=42195:
        raise ValueError("Unexpected v10 physical grid or closed-ring survivor mask")
    return arrays,xy,alive,dict(segments=names,coords_sha256=sha(coords),survivor_mask_sha256=sha(mask))


def worker(args):
    """Dedicated inference process, with no path to reference labels among allowed numerical reads."""
    observed,output=args.observed.resolve(),args.output.resolve()
    allowed={p.resolve() for p in (observed/"coords.npy",observed/"prefix.npy",args.checkpoint,args.event_checkpoint)}
    pending=(output/f"prediction-{os.getpid()}.tmp.npy").resolve()
    seen=set()
    def audit(event, data):
        if event!="open" or isinstance(data[0],int):return
        path=Path(os.fsdecode(data[0]))
        if path.suffix.lower() not in (".npy",".npz",".pth",".pt",".ckpt"):return
        path=path.resolve()
        if path==pending or isinstance(data[1],str) and not ("r" in data[1] or "+" in data[1]):return
        if path not in allowed:raise PermissionError(f"Numerical read outside inference inputs: {path}")
        seen.add(path)
    sys.addaudithook(audit)
    sys.argv=[str(FORECAST),"--phase","forecast","--reference",str(observed),"--run-dir",str(output),
              "--checkpoint",str(args.checkpoint.resolve()),"--event-checkpoint",str(args.event_checkpoint.resolve()),
              "--branch","closed_ring","--forecast-steps","750","--device",args.device]
    try:
        runpy.run_path(str(FORECAST),run_name="__main__")
    except SystemExit as ex:
        if ex.code not in (None,0):raise
    if seen!=allowed:raise RuntimeError("Inference did not read exactly the frozen checkpoints and two observation files")
    write(output/"input_audit.json",dict(observations_ms=[0,500],confirmed_allowed_files_only=True,
          allowed_numeric_reads=sorted(str(p) for p in seen),weights=[str(args.checkpoint),str(args.event_checkpoint)]))


def score(arrays, xy, alive, prediction):
    sys.path.insert(0,str(PROJECT))
    from configs.metrics import crossing_metrics
    if prediction.shape!=(750,43573,2):
        raise ValueError("Expected prediction on 502:2:2000 for all nodes and both fields")
    delta=np.empty((750,2),np.float64)
    true_cross=np.empty((250,int(alive.sum())),dtype=bool)
    pred_cross=np.empty_like(true_cross)
    previous_truth=arrays[0][250,alive,0]
    previous_pred=previous_truth
    offset=0
    for index,part in enumerate(arrays):
        # First reference contains the observed anchor. Adjacent branches share their boundary state.
        values=part[251:] if index==0 else part[1:]
        for start in range(0,len(values),10):
            truth=values[start:start+10,alive].astype(np.float64)
            predicted=prediction[offset:offset+len(truth),alive].astype(np.float64)
            stop=offset+len(truth)
            delta[offset:stop]=np.square((predicted-truth)/RANGES).mean(axis=1)
            if stop>500:
                first=max(0,500-offset)
                for val,prev,output in ((truth,previous_truth,true_cross),(predicted,previous_pred,pred_cross)):
                    prior=np.concatenate((prev[None],val[:-1,:,0]))
                    output[offset+first-500:stop-500]=(prior[first:]<-20.)&(val[first:,:,0]>=-20.)
            previous_truth,previous_pred=truth[-1,:,0],predicted[-1,:,0]
            offset=stop
    if offset!=750 or not np.isfinite(delta).all():raise ValueError("Incomplete or nonfinite full-field scores")
    frame=100*np.sqrt(delta)
    window=100*np.sqrt(delta.reshape(3,250,2).mean(axis=1))
    inside=np.linalg.norm(xy[alive].astype(float)-[40.,40.],axis=1)<10.75
    events={k:crossing_metrics(true_cross[:,m],pred_cross[:,m],tolerance_ms=20.,dt_ms=2.) for k,m in (("inside",inside),("outside",~inside))}
    return dict(windows=window.tolist(),endpoint=frame[-1].tolist(),events=events,nodes=int(alive.sum()),
                max_frame=frame.max(0).tolist(),frames_at_or_above10=int((frame>=10.).any(axis=1).sum()),
                late_frames_both_under10=int((frame[500:]<10.).all(axis=1).sum())),frame


def output_case(args,key,rec,ident):
    dest=args.output.resolve()/args.split/key
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/".lock").open("a") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        arrays,xy,alive,refs=reference_fields(rec)
        provenance=dict(key=key,split=args.split,model_and_evaluator=ident,reference=refs)
        complete=dest/"evaluation.json"
        if complete.exists():
            old=read(complete)
            if any(old.get(k)!=v for k,v in provenance.items()):raise ValueError(f"Conflicting immutable result at {dest}")
            artifacts=[dest/"frame_nrmse.npy",dest/"forecast.json",dest/"input_audit.json"]
            if args.keep_predictions:artifacts.append(dest/"prediction.npy")
            if all(p.is_file() and sha(p)==old["outputs_sha256"].get(p.name) for p in artifacts):return
        with tempfile.TemporaryDirectory(prefix=".case-",dir=dest) as scratch:
            work=Path(scratch);observed=work/"observed";observed.mkdir()
            np.save(observed/"coords.npy",xy,allow_pickle=False)
            np.save(observed/"prefix.npy",np.asarray(arrays[0][:251]),allow_pickle=False)
            subprocess.run([sys.executable,"-B",str(HERE),"_forecast","--device",args.device,"--observed",str(observed),
                            "--output",str(work),"--checkpoint",str(args.checkpoint),"--event-checkpoint",str(args.event_checkpoint)],check=True)
            forecast=read(work/"forecast.json")
            if forecast.get("input_ms")!=[0,500] or forecast.get("first_ms")!=502 or forecast.get("last_ms")!=2000 or forecast.get("branch")!="closed_ring":
                raise ValueError("Deployment time grid or event branch does not match")
            if forecast.get("checkpoint_sha256")!=ident["pre_sha256"] or forecast.get("event_checkpoint_sha256")!=ident["event_sha256"]:
                raise ValueError("Prediction weights differ from locked weights")
            prediction=np.load(work/"prediction.npy",mmap_mode="r",allow_pickle=False)
            metrics,frame=score(arrays,xy,alive,prediction)
            np.save(work/"frame_nrmse.npy",frame)
            prediction_sha=sha(work/"prediction.npy")
            artifacts=["frame_nrmse.npy","input_audit.json","forecast.json"]
            if args.keep_predictions or (dest/"prediction.npy").exists():artifacts.append("prediction.npy")
            hashes={filename:sha(work/filename) for filename in artifacts}
            report=dict(**provenance,**metrics,check=True,batch=rec["batch"],sample=rec["sample"],units_percent_ranges=RANGES.tolist(),
                        windows_ms=[[502,1000],[1002,1500],[1502,2000]],event_ms=700,
                        prediction_sha256=prediction_sha,outputs_sha256=hashes,slurm_job=os.environ["SLURM_JOB_ID"])
            for filename in artifacts:(work/filename).replace(dest/filename)
            write(complete,report)
            print(key,metrics["windows"],metrics["endpoint"],flush=True)


def main():
    if not os.environ.get("SLURM_JOB_ID"):raise SystemExit("Run project code through server254 Slurm")
    ap=argparse.ArgumentParser(description=__doc__)
    commands=ap.add_subparsers(dest="command",required=True)
    for cmd in ("run","summary","freeze","_forecast"):
        sub=commands.add_parser(cmd)
        sub.add_argument("--output",required=True,type=Path)
        sub.add_argument("--checkpoint",required=True,type=Path)
        sub.add_argument("--event-checkpoint",required=True,type=Path)
        if cmd in ("run","summary"):
            scope=sub.add_mutually_exclusive_group(required=True)
            scope.add_argument("--manifest",type=Path);scope.add_argument("--reference",type=Path)
            sub.add_argument("--split",required=True,choices=list(SPLIT_N));sub.add_argument("--case",action="append")
            sub.add_argument("--weights-lock",type=Path)
        if cmd=="run":
            sub.add_argument("--shard",type=int,default=0);sub.add_argument("--shards",type=int,default=1)
            sub.add_argument("--keep-predictions",action="store_true")
        if cmd=="summary":sub.add_argument("--partial",action="store_true")
        if cmd=="_forecast":sub.add_argument("--observed",type=Path,required=True)
        if cmd in ("_forecast","run"):sub.add_argument("--device",default="cuda")
    args=ap.parse_args()
    if args.command=="_forecast":return worker(args)
    ident=signature(args.checkpoint,args.event_checkpoint)
    if args.command=="freeze":
        document=dict(frozen_for_test=True,model_and_evaluator=ident,pre=str(args.checkpoint.resolve()),
                      post=str(args.event_checkpoint.resolve()),job=os.environ["SLURM_JOB_ID"])
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open("x",encoding="utf8") as f:f.write(json.dumps(document,indent=2)+"\n")
        return
    lock_test(args,ident)
    selected=records(args)
    if args.command=="run":
        if not 0<=args.shard<args.shards:raise ValueError("Shard must be in [0,shards)")
        for key,rec in selected[args.shard::args.shards]:output_case(args,key,rec,ident)
        return
    picked=[]
    for key,record in selected:
        loc=args.output/args.split/key/"evaluation.json"
        if not loc.exists() and args.partial:continue
        res=read(loc)
        if not res["check"] or res["model_and_evaluator"]!=ident or res["key"]!=key or res["split"]!=args.split:
            raise ValueError(f"Mismatched completed result {loc}")
        picked.append(res)
    if not picked or not args.partial and len(picked)!=SPLIT_N[args.split]:
        raise ValueError(f"Expected full {args.split} split of {SPLIT_N[args.split]} cases for a formal aggregate")
    windows=np.asarray([r["windows"] for r in picked]);ends=np.asarray([r["endpoint"] for r in picked])
    summary=dict(split=args.split,cases=len(picked),expected_cases=SPLIT_N[args.split],complete_split=len(picked)==SPLIT_N[args.split],
                 windows_mean_equal_case=windows.mean(0).tolist(),endpoint_mean_equal_case=ends.mean(0).tolist(),
                 endpoint_both_under10_cases=int((ends<10.).all(1).sum()),node_count_per_case=42195,
                 frames_per_window_per_case=250,physical_ranges=RANGES.tolist(),model_and_evaluator=ident,
                 per_case_keys=[r["key"] for r in picked])
    write(args.output/(args.split+("_partial" if args.partial else "")+"_summary.json"),summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
