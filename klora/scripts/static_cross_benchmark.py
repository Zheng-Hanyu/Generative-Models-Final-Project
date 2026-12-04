#!/usr/bin/env python3
"""Paired native-vLLM static cross evaluation; reuse the published benchmark."""
import argparse,copy,json,os,re,sys,time,traceback
from pathlib import Path
from urllib.request import urlopen
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/"src"))
import unified_framework as uf
RUN=ROOT/"report/klora/runs/static_cross_pilot_20261201_01";RUN.mkdir(parents=True,exist_ok=True)
def save(name,x):uf.write_json(RUN/name,x)
def counters(url):
    text=urlopen(url+"/metrics",timeout=30).read().decode();values={}
    for line in text.splitlines():
        if not line.startswith("vllm:spec_decode_") or "_total" not in line:continue
        m=re.match(r"([^ {]+)(?:\{([^}]*)\})?\s+([0-9.eE+-]+)",line)
        if not m:continue
        pos=re.search(r'position="(\d+)"',m[2] or "")
        key=m[1]+(":"+pos[1] if pos else "")
        values[key]=values.get(key,0)+float(m[3])
    return values
class MeasuredExperiment(uf.Experiment):
    def benchmark_cell(self,directory,phase,concurrency,seed,cell=None):
        original=uf.warmup;snapshot={}
        def warm(url):original(url);snapshot.update(counters(url))
        uf.warmup=warm
        previous=self.protocol["holdout_prompts"]
        if concurrency==32:self.protocol["holdout_prompts"]=64
        try:
            speed=super().benchmark_cell(directory,phase,concurrency,seed,cell)
            after=counters(self.url);delta={k:after.get(k,0)-snapshot.get(k,0) for k in set(after)|set(snapshot)}
            rounds=delta.get("vllm:spec_decode_num_drafts_total",0)
            accepted=delta.get("vllm:spec_decode_num_accepted_tokens_total",0)
            drafted=delta.get("vllm:spec_decode_num_draft_tokens_total",0)
            positions={k.split(":")[-1]:v/rounds for k,v in delta.items() if "per_pos_total:" in k} if rounds else {}
            uf.write_json(directory/(uf.cell_name(phase,concurrency,seed)+"-spec-metrics.json"),{"counter_delta":delta,"draft_rounds":rounds,"mean_acceptance_length_including_bonus":1+accepted/rounds if rounds else None,"draft_acceptance_rate":accepted/drafted if drafted else None,"prefix_survival":positions,"warmup_excluded":True})
            return speed
        finally:uf.warmup=original;self.protocol["holdout_prompts"]=previous
def await_model(label):
    path=ROOT/"report/klora/runs"/label/"status.json"
    deadline=time.time()+3600
    while time.time()<deadline:
        if path.exists():
            status=uf.read_json(path)
            if status["state"]=="completed":return uf.read_json(path.parent/"result.json")["export"]
            if status["state"]=="failed":raise RuntimeError(f"Training failed: {label}")
        time.sleep(10)
    raise TimeoutError(label)
def main():
    started=time.time();save("status.json",{"state":"running","phase":"native_static_cross","pid":os.getpid(),"gpu":0,"started_at":started})
    try:
        config=copy.deepcopy(uf.read_json(ROOT/"config/unified_framework.json"))
        draft="/home/genai/models/Qwen3.8-27B-DFlash2"
        config["methods"]["dflash"]["reference"]["spec"]["model"]=draft
        args=argparse.Namespace(gpu=0,port=24984,output=ROOT/"results/klora/static_cross_pilot_20261201_01",model="/home/model/Qwen3.8-27B-FP8",draft_model=None,vllm="/home/genai/.pixi/envs/default/bin/vllm",bench_deps="",method="dflash",dataset=ROOT/"data/spec_bench/question.jsonl",workloads=None,skip_stress=True)
        with uf.reserve_gpu(args) as gpu:
            ex=MeasuredExperiment(args,config,gpu)
            extra=copy.deepcopy(config["protocol"]);extra["concurrencies"]=[32];extra["holdout_prompts"]=64
            temp=args.output/"c32_workloads";uf.write_workloads(temp,args.dataset,extra)
            for seed in config["protocol"]["holdout_seeds"]:
                for c in (8,32):
                    name=uf.cell_name("holdout",c,seed)+".jsonl"
                    source=(args.output/"workloads"/(uf.cell_name("holdout",4,seed)+".jsonl")) if c==8 else temp/name
                    destination=args.output/"workloads"/name
                    text=source.read_text()
                    if destination.exists():assert destination.read_text()==text
                    else:destination.write_text(text)
            ex.protocol=copy.deepcopy(config["protocol"]);ex.protocol["concurrencies"]=[1,4,8,16,32]
            uf.write_json(args.output/"extended_protocol.json",{"primary_protocol_unchanged":True,"extra_c8_reuses_same_heldout_prompts_as_c4":True,"extra_c32_three_independent_64_request_groups":True,"concurrencies":ex.protocol["concurrencies"],"holdout_requests":{"1":30,"4":30,"8":30,"16":30,"32":64},"tuning_pool_never_evaluated":True})
            models={"original":draft,"single_k7":await_model("single_k7_pilot_20261201_01"),"multi_k":await_model("multi_k_pilot_20261201_01"),"specific_k5":await_model("specific_k5_pilot_20261201_01"),"multi_matched":await_model("multi_matched_pilot_20261201_01")}
            profiles=[config["methods"]["normal"]["reference"]]
            for name,path in models.items():
                for k in (5,7):profiles.append({"id":f"{name}-k{k}","spec":{"method":"dflash","num_speculative_tokens":k,"quantization":"mxfp8","model":path}})
            records=[]
            for profile in profiles:
                if time.time()-started>10800:raise TimeoutError("Static cross 3-hour guard exceeded")
                try:record=ex.measure(profile,"holdout")
                except Exception as e:record={"profile":profile,"error":repr(e)}
                records.append(record);save("partial.json",records)
            save("result.json",{"records":records,"specific_k7_reuses_single_k7_checkpoint":True,"all_models_quantized_mxfp8":True,"three_paired_rounds":True})
        failed=[r for r in records if "error" in r]
        save("status.json",{"state":"completed" if not failed else "failed","exit_code":0 if not failed else 1,"pid":os.getpid(),"finished_at":time.time(),"failed_profiles":[r["profile"]["id"] for r in failed]})
        (RUN/"exit_code").write_text("0\n" if not failed else "1\n")
    except BaseException as e:
        save("failure.json",{"error":repr(e),"traceback":traceback.format_exc()});save("status.json",{"state":"failed","exit_code":1,"error":repr(e)});(RUN/"exit_code").write_text("1\n");raise
if __name__=="__main__":main()
