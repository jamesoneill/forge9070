#!/usr/bin/env python3
"""Explicit, reproducible Qwen4/qwen4exp model-fit and CPU/Vulkan sweep.

Requires a locally supplied complete GGUF checkpoint. No model downloading and no
vendor speed claim. A failed/unsupported backend is reported, never substituted.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys

def sha256_stream(path):
    digest=hashlib.sha256()
    with path.open("rb") as source:
        while chunk:=source.read(4*1024*1024):
            digest.update(chunk)
    return digest.hexdigest()

def execute(cmd, *, stdin=None):
    completed=subprocess.run(cmd, input=stdin, text=True, capture_output=True, timeout=3600)
    result={"argv":cmd[1:],"returncode":completed.returncode,
            "stderr_tail":completed.stderr[-4096:]}
    if completed.returncode == 0:
        try: result["report"]=json.loads(completed.stdout)
        except json.JSONDecodeError:
            result["error"]="command did not emit a JSON object"
            result["returncode"]=1
    else:
        result["error"]=completed.stdout[-2048:] or completed.stderr[-2048:]
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True,help="First shard of an already downloaded, complete local GGUF")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--prompt-file",type=Path,required=True)
    p.add_argument("--backend",choices=("cpu","vulkan","hybrid"),default="vulkan")
    p.add_argument("--contexts",type=int,nargs="+",default=[4096,32768])
    p.add_argument("--requests",type=int,nargs="+",default=[1,2,4])
    p.add_argument("--decode-steps",type=int,default=128)
    p.add_argument("--reps",type=int,default=3)
    p.add_argument("--warmup",type=int,default=1)
    p.add_argument("--target-vram-mib",type=int,default=16384)
    args=p.parse_args()
    model=args.model.resolve(strict=True)
    binary=args.binary.resolve(strict=True)
    prompt=args.prompt_file.read_text(encoding="utf-8")
    if not prompt.strip() or len(prompt.encode("utf-8"))>128*1024:
        p.error("prompt must contain text and not exceed 128 KiB")
    if not all(128<=c<=1048576 for c in args.contexts):p.error("invalid context size")
    if not all(1<=n<=4 for n in args.requests):p.error("request counts must be 1..4")
    if not (1<=args.decode_steps<=4096 and 1<=args.reps<=20 and 0<=args.warmup<=20):
        p.error("invalid benchmark repetition or token budget")
    report={"schema":"nextora.qwen4-benchmark.v1",
            "created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
            "checkpoint_first_shard":str(model),
            "checkpoint_first_shard_sha256":sha256_stream(model),
            "executable_sha256":sha256_stream(binary),
            "backend_requested":args.backend,"prompts_are_not_recorded":True,
            "limitations":["Checkpoint format/runtime compatibility must pass independently",
                "Recorded driver and adapter must identify an actual device, not llvmpipe",
                "Results are not cross-vendor comparisons or proof of pretrained quality",
                "Complete multi-shard checkpoint hashes must be recorded separately"],
            "runs":[]}
    report["inspect"]=execute([str(binary),"inspect","--model",str(model),"--ctx",str(min(args.contexts))])
    for context in args.contexts:
        fit=[str(binary),"model-fit","--model",str(model),"--ctx",str(context),
             "--requests",str(max(args.requests)),"--target-vram-mib",str(args.target_vram_mib)]
        report["runs"].append({"phase":"model-fit","ctx":context,**execute(fit)})
        for requests in args.requests:
            command=[str(binary),"bench","--model",str(model),"--backend",args.backend,
                "--ctx",str(context),"--prompt","-","--requests",str(requests),
                "--decode-steps",str(args.decode_steps),"--reps",str(args.reps),
                "--warmup",str(args.warmup)]
            report["runs"].append({"phase":"bench","ctx":context,"requests":requests,
                **execute(command,stdin=prompt)})
    report["passed"]=report["inspect"]["returncode"]==0 and all(
        entry["returncode"]==0 for entry in report["runs"])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"passed":report["passed"],"output":str(args.output),
        "measurements":len(report["runs"])},indent=2))
    return 0 if report["passed"] else 1

if __name__=="__main__":
    sys.exit(main())
