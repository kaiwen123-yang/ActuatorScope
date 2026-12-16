"""Single-stream software replay of a trusted local pack. No bus, motor or SDK I/O.

The ORT branch tests the harness on a host; --backend trt10 is for a
separately connected Jetson. Outputs terminate at a volatile software queue.
"""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

from study import atomic, csv_bytes, digest, encode, heartbeat, longest
from host import distribution


def load_pack(folder):
    receipt = json.loads((folder / "pack.json").read_bytes())
    src, raw = folder / "static.onnx", folder / "cases.npz"
    if (receipt["schema"] != 1 or receipt["hardware_feedback"] or
            digest(src.read_bytes()) != receipt["model_sha256"] or
            digest(raw.read_bytes()) != receipt["cases_sha256"]):
        raise ValueError("invalid replay pack")
    data = {}
    with np.load(raw, allow_pickle=False) as f:
        for name in receipt["input_names"] + receipt["output_names"]:
            data[name] = f[name]
    if (len({len(a) for a in data.values()}) != 1 or
            not all(np.isfinite(a).all() for a in data.values()) or
            set(receipt["input_names"]) & set(receipt["output_names"])):
        raise ValueError("invalid data or output leakage")
    return receipt, src, data


def text_value(path):
    try:
        return Path(path).read_text(encoding="utf8").strip("\0\n")
    except OSError:
        return "NA"


def query(args):
    try:
        p = subprocess.run(args, text=True, capture_output=True, check=True)
        return p.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "NA"


def telemetry():
    """Best effort read-only kernel telemetry. Preserve unavailable fields."""
    data = {}
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        name = text_value(zone / "type")
        if any(s in name.lower() for s in ("cpu", "gpu", "soc")):
            data[name + "_mC"] = text_value(zone / "temp")
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        if "ina3221" not in text_value(hw / "name"):
            continue
        for label in hw.glob("in*_label"):
            name = text_value(label)
            number = label.name[2:-6]
            volt = text_value(hw / f"in{number}_input")
            current = text_value(hw / f"curr{number}_input")
            if volt.isdigit() and current.isdigit():
                data[name + "_mW"] = float(volt)*float(current)/1.e3
    return dict(data, load_1m=os.getloadavg()[0] if hasattr(os, "getloadavg") else "NA")


class Ort:
    def __init__(self, path, info, data):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.meta = dict(ort=ort.__version__, precision="FP32")
        self.inputs = info["input_names"]
        self.outputs = info["output_names"]

    def __call__(self, inputs):
        return dict(zip(self.outputs, self.model.run(self.outputs, inputs)))


class TensorRT10:
    def __init__(self, path, info, data):
        import torch
        import tensorrt as trt

        if trt.__version__.split(".")[0] != "10":
            raise RuntimeError("this offline builder targets TensorRT 10.x only")
        self.torch = torch
        self.logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(self.logger)
        builder.max_threads = 1
        net = builder.create_network(0)
        parser = trt.OnnxParser(net, self.logger)
        if not parser.parse(path.read_bytes()):
            raise ValueError([str(parser.get_error(i)) for i in range(parser.num_errors)])
        cfg = builder.create_builder_config()
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        cfg.set_flag(trt.BuilderFlag.FP16)
        cfg.max_aux_streams = 0
        blob = builder.build_serialized_network(net, cfg)
        if blob is None:
            raise RuntimeError("TensorRT engine build failed")
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(blob)
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.inputs = info["input_names"]
        self.outputs = info["output_names"]
        self.device, self.host = {}, {}
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        if set(names) != set(self.inputs + self.outputs):
            raise ValueError("unexpected engine binding")
        for name in names:
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            if shape != data[name][0].shape or dtype != data[name].dtype:
                raise ValueError(f"binding mismatch {name}")
            self.host[name] = torch.empty_like(torch.from_numpy(data[name][0]), pin_memory=True)
            self.device[name] = torch.empty_like(self.host[name], device="cuda")
            if not self.ctx.set_tensor_address(name, self.device[name].data_ptr()):
                raise RuntimeError(f"cannot bind {name}")
        self.meta = dict(tensorrt=trt.__version__, precision="FP16 permitted with FP32 fallback",
                         torch=torch.__version__, cuda=torch.version.cuda,
                         gpu=torch.cuda.get_device_name(), engine=digest(bytes(blob)))

    def __call__(self, inputs):
        torch = self.torch
        with torch.cuda.stream(self.stream):
            for name, value in inputs.items():
                self.host[name].copy_(torch.from_numpy(value))
                self.device[name].copy_(self.host[name], non_blocking=True)
            if not self.ctx.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT dispatch failed")
            for name in self.outputs:
                self.host[name].copy_(self.device[name], non_blocking=True)
            self.stream.synchronize()
        return {name: self.host[name].numpy() for name in self.outputs}


def run(pack, out, mode, count, warmup):
    if count < 24 or warmup < 1:
        raise ValueError("at least one 24-slot sequence and warmup required")
    out.mkdir(exist_ok=True, parents=True)
    info, path, data = load_pack(pack)
    board = text_value("/proc/device-tree/model")
    job = dict(backend=mode, board=board, platform=platform.machine(), status="running",
               model=info["model_sha256"], samples=count, warmup=warmup, physical_tx="NA",
               scope=info["scope"], thermal_steady_state="unverified")
    if mode == "trt10":
        job.update(jetpack=query(["dpkg-query", "-W", "nvidia-jetpack"]),
                   power_mode=query(["nvpmodel", "-q"]), release=text_value("/etc/nv_tegra_release"))
    with heartbeat(out, job):
        engine = (TensorRT10 if mode == "trt10" else Ort)(path, info, data)
        job.update(engine.meta)
        cases = len(data["cost"])
        rows = []
        sensors = []
        qmax = cmax = 0.
        queue = deque(maxlen=1)
        for k in range(-warmup, count):
            i = k % cases
            t0 = time.perf_counter_ns()
            batch = {name: data[name][i] for name in engine.inputs}
            t1 = time.perf_counter_ns()
            outputs = engine(batch)
            t2 = time.perf_counter_ns()
            if not all(np.isfinite(y).all() for y in outputs.values()):
                raise FloatingPointError("non-finite engine output")
            candidate = outputs["cost"].argmin()
            queue.append((k, candidate))
            t3 = time.perf_counter_ns()
            tag, proposal = queue.popleft()
            # No physical clock. These are thresholds for offline replay only.
            budget = 1 if k % 24 == 0 else 17
            elapsed = (t3-t0)*1e-6
            miss = elapsed > budget
            if tag != k:
                raise RuntimeError("old decision")
            if k < 0:
                continue
            chosen = -1 if miss else int(proposal)  # discard, no motor action
            target = data["cost"][i].argmin()
            qmax = max(qmax, float(np.abs(outputs["forecast"]-data["forecast"][i]).max()))
            cmax = max(cmax, float(np.abs(outputs["cost"]-data["cost"][i]).max()))
            rows.append(dict(tick=k, case=i, preprocess_ns=t1-t0, engine_ns=t2-t1,
                             select_ns=t3-t2, to_queue_ms=elapsed, budget_ms=budget,
                             late=int(miss), raw_choice=proposal, retained=chosen,
                             fp32_choice=target, flipped=int(proposal != target)))
            if k % 256 == 0:
                job["tick"] = k
                sensors.append(dict(tick=k, **telemetry()))
        samples = csv_bytes(rows)
        atomic(out / "ticks.csv", samples)
        atomic(out / "sensors.json", encode(sensors))
        reports = []
        for phase in ("all", "first", "later"):
            t = [r for r in rows if phase == "all" or (r["budget_ms"] == 1) == (phase == "first")]
            reports.append(dict(backend=mode, phase=phase, slots=len(t),
                                p99_engine=np.quantile([r["engine_ns"]*1e-6 for r in t], .99),
                                late=sum(r["late"] for r in t),
                                max_consecutive=longest(r["late"] for r in t) if phase == "all" else "NA",
                                flipped=sum(r["flipped"] for r in t),
                                max_q_mrad=qmax if phase == "all" else "NA",
                                max_cost_mrad=cmax if phase == "all" else "NA",
                                **distribution([r["to_queue_ms"] for r in t])))
        report = csv_bytes(reports)
        atomic(out / "p11_control_replay.csv", report)
        job.update(status="finished", exit=0, output=digest(report), trace=digest(samples))
        atomic(out / "summary.json", encode(job))
        print(job, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--backend", choices=("ort", "trt10"), default="ort")
    cli.add_argument("--count", type=int, default=3072)
    cli.add_argument("--warmup", type=int, default=64)
    args = cli.parse_args()
    run(args.pack, args.out, args.backend, args.count, args.warmup)
