"""Batch-one latency with explicit scope; this is not an end-to-end robot deadline."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .workbench_data import WorkbenchEpisode
from .workbench_models import CoupledWorkbenchDynamics, WorkbenchModelConfig


@torch.inference_mode()
def benchmark(checkpoint, recording, output, repeats=40):
    if output.exists():
        raise ValueError("retain earlier timing")
    torch.set_num_threads(2)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = WorkbenchModelConfig(**saved["config"])
    episode = WorkbenchEpisode.load(recording)
    # Use several temporal phases, not a single convenient repeated input.
    indices = np.linspace(0, len(episode.times)-1, min(8, len(episode.times)), dtype=int)
    samples = []
    for index in indices:
        sample = {k: torch.tensor(v[index:index+1], dtype=torch.float32) for k, v in episode.inputs.items()}
        sample["rgb"] /= 255.
        sample["actions"] = torch.tensor(episode.actions[index:index+1], dtype=torch.float32)
        if config.motion_features:
            from .workbench_motion import rgbd_motion
            sample["visual_motion"] = torch.tensor(rgbd_motion({k: v[index] for k, v in episode.inputs.items()}))[None]
        samples.append(sample)
    result = {}
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        model = CoupledWorkbenchDynamics(config).to(device).eval()
        model.load_state_dict(saved["state_dict"])
        def synchronize():
            if device == "cuda":
                torch.cuda.synchronize()
        ready = [{k: v.to(device) for k, v in sample.items()} for sample in samples]
        for index in range(5):
            model(ready[index % len(ready)])
        synchronize()
        forward, transfer_and_forward = [], []
        for index in range(repeats):
            synchronize(); started = perf_counter()
            model(ready[index % len(ready)])
            synchronize(); forward.append((perf_counter()-started)*1000)
            synchronize(); started = perf_counter()
            sample = {k: v.to(device, copy=True) for k, v in samples[index % len(samples)].items()}
            model(sample)
            synchronize(); transfer_and_forward.append((perf_counter()-started)*1000)
        def stats(values):
            return dict(p50_ms=float(np.percentile(values, 50)), p95_ms=float(np.percentile(values, 95)),
                        maximum_ms=float(max(values)), timed_calls=len(values))
        result[device] = dict(forward=stats(forward), prepared_cpu_tensors_transfer_and_forward=stats(transfer_and_forward))
        del model, ready
    report = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), config=asdict(config),
                  parameters=sum(v.numel() for k, v in saved["state_dict"].items() if not k.startswith("kinematics.")),
                  batch_size=1, threads=2, torch_version=str(torch.__version__),
                  gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                  measurements=result, included=dict(rgbd_cnn=True, temporal_matching=config.interaction_graph,
                  geometric_graph=config.interaction_graph, two_model_rollout_steps=config.horizon,
                  optional_rgbd_motion_features=config.motion_features),
                  excluded="sensor capture/delivery, point-cloud construction/selection, file I/O, safety checking, VLA and controller",
                  prepared_tensor_scope="transfer scope starts with normalized CPU tensors; sensor preprocessing is not included",
                  interpretation="local PyTorch eager timing; no full control-loop deadline claim")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark(args.checkpoint, args.recording, args.output)
