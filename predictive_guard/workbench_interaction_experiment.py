"""Version-four interaction collection, with a frozen family split and causal suffixes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

from .workbench_data import INTERACTION_PROTOCOL, CLEAN_INTERACTION_PROTOCOL
from .workbench_learning import freeze_source, write_json


def collect_episode(arguments):
    from .workbench_simulation import WorkbenchConfig, collect_workbench
    from .workbench_readiness import audit_recording, write_camera_review

    root, seed, variant, *options = arguments
    clean_supervision = bool(options[0]) if options else False
    target = root / f"{seed}_{variant}"
    started = perf_counter()
    collect_workbench(WorkbenchConfig(seed=seed, variant=variant, varied=True, interaction_data=True,
                                     window_stride=4, branch_at_s=2.8, clean_supervision=clean_supervision), target)
    report = audit_recording(target)
    if clean_supervision:
        from .workbench_training_audit import audit_recording as audit_training_labels
        supervision, _ = audit_training_labels(target, render=True)
        write_json(target/'supervision_audit.json', supervision)
        if any(supervision['counts'][f'{name}_off_surface_above_1cm'] for name in ('cube', 'fan')):
            raise ValueError('clean collection failed independent material surface check; retain the failed recording')
        if supervision['independent_render']['counts']['material_disagreements']:
            raise ValueError('clean collection failed independent visual supervision check')
        for name in ('cube', 'fan'):
            velocity_check = supervision['metrics'][f'{name}_velocity_from_saved_generalized_state_error_mps']
            if velocity_check is not None and velocity_check['maximum'] > 1e-5:
                raise ValueError('clean collection failed generalized-state velocity check')
    write_camera_review(target)
    write_json(target / "audit.json", report)
    write_json(target / "manifest.json", dict(sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in target.iterdir() if p.is_file() and p.name != "manifest.json"}))
    print(json.dumps(dict(recording=target.name, windows=report["windows"],
                         falling_windows=report["moving_fan_observed_windows"], seconds=perf_counter()-started)), flush=True)
    return report


def collect_dataset(root: Path, workers: int, resume=False, clean_supervision=False):
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
        freeze_source(root)
    families = dict(train=list(range(9400, 9424)), validation=list(range(9424, 9432)), test=list(range(9432, 9440)))
    gate = dict(robot_link_p95_m=.02, moving_cube_p95_m=.04, observed_fan_p95_m=.08,
                minimum_motion_families_per_category=3, minimum_observed_fan_windows=8,
                explanation="unchanged development geometry thresholds; not a safety guarantee")
    protocol = CLEAN_INTERACTION_PROTOCOL if clean_supervision else INTERACTION_PROTOCOL
    specification = dict(protocol=protocol, families=families, promotion_gate=gate,
               test_policy="held out from checkpoint and algorithm selection",
               windows="0.2 s stride; only remaining already-issued actions; padded future steps excluded",
               independent_units="40 source families, not overlapping windows")
    if resume:
        if json.loads((root / "split.json").read_text()) != specification:
            raise ValueError("resume must preserve frozen split and protocol")
        original = root / "implementation" / "workbench_simulation.py"
        if original.read_bytes() != Path(__file__).with_name("workbench_simulation.py").read_bytes():
            raise ValueError("collector physics changed; use a new dataset version")
        retained_source = root / "resume_implementation"
        retained_source.mkdir(exist_ok=False)
        freeze_source(retained_source)
    else:
        write_json(root / "split.json", specification)
    tasks = [(root, seed, variant, clean_supervision) for split in families.values() for seed in split
             for variant in ("push_drop", "push_no_drop", ("stationary_drop", "reverse_drop", "brake_drop")[seed % 3])]
    reports, pending = [], []
    for task in tasks:
        directory = root / f"{task[1]}_{task[2]}"
        if resume and (directory / "manifest.json").exists():
            manifest = json.loads((directory / "manifest.json").read_text())["sha256"]
            if any(hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected for name, expected in manifest.items()):
                raise ValueError("completed recording changed")
            reports.append(json.loads((directory / "audit.json").read_text()))
        else:
            if directory.exists():
                retained = root / "failed_recordings" / directory.name
                if retained.exists() or root.resolve() not in retained.resolve().parents:
                    raise ValueError("invalid failed-recording retention target")
                retained.parent.mkdir(exist_ok=True)
                directory.rename(retained)
            pending.append(task)
    failures = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(collect_episode, task): task for task in pending}
        for future in as_completed(futures):
            try:
                reports.append(future.result())
            except Exception as error:
                task = futures[future]
                failures.append(dict(seed=task[1], variant=task[2], error=repr(error)))
                write_json(root / "collection_failures.json", failures)
            write_json(root / "collection_progress.json", dict(episodes=len(reports), recordings=reports))
    if failures:
        raise RuntimeError("collection failures retained; inspect collection_failures.json")
    write_json(root / "collection_complete.json", dict(protocol=protocol, episodes=len(reports),
               windows=sum(r["windows"] for r in reports), observed_falling_windows=sum(r["moving_fan_observed_windows"] for r in reports),
               recordings=reports))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["pilot", "collect"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clean-supervision", action="store_true")
    args = parser.parse_args()
    if args.command == "pilot":
        args.output.mkdir(parents=True, exist_ok=False)
        freeze_source(args.output)
        collect_episode((args.output, 9490, "push_drop", args.clean_supervision))
    else:
        collect_dataset(args.output, args.workers, args.resume, args.clean_supervision)


if __name__ == "__main__":
    main()
