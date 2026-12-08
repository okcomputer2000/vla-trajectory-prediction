"""Frozen-family data expansion and actual small-model learning/evaluation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import shutil
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .workbench_data import PROTOCOL, INTERACTION_PROTOCOL, WorkbenchEpisode, WorkbenchWindows, require_workbench_disjoint, require_clean_training_protocol
from .workbench_models import CoupledWorkbenchDynamics, WorkbenchModelConfig


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def freeze_source(root):
    destination = root / "implementation"
    destination.mkdir()
    files = list(Path(__file__).parent.glob("workbench*.py"))
    files += [Path(__file__).with_name("radar.py"), Path(__file__).with_name("field_data.py"),
              Path(__file__).parent / "assets" / "panda_kinematics.json"]
    files += list((Path(__file__).parent / 'assets').glob('panda_collision_surface_*.json'))
    hashes = {}
    for path in files:
        target = destination / path.relative_to(Path(__file__).parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    from importlib.metadata import version
    write_json(destination / "manifest.json", dict(sha256=hashes, versions={name: version(name) for name in
               ("torch", "numpy", "mujoco", "robosuite", "scipy", "Pillow")}))


def collect_one(arguments):
    from .workbench_simulation import WorkbenchConfig, collect_workbench
    from .workbench_readiness import audit_recording, write_camera_review
    root, seed, variant = arguments
    directory = root / f"{seed}_{variant}"
    started = perf_counter()
    if not directory.exists():
        collect_workbench(WorkbenchConfig(seed=seed, variant=variant, varied=True, branch_at_s=2.8), directory)
    report = audit_recording(directory)
    write_json(directory / "audit.json", report)
    write_camera_review(directory)
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.iterdir() if path.is_file() and path.name != "manifest.json"}
    write_json(directory / "manifest.json", dict(sha256=hashes))
    print(json.dumps(dict(recording=directory.name, windows=report["windows"], seconds=round(perf_counter()-started,1),
                         cube_m=report["cube_max_displacement_m"], fan_windows=report["moving_fan_observed_windows"])), flush=True)
    return report


def collect(root, seeds, workers=1, reuse=None):
    root.mkdir(parents=True, exist_ok=False)
    freeze_source(root)
    split = dict(train=seeds[:12], validation=seeds[12:16], test=seeds[16:])
    if len(seeds) != len(set(seeds)) or len(seeds) < 20:
        raise ValueError("require at least 20 distinct source families")
    # Initial physical-accuracy gate, fixed before looking at learned results.
    gate = dict(robot_link_p95_m=.02, moving_cube_p95_m=.04, observed_fan_p95_m=.08,
                minimum_motion_families_per_category=3, minimum_observed_fan_windows=8,
                explanation="development-stage geometry gate, not a safety guarantee")
    write_json(root / "split.json", dict(protocol=PROTOCOL, families=split, promotion_gate=gate,
               test_policy="test is opened only after validation checkpoint selection; never used to select epochs"))
    tasks = []
    for seed in seeds:
        variants = ("push_drop", "push_no_drop", ("brake_drop", "reverse_drop", "stationary_drop")[seed % 3])
        for variant in variants:
            directory = root / f"{seed}_{variant}"
            if reuse is not None and (reuse / directory.name / "manifest.json").exists():
                original = reuse / directory.name
                manifest=json.loads((original/"manifest.json").read_text())["sha256"]
                for name, expected in manifest.items():
                    if hashlib.sha256((original/name).read_bytes()).hexdigest()!=expected:
                        raise ValueError("reused recording changed")
                copied=WorkbenchEpisode.load(original/"episode.npz")
                if not copied.metadata["config"]["varied"] or copied.metadata["config"]["seed"] != seed:
                    raise ValueError("reused source configuration differs")
                shutil.copytree(original,directory)
            tasks.append((root,seed,variant))
    all_reports=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        futures=[pool.submit(collect_one,task) for task in tasks]
        for future in as_completed(futures):
            report=future.result()
            all_reports.append(report)
            write_json(root / "collection_progress.json", dict(recordings=all_reports))
    write_json(root / "collection_complete.json", dict(episodes=len(all_reports), windows=sum(r["windows"] for r in all_reports),
                                                       recordings=all_reports))


def load_split(root, families):
    episodes = []
    protocol = json.loads((root/'split.json').read_text())['protocol']
    for seed in families:
        paths = sorted(root.glob(f"{seed}_*/episode.npz"))
        if len(paths) != 3:
            raise ValueError(f"incomplete family {seed}")
        for path in paths:
            manifest = json.loads((path.parent / "manifest.json").read_text())["sha256"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["episode.npz"]:
                raise ValueError("changed episode")
            episode = WorkbenchEpisode.load(path)
            if episode.metadata['protocol'] != protocol:
                raise ValueError('recording protocol differs from the declared dataset; do not mix old and clean labels')
            episodes.append(episode)
    return episodes


def learning_loss(prediction, batch, return_terms=False):
    valid = batch["point_valid"][:, None] * batch["supervision_mask"]
    motion = (batch["target_velocity"].norm(dim=-1) > .05).float()
    position = (prediction["points"] - batch["target_points"]).square().sum(-1)
    velocity = (prediction["velocity"] - batch["target_velocity"]).square().sum(-1)
    # Balanced supervised strata prevent static background from overwhelming
    # the moving object signal. Labels are never network features.
    terms = {}
    def term(name, value, mask, coefficient=1.):
        terms[name] = ((value * mask).sum(), mask.sum(), coefficient)
    for label in (0, 1, 2, 3):
        mask = valid * (batch["loss_material"] == label)[:, None]
        for subset_name, subset, weight in (('all', mask, 1.), ('moving', mask * motion, 2.)):
            term(f'geometry_{label}_{subset_name}', position + .025 * velocity, subset, weight)
    horizon = batch.get("target_horizon_valid", torch.ones_like(batch["target_joint"][..., 0]))
    term('joint', (prediction["joint"][..., :9] - batch["target_joint"][..., :9]).square().mean(-1), horizon, 10.)
    term('joint_speed', (prediction["joint"][..., 9:] - batch["target_joint"][..., 9:]).square().mean(-1), horizon, .1)
    if "target_current_points" in batch:
        current_valid = batch["target_current_mask"] * batch["point_valid"]
        current_position = (prediction["initial_points"] - batch["target_current_points"]).square().sum(-1)
        current_speed = (prediction["initial_velocity"] - batch["target_current_velocity"]).square().sum(-1)
        endpoint = (prediction["endpoint_velocity"] - batch["target_endpoint_velocity"]).square().sum(-1)
        previous = torch.cat((batch["target_current_velocity"][:, None], batch["target_endpoint_velocity"][:, :-1]), dim=1)
        velocity_change = prediction.get('velocity_change', prediction['acceleration'] * .05)
        delta_speed = (velocity_change - (batch["target_endpoint_velocity"] - previous)).square().sum(-1)
        for label in (0, 1, 2, 3):
            selected = (batch["loss_material"] == label)
            cmask = current_valid * selected
            # Direct supervision of current state separates sensor-time alignment
            # from future dynamics; these targets remain offline loss channels.
            term(f'current_{label}', current_position + .05 * current_speed, cmask)
            fmask = valid * selected[:, None] * current_valid[:, None]
            term(f'endpoint_{label}', .015 * endpoint + .01 * delta_speed, fmask)
    if return_terms:
        return terms
    return sum(coefficient * numerator / denominator.clamp(min=1) for numerator, denominator, coefficient in terms.values())


@torch.inference_mode()
def validation_loss(model, loader, device, details=False,observed_cohort=False,precontact_objective=False):
    model.eval()
    totals = {}
    errors = {f'{name}_{horizon}': [] for name in ('robot', 'cube', 'fan') for horizon in (3, 7)}
    if observed_cohort:
        errors.update({f'observed_fall_{horizon}':[] for horizon in (3,7)})
    if precontact_objective:
        errors.update({f'precontact_{horizon}':[] for horizon in range(8)})
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        prediction = model(batch)
        terms = learning_loss(prediction, batch, return_terms=True)
        for name, (numerator, denominator, coefficient) in terms.items():
            total = totals.setdefault(name, [0., 0., coefficient])
            total[0] += float(numerator)
            total[1] += float(denominator)
        if details:
            links, _ = model.kinematics(batch['target_joint'][..., :9])
            robot_error = (prediction['links'] - links).norm(dim=-1).amax(-1)
            point_error = (prediction['points'] - batch['target_points']).norm(dim=-1)
            if precontact_objective:
                cohort=(batch['loss_material']==2)&(batch['point_valid']>.5)&(batch['target_current_mask']>.5)
                cohort&=(batch['observed']>.5)&(batch['target_current_velocity'].norm(dim=-1)>.2)
                for horizon in range(8):
                    mask=cohort&(batch['supervision_mask'][:,horizon]>.5)
                    errors[f'precontact_{horizon}'].extend(point_error[:,horizon][mask].cpu().tolist())
            for horizon in (3, 7):
                remaining = batch['target_horizon_valid'][:, horizon] > .5
                errors[f'robot_{horizon}'].extend(robot_error[:, horizon][remaining].cpu().tolist())
                for name, label, threshold in (('cube', 1, .05), ('fan', 2, .2)):
                    mask = (batch['loss_material'] == label) & (batch['point_valid'] > .5)
                    mask &= batch['supervision_mask'][:, horizon] > .5
                    mask &= batch['target_velocity'][:, horizon].norm(dim=-1) > threshold
                    errors[f'{name}_{horizon}'].extend(point_error[:, horizon][mask].cpu().tolist())
                if observed_cohort:
                    mask=(batch['loss_material']==2)&(batch['point_valid']>.5)&(batch['target_current_mask']>.5)
                    mask&=(batch['observed']>.5)&(batch['target_current_velocity'].norm(dim=-1)>.2)
                    mask&=batch['supervision_mask'][:,horizon]>.5
                    errors[f'observed_fall_{horizon}'].extend(point_error[:,horizon][mask].cpu().tolist())
    loss = sum(coefficient * numerator / max(denominator, 1) for numerator, denominator, coefficient in totals.values())
    if not details:
        return loss
    metrics = {name:dict(n=len(values),p95_m=float(np.percentile(values,95))) if values else None for name,values in errors.items()}
    mandatory=[f'{name}_{horizon}' for name in ('robot','cube') for horizon in (3,7)] if precontact_objective else list(metrics)
    if any(metrics[name] is None for name in mandatory):
        raise ValueError('validation lacks one of the frozen moving-geometry endpoints')
    if precontact_objective:
        selected={name:metric for name,metric in metrics.items() if name in mandatory or (name.startswith('precontact_') and metric is not None)}
        if not any(name.startswith('precontact_') for name in selected):
            raise ValueError('validation has no observed precontact falling surfaces')
        limits=dict(robot=.02,cube=.04,precontact=.08)
        return loss,max(metric['p95_m']/limits[name.split('_')[0]] for name,metric in selected.items()),metrics
    limits = dict(robot=.02, cube=.04, fan=.08,observed=.08)
    score = max(metric['p95_m']/limits[name.split('_')[0]] for name,metric in metrics.items())
    return loss, score, metrics


def fit(root, output, epochs, seed, device, motion_features=False, balanced_motion=False, interaction_graph=False, warm_start=None):
    specification = json.loads((root / "split.json").read_text())
    require_clean_training_protocol(specification['protocol'])
    if not interaction_graph:
        raise ValueError('clean workbench training requires coupled geometric interactions')
    preflight = root.parent/'preflight'/'summary.json'
    if not preflight.exists() or not json.loads(preflight.read_text()).get('passed'):
        raise ValueError('complete and pass the independent clean-data preflight before training')
    inspection = json.loads(preflight.read_text())
    if inspection['split_sha256'] != hashlib.sha256((root/'split.json').read_bytes()).hexdigest():
        raise ValueError('dataset split changed after preflight')
    for name, checksum in inspection['manifest_sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != checksum:
            raise ValueError('recording manifest changed after preflight')
    output.mkdir(parents=True, exist_ok=False)
    freeze_source(output)
    training = load_split(root, specification["families"]["train"])
    validation = load_split(root, specification["families"]["validation"])
    require_workbench_disjoint(training, validation)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(2)
    model = CoupledWorkbenchDynamics(WorkbenchModelConfig(motion_features=motion_features, interaction_graph=interaction_graph,
                                     protocol=specification["protocol"], contact_integration=True, robot_surface=True,
                                     aligned_history=True, aligned_sequence=True, time_aware_motion=True)).to(device)
    initialization = None
    if warm_start is not None:
        saved = torch.load(warm_start, map_location=device, weights_only=True)
        require_clean_training_protocol(saved['config']['protocol'])
        if set(saved["training_families"]) & set(specification["families"]["validation"] + specification["families"]["test"]):
            raise ValueError("pretraining overlaps held-out sources")
        shared = {k: v for k, v in saved["state_dict"].items() if k.startswith(("system.", "vision."))}
        model.load_state_dict(shared, strict=False)
        initialization = dict(checkpoint=str(warm_start), sha256=hashlib.sha256(warm_start.read_bytes()).hexdigest(),
                              parts=["system", "vision"], pretraining_families=saved["training_families"])
    dataset = WorkbenchWindows(training, motion_features=motion_features)
    sampler = None
    if balanced_motion:
        weights = []
        for e, i in dataset.indices:
            episode = dataset.episodes[e]
            moving = (np.linalg.norm(episode.truth_velocity[i], axis=-1) > .2) & (episode.supervision_mask[i] > .5)
            falling = (moving & (episode.material_labels[i] == 2)[None]).any()
            weights.append(8. if falling else 1.)
        sampler = WeightedRandomSampler(weights, len(dataset), replacement=True)
    batch_size = 16 if interaction_graph else 8
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=sampler is None, sampler=sampler)
    val_loader = DataLoader(WorkbenchWindows(validation, motion_features=motion_features), batch_size=batch_size)
    write_json(output/'configuration.json', dict(config=asdict(model.config), epochs=epochs, seed=seed,
               learning_rate=.0007, weight_decay=1e-4, batch_size=batch_size, training_windows=len(dataset),
               validation_windows=len(val_loader.dataset), balanced_motion=balanced_motion,
               initialization='random from scratch' if warm_start is None else initialization,
               preflight_sha256=hashlib.sha256(preflight.read_bytes()).hexdigest(),
               validation_reduction='global sums and counts per supervised stratum; batch independent',
               model_selection='minimum worst normalized robot/cube/fan P95 at 0.2/0.4 s, global loss breaks ties; no test use'))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0007 if interaction_graph else .001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00005)
    best, best_epoch, history = (float("inf"), float("inf")), 0, []
    for epoch in range(1, epochs+1):
        started = perf_counter()
        model.train()
        losses = []
        gradient_norms = []
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = learning_loss(model(batch), batch)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            gradient_norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)))
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        value, score, metrics = validation_loss(model, val_loader, device, details=True)
        record = dict(epoch=epoch, train=float(np.mean(losses)), validation=value, selection_score=score,
                      endpoint_metrics=metrics, gradient_norm_max=max(gradient_norms),
                      gradient_clipped_fraction=float(np.mean(np.array(gradient_norms)>2.)), seconds=perf_counter()-started)
        history.append(record)
        if (score, value) < best:
            best, best_epoch = (score, value), epoch
            torch.save(dict(config=asdict(model.config), state_dict=model.state_dict(), epoch=epoch, seed=seed,
                            training_families=specification["families"]["train"], validation_families=specification["families"]["validation"],
                            protocol=specification["protocol"], initialization=initialization), output / "best.pt")
        write_json(output / "learning_curve.json", history)
        print(json.dumps(record), flush=True)
        if epoch - best_epoch >= 15:
            break
    write_json(output / "selection.json", dict(best_selection_score=best[0], best_validation=best[1], best_epoch=best_epoch,
               seed=seed, epochs_run=len(history), training_windows=len(loader.dataset), validation_windows=len(val_loader.dataset),
               test_was_used=False, device=device, motion_features=motion_features, balanced_motion=balanced_motion,
               interaction_graph=interaction_graph, initialization=initialization, parameters=sum(p.numel() for p in model.parameters())))
    return model


@torch.inference_mode()
def evaluate(root, checkpoint, output, split="validation", device="cuda"):
    if output.exists():
        raise ValueError("retain previous evaluation; select a fresh output")
    specification = json.loads((root / "split.json").read_text())
    episodes = load_split(root, specification["families"][split])
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if set(specification["families"][split]) & set(saved["training_families"]):
        raise ValueError("evaluation source overlaps training")
    model = CoupledWorkbenchDynamics(WorkbenchModelConfig(**saved["config"])).to(device).eval()
    model.load_state_dict(saved["state_dict"])
    storage = {}
    reports = []
    for episode in episodes:
        loader = DataLoader(WorkbenchWindows([episode], motion_features=model.config.motion_features), batch_size=4)
        offset = 0
        per_episode = {}
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            prediction = model(batch)
            truth_links, _ = model.kinematics(batch["target_joint"][..., :9])
            link_error = (prediction["links"] - truth_links).norm(dim=-1).amax(-1).cpu().numpy()
            horizon_valid = batch.get("target_horizon_valid", torch.ones_like(batch["target_joint"][..., 0])).cpu().numpy() > .5
            points_error = (prediction["points"] - batch["target_points"]).norm(dim=-1).cpu().numpy()
            static_error = (batch["queries"][:, None] - batch["target_points"]).norm(dim=-1).cpu().numpy()
            from .workbench_models import causal_surface_velocity
            causal_velocity = causal_surface_velocity(batch["neighborhoods"])
            times = torch.arange(1,model.config.horizon+1,device=device)*model.config.period_s
            cv_points = batch["queries"][:,None] + causal_velocity[:,None]*(batch["query_age"][:,None,:,None]+times[None,:,None,None])
            cv_error = (cv_points-batch["target_points"]).norm(dim=-1).cpu().numpy()
            flow_error = None
            if model.config.motion_features:
                motion = batch["visual_motion"]
                flow_points = batch["queries"][:,None] + (motion[...,:3]*motion[...,3:4])[:,None]*(batch["query_age"][:,None,:,None]+times[None,:,None,None])
                flow_error = (flow_points-batch["target_points"]).norm(dim=-1).cpu().numpy()
            speed = batch["target_velocity"].norm(dim=-1).cpu().numpy()
            valid = (batch["point_valid"][:, None] * batch["supervision_mask"]).cpu().numpy() > .5
            labels = batch["loss_material"].cpu().numpy()
            family = episode.metadata["family_id"]
            n = len(link_error)
            release = episode.metadata["scene_offline"]["release_at_s"]
            # Retain unmasked aggregate metrics too. This gate intentionally
            # asks about motion already observed, not invisible random release.
            age = batch["query_age"].cpu().numpy()
            observed = episode.times[offset:offset+n, None] - age > release + .08
            categories = dict(all_observed=np.ones_like(valid, dtype=bool),
                              moving_cube=(labels == 1)[:, None] & (speed > .05),
                              observed_fan=(labels == 2)[:, None] & (speed > .2) & observed[:, None],
                              fan_all=(labels == 2)[:, None] & (speed > .2))
            if "target_current_points" in batch:
                initial_error = (prediction["initial_points"] - batch["target_current_points"]).norm(dim=-1).cpu().numpy()
                current_mask = (batch["target_current_mask"] * batch["point_valid"]).cpu().numpy() > .5
                for name, label in (("current_fan", 2), ("current_cube", 1)):
                    selected = current_mask & (labels == label)
                    if label == 2:
                        selected &= observed
                        selected &= batch["target_current_velocity"].norm(dim=-1).cpu().numpy() > .2
                    group = storage.setdefault(name, dict(model=[[]], family=set(), windows=0))
                    if selected.any():
                        group["family"].add(family); group["windows"] += int(selected.any(1).sum())
                        group["model"][0].extend(initial_error[selected].tolist())
            for name, selected in categories.items():
                mask = selected & valid if name != "fan_all" else selected & (batch["point_valid"][:, None].cpu().numpy() > .5)
                mask &= horizon_valid[..., None]
                group = storage.setdefault(name, dict(model=[], static=[], constant_velocity=[], family=set(), windows=0))
                if flow_error is not None:
                    group.setdefault("rgbd_constant_velocity", [[] for _ in range(model.config.horizon)])
                if mask.any():
                    group["family"].add(family)
                    group["windows"] += int(mask.any((1, 2)).sum())
                # Report endpoint by horizon; no mixing static majority into moving metrics.
                for horizon in range(model.config.horizon):
                    while len(group["model"]) <= horizon:
                        group["model"].append([]); group["static"].append([]); group["constant_velocity"].append([])
                    group["model"][horizon].extend(points_error[:, horizon][mask[:, horizon]].tolist())
                    group["static"][horizon].extend(static_error[:, horizon][mask[:, horizon]].tolist())
                    group["constant_velocity"][horizon].extend(cv_error[:, horizon][mask[:, horizon]].tolist())
                    if flow_error is not None:
                        group["rgbd_constant_velocity"][horizon].extend(flow_error[:, horizon][mask[:, horizon]].tolist())
                per_episode.setdefault(name, []).extend(points_error[mask].tolist())
            group = storage.setdefault("robot_links", dict(model=[[] for _ in range(model.config.horizon)], family=set(), windows=0))
            group["family"].add(family); group["windows"] += n
            for horizon in range(model.config.horizon):
                group["model"][horizon].extend(link_error[:, horizon][horizon_valid[:, horizon]].tolist())
            offset += n
        reports.append(dict(family=family, variant=episode.metadata["config"]["variant"],
                            errors={k: dict(mean_m=float(np.mean(v)), p95_m=float(np.percentile(v,95)), samples=len(v)) for k,v in per_episode.items() if v}))
    def statistics(values):
        return [dict(n=len(v), mean_m=float(np.mean(v)), median_m=float(np.median(v)), p95_m=float(np.percentile(v,95))) if v else None for v in values]
    metrics = {name: dict(model=statistics(g["model"]), static=statistics(g["static"]) if "static" in g else None,
                         constant_velocity=statistics(g["constant_velocity"]) if "constant_velocity" in g else None,
                         rgbd_constant_velocity=statistics(g["rgbd_constant_velocity"]) if "rgbd_constant_velocity" in g else None,
                         families=sorted(g["family"]), windows=g["windows"]) for name,g in storage.items()}
    gate = specification["promotion_gate"]
    failures = []
    for name, threshold in (("robot_links",gate["robot_link_p95_m"]),("moving_cube",gate["moving_cube_p95_m"]),("observed_fan",gate["observed_fan_p95_m"])):
        group = metrics[name]
        if len(group["families"]) < gate["minimum_motion_families_per_category"]:
            failures.append(f"{name}: insufficient independent families")
        for h in (3,7):
            if group["model"][h] is None or group["model"][h]["p95_m"] > threshold:
                failures.append(f"{name}: {(.05*(h+1)):.2f}s p95 exceeds {threshold}m or lacks samples")
    if metrics["observed_fan"]["windows"] < gate["minimum_observed_fan_windows"]:
        failures.append("too few observed falling windows")
    report = dict(split=split, protocol=specification["protocol"], checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  metrics=metrics, per_episode=reports, promotion=dict(passed=not failures, failures=failures, criteria=gate),
                  interpretation="physical prediction evaluation only; no controller gating, policy feedback or safety success claim")
    write_json(output, report)
    print(json.dumps(dict(split=split, promotion=report["promotion"], endpoint={k:v["model"][-1] for k,v in metrics.items()})), flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect","train","evaluate"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--epochs",type=int,default=60)
    parser.add_argument("--seed",type=int,default=19)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--split",choices=["validation","test"],default="validation")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--reuse",type=Path)
    parser.add_argument("--motion-features",action="store_true")
    parser.add_argument("--balanced-motion",action="store_true")
    parser.add_argument("--interaction-graph",action="store_true")
    parser.add_argument("--warm-start",type=Path)
    args=parser.parse_args()
    if args.command=="collect":
        collect(args.data, list(range(9100,9120)), args.workers, args.reuse)
    elif args.command=="train":
        fit(args.data,args.output,args.epochs,args.seed,args.device,args.motion_features,args.balanced_motion,args.interaction_graph,args.warm_start)
    else:
        evaluate(args.data,args.checkpoint,args.output,args.split,args.device)


if __name__=="__main__":
    main()
