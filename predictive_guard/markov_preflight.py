"""Full raw-sensor provenance gate for asynchronous-camera model training."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .workbench_learning import write_json
from .workbench_readiness import audit_recording


def audit_dataset(root,output):
    output.mkdir(parents=True,exist_ok=False)
    specification = json.loads((root/'split.json').read_text())
    groups = [set(families) for families in specification['families'].values()]
    if any(group & previous for index,group in enumerate(groups) for previous in groups[:index]):
        raise ValueError('source family overlap')
    reports = []
    for split in ('train','validation'):
        for family in specification['families'][split]:
            paths = sorted(root.glob(f'{family}_*/manifest.json'))
            if len(paths)!=2:
                raise ValueError('incomplete asynchronous-camera family')
            for path in paths:
                directory = path.parent
                manifest = json.loads(path.read_text())['sha256']
                for name,checksum in manifest.items():
                    if checksum!=hashlib.sha256((directory/name).read_bytes()).hexdigest():
                        raise ValueError('source changed after independent audit')
                audit = json.loads((directory/'supervision_audit.json').read_text())
                if audit['independent_render']['counts']['material_disagreements']:
                    raise ValueError('visual label mismatch')
                for name in ('all_rendered_current_label_error_m','all_rendered_future_label_error_m'):
                    metric = audit['independent_render']['metrics'][name]
                    if metric is not None and metric['maximum']>1e-5:
                        raise ValueError('independent replay disagrees with geometric supervision')
                for category in ('cube','fan'):
                    if audit['counts'][f'{category}_off_surface_above_1cm']:
                        raise ValueError('off-surface labels')
                    velocities = audit['metrics'][f'{category}_velocity_from_saved_generalized_state_error_mps']
                    if velocities is not None and velocities['maximum']>1e-5:
                        raise ValueError('incorrect instantaneous velocity')
                report = audit_recording(directory)
                report.update(split=split,recording=directory.name)
                with np.load(directory/'offline_truth.npz',allow_pickle=False) as truth, np.load(directory/'sensors.npz',allow_pickle=False) as sensors:
                    if len(truth['camera_qpos'])!=len(sensors['camera_times']):
                        raise ValueError('asynchronous camera replay state missing')
                    if np.any(np.diff(sensors['camera_times'][:,0])<.015):
                        raise ValueError('invalid independent camera acquisition clock')
                    if not np.allclose(sensors['camera_times'][:,1]-sensors['camera_times'][:,0],.008,atol=1e-7):
                        raise ValueError('camera delivery latency mismatch')
                reports.append(report)
                print(json.dumps(dict(preflight_recording=directory.name,checked=len(reports))),flush=True)
    summary = dict(passed=True,recordings=len(reports),split_sha256=hashlib.sha256((root/'split.json').read_bytes()).hexdigest(),
        checks=sum(report['check_instances'] for report in reports),records=reports,test_files_used=False,
        scope='independent sensor provenance, action/time alignment, categorical and instantaneous velocity labels; not model accuracy')
    write_json(output/'summary.json',summary)
    return summary
