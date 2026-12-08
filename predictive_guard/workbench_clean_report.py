"""Report the cleaned-data run without comparing against contaminated labels."""
import argparse
import json
from pathlib import Path

import numpy as np


def report(root):
    output=root/'report'
    output.mkdir(exist_ok=False)
    validation=json.loads((root/'validation.json').read_text())
    selection=json.loads((root/'train_seed19'/'selection.json').read_text())
    configuration=json.loads((root/'train_seed19'/'configuration.json').read_text())
    preflight=json.loads((root/'preflight'/'summary.json').read_text())
    latency=json.loads((root/'latency.json').read_text())
    collection=json.loads((root/'dataset'/'collection_complete.json').read_text())
    summary=dict(protocol=validation['protocol'],dataset=dict(episodes=collection['episodes'],windows=collection['windows'],
        families=preflight['families'],checked_camera_queries=preflight['checked_camera_queries'],
        independent_rerender_point_steps=preflight['checked_future_points']),selection=selection,
        model_config=configuration['config'],parameters=preflight['initial_parameters'],validation=validation['metrics'],
        promotion=validation['promotion'],latency=latency['measurements'],test_predictions_used=False,
        limitation='one training seed; correlated windows; geometric forecasting only; old contaminated-label scores are not a baseline')
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for axis,category,title,limit in zip(axes,('robot_links','moving_cube','observed_fan'),
            ('Robot link origins','Pushed surface','Observed falling surface'),(2,4,8)):
        group=validation['metrics'][category]
        rows=group['model']
        times=np.arange(1,len(rows)+1)*.05
        axis.plot(times,[row['p95_m']*100 if row else np.nan for row in rows],marker='o',label='P95')
        axis.plot(times,[row['mean_m']*100 if row else np.nan for row in rows],marker='.',label='Mean')
        axis.axhline(limit,color='gray',linestyle='--',label='Development limit')
        axis.set_title(title)
        axis.set_xlabel('Forecast horizon (s)')
        axis.set_ylabel('Position error (cm)')
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
        axis.text(.03,.97,f"Families: {len(group['families'])}; endpoint points: {rows[-1]['n'] if rows[-1] else 0}",
            transform=axis.transAxes,va='top',fontsize=7)
    fig.suptitle('Clean v5 validation: coupled interval and endpoint dynamics')
    fig.tight_layout()
    fig.savefig(output/'validation_geometry.png',dpi=180)
    fig.savefig(output/'validation_geometry.svg')
    plt.close(fig)
    print(json.dumps(dict(selection=selection,promotion=validation['promotion'],
        endpoints={category:validation['metrics'][category]['model'][-1] for category in ('robot_links','moving_cube','observed_fan')}),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    report(parser.parse_args().root)
