"""Independent surface checks and clean-protocol training guards."""

import json
import os
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from predictive_guard.workbench_data import CLEAN_INTERACTION_PROTOCOL, INTERACTION_PROTOCOL, require_clean_training_protocol
from predictive_guard.workbench_training_audit import box_surface_distance
from predictive_guard.workbench_learning import fit


class SupervisionTests(unittest.TestCase):
    def test_surface_check_rejects_fictitious_material_point(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="shape"><geom type="box" size=".14 .02 .012" group="1"/></body></worldbody></mujoco>')
        points = np.array([[.14, 0, 0], [0, .02, 0], [.7, 0, 0]])
        distances = box_surface_distance(model, model.body('shape').id, points)
        np.testing.assert_allclose(distances[:2], 0, atol=1e-12)
        self.assertGreater(distances[2], .5)

    def test_known_contaminated_protocol_cannot_start_new_training(self):
        with self.assertRaisesRegex(ValueError, 'MSAA'):
            require_clean_training_protocol(INTERACTION_PROTOCOL)
        require_clean_training_protocol(CLEAN_INTERACTION_PROTOCOL)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'split.json').write_text(json.dumps(dict(protocol=INTERACTION_PROTOCOL)))
            for output, operation in ((root/'fit', lambda: fit(root, root/'fit', 1, 19, 'cpu')),):
                with self.assertRaisesRegex(ValueError, 'MSAA'):
                    operation()
                self.assertFalse(output.exists())

    @unittest.skipUnless(os.environ.get('WORKBENCH_CLEAN_RECORDING'), 'requires explicit fresh v5 pilot')
    def test_clean_pilot_has_correct_material_labels_and_identical_physics(self):
        directory = Path(os.environ['WORKBENCH_CLEAN_RECORDING'])
        report = json.loads((directory.parent/'audit'/'summary.json').read_text())
        self.assertEqual(report['independent_render']['counts']['material_disagreements'], 0)
        self.assertGreater(report['independent_render']['counts']['points'], 6000)
        for name in ('fan', 'cube'):
            self.assertEqual(report['counts'][f'{name}_off_surface_above_1cm'], 0)
            self.assertLess(report['metrics'][f'{name}_independent_surface_distance_m']['maximum'], .001)
            self.assertLess(report['metrics'][f'{name}_velocity_from_saved_generalized_state_error_mps']['maximum'], 1e-5)
        original = Path(os.environ['WORKBENCH_OLD_RECORDING'])
        with np.load(directory/'offline_truth.npz') as clean, np.load(original/'offline_truth.npz') as old:
            for key in ('joints', 'times', 'body_positions', 'body_rotations', 'controls', 'issued_chunks'):
                np.testing.assert_array_equal(clean[key], old[key])


if __name__ == '__main__':
    unittest.main()
