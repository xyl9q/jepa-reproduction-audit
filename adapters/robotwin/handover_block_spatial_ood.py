"""Preregistered spatial-edge evaluation for RoboTwin handover_block."""

import numpy as np
import sapien.core as sapien

from .handover_block import handover_block
from .utils import create_box


def _edge_positions() -> tuple[tuple[float, float], ...]:
    """Sixteen points on the inset boundary of the public task's reset box."""
    xs = np.linspace(-0.245, -0.055, 5)
    ys = np.linspace(0.005, 0.245, 5)
    return tuple(
        (float(x), float(y))
        for row, y in enumerate(ys)
        for column, x in enumerate(xs)
        if row in (0, 4) or column in (0, 4)
    )


class handover_block_spatial_ood(handover_block):
    """Same task and success check, with a fixed spatial-edge reset grid."""

    EVALUATION_POSITIONS = _edge_positions()

    def load_actors(self):
        x, y = self.EVALUATION_POSITIONS[self.ep_num % len(self.EVALUATION_POSITIONS)]
        self.box = create_box(
            scene=self,
            pose=sapien.Pose([x, y, 0.842], [0.981, 0, 0, 0.195]),
            half_size=(0.03, 0.03, 0.1),
            color=(1, 0, 0),
            name="box",
            boxtype="long",
        )
        # Back-projected from the fixed goal episode's initial head-camera
        # image onto the public target plane (z=0.746 m).
        self.target_box = create_box(
            scene=self,
            pose=sapien.Pose([0.2438, 0.1625, 0.741]),
            half_size=(0.05, 0.05, 0.005),
            color=(0, 0, 1),
            name="target_box",
            is_static=True,
        )
        self.add_prohibit_area(self.box, padding=0.1)
        self.add_prohibit_area(self.target_box, padding=0.1)
        self.block_middle_pose = [0, 0.0, 0.9, 0, 1, 0, 0]
