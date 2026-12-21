"""Balta and Cura saz constructions."""
from __future__ import annotations

from ..base import LuteSoundboard
from ..lower_arcs import SimpleBlendScaled
from ..neck_profiles import NeckThroughTop2
from ..soundholes import SoundholeNone, SoundholeNonePlacement
from ..top_arcs import TopArcType10, TopArcType2


class BaltaSaz(LuteSoundboard):
    top_arc = TopArcType10()
    neck_profile = NeckThroughTop2()
    soundhole_placement = SoundholeNonePlacement()
    soundhole_sizing = SoundholeNone()
    lower_arc_builder = SimpleBlendScaled(scale=1.5)
    unit_mm = 200 / 4

    def _make_spine_points(self) -> None:
        self.bridge = self.geo.translate_x(self.form_center, self.unit)
        self.form_bottom = self.geo.reflect(self.form_center, self.bridge)


class CuraSaz(LuteSoundboard):
    top_arc = TopArcType2()
    neck_profile = NeckThroughTop2()
    soundhole_placement = SoundholeNonePlacement()
    soundhole_sizing = SoundholeNone()
    lower_arc_builder = SimpleBlendScaled(scale=1.5)
    unit_mm = 150 / 4

    def _make_spine_points(self) -> None:
        _, second_trisection = self.geo.divide_distance(self.form_top, self.form_center, 3)
        self.form_bottom = self.geo.reflect(second_trisection, self.form_center)
        self.vertical_unit = self.point_neck_joint.distance(self.form_bottom) / 5
        self.bridge = self.geo.translate_x(self.form_bottom, -self.vertical_unit)
