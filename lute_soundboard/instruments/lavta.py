"""Lavta soundboard constructions."""
from __future__ import annotations

from typing import List, Tuple

from ..base import LuteSoundboard
from ..lower_arcs import SimpleBlendDynamic, SimpleBlendScaled, StepCircleBuilder, VerticalUnitBlend
from ..neck_profiles import NeckThroughTop2
from ..soundholes import (
    NoSmallSoundholes,
    SoundholeAtNeckBridgeMidpoint,
    SoundholeGoldenRatio,
    SoundholeOneThird,
)
from ..top_arcs import TopArcType1, TopArcType2, TopArcType3, TopArcType4


class IstanbulLavta(LuteSoundboard):
    top_arc = TopArcType2()
    neck_profile = NeckThroughTop2()
    soundhole_placement = SoundholeAtNeckBridgeMidpoint()
    soundhole_sizing = SoundholeOneThird()
    lower_arc_builder = StepCircleBuilder(step_scale=0.5, blend_scale=1.25)
    unit_mm = 300 / 4

    def _make_spine_points(self) -> None:
        self.form_bottom = self.geo.translate_x(self.form_top, 6 * self.unit)
        self.vertical_unit = self.point_neck_joint.distance(self.form_bottom) / 4
        self.bridge = self.geo.translate_x(self.form_bottom, -self.vertical_unit)

    def measurement_pairs(self) -> List[Tuple[str, float]]:
        pairs = super().measurement_pairs()
        if self.soundhole_radius:
            pairs.append(("Soundhole radius", self.soundhole_radius))
        return pairs


class HochLavta(LuteSoundboard):
    top_arc = TopArcType1()
    neck_profile = NeckThroughTop2()
    lower_arc_builder = SimpleBlendDynamic(
        lambda lute: lute.soundhole_center.distance(lute.waist_2)
        if getattr(lute, "soundhole_center", None) is not None
        else lute.unit,
    )

    def _make_spine_points(self) -> None:
        # Shortcut to a half-sized vesica pisces (2 * unit arc type 1 -> 1 * unit)
        # top_3 falls onto the upper intersection
        self.form_bottom = self.geo.reflect(self.top_3, self.form_center)
        self.bridge = self.geo.reflect(self.top_4, self.form_center)

        top_4_to_center_midpoint = self.top_4.midpoint(self.form_center)
        self._soundhole_center = self.top_3.midpoint(top_4_to_center_midpoint)
        self._soundhole_radius = self._soundhole_center.distance(self.top_3)


class LavtaSmallThreeCourse(LuteSoundboard):
    top_arc = TopArcType1()
    neck_profile = NeckThroughTop2()
    soundhole_placement = SoundholeAtNeckBridgeMidpoint()
    soundhole_sizing = SoundholeOneThird()
    lower_arc_builder = SimpleBlendScaled(scale=1.0)

    def _make_spine_points(self) -> None:
        # Shortcut to a half-sized vesica pisces (2 * unit arc type 1 -> 1 * unit)
        # top_3 falls onto the upper intersection
        self.form_bottom = self.geo.reflect(self.top_3, self.form_center)
        self.bridge = self.geo.reflect(self.top_4, self.form_center)


class ManolLavta(LuteSoundboard):
    top_arc = TopArcType4()
    neck_profile = NeckThroughTop2()
    soundhole_placement = SoundholeAtNeckBridgeMidpoint()
    soundhole_sizing = SoundholeOneThird()
    small_soundhole_strategy = NoSmallSoundholes()
    lower_arc_builder = VerticalUnitBlend()
    unit_mm = 285 / 4

    def _make_spine_points(self) -> None:
        _, second_trisection = self.geo.divide_distance(self.form_top, self.form_center, 3)
        self.form_bottom = self.geo.reflect(second_trisection, self.form_center)
        self.vertical_unit = self.point_neck_joint.distance(self.form_bottom) / 5
        self.bridge = self.geo.translate_x(self.form_bottom, -self.vertical_unit)

    def _make_bottom_arc_circle(self) -> None:
        bottom_arc_center = self.geo.translate_x(self.form_top, -2 * self.unit)
        self.bottom_arc_circle = self.geo.circle_by_center_and_point(bottom_arc_center, self.form_bottom)

    def measurement_pairs(self) -> List[Tuple[str, float]]:
        pairs = super().measurement_pairs()
        if self.soundhole_radius:
            pairs.append(("Soundhole radius", self.soundhole_radius))
        pairs.append(("Vertical Unit", getattr(self, "vertical_unit", 0.0)))
        return pairs


class ManolLavta_Type3(ManolLavta):
    top_arc = TopArcType3()


class ManolLavta_Athens(ManolLavta):
    soundhole_sizing = SoundholeGoldenRatio()
