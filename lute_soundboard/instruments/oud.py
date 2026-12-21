"""Oud soundboard constructions."""
from __future__ import annotations

from ..base import LuteSoundboard
from ..lower_arcs import (
    SideCircleTangentScaled,
    SimpleBlend,
    SimpleBlendDynamic,
    SimpleBlendScaled,
    StepCircleBuilder,
)
from ..neck_profiles import NeckDoubleGolden, NeckQuartered
from ..soundholes import (
    NoSmallSoundholes,
    SmallSoundholesTurkish,
    SoundholeAtNeckBridgeMidpoint,
    SoundholeFixedFraction,
    SoundholeOneThird,
)
from ..top_arcs import TopArcType2


class VesicaPiscesOud(LuteSoundboard):
    """ Not a true Vesica Pisces construction, only form bottom is 2 units away from center """
    top_arc = TopArcType2()
    neck_profile = NeckDoubleGolden()
    soundhole_sizing = SoundholeFixedFraction(fraction=0.5)
    small_soundhole_strategy = SmallSoundholesTurkish()
    lower_arc_builder = SimpleBlend()
    unit_mm = 366 / 4

    def _make_spine_points(self) -> None:
        self.form_bottom = self.geo.translate_x(self.form_center, 2 * self.unit)
        self.bridge = self.geo.translate_x(self.form_center, self.unit)
        self._soundhole_center = self.top_3.midpoint(self.top_4)


class IkwanAlSafaOud(LuteSoundboard):
    top_arc = TopArcType2()
    neck_profile = NeckQuartered()
    soundhole_placement = SoundholeAtNeckBridgeMidpoint()
    soundhole_sizing = SoundholeFixedFraction(fraction=0.5)
    lower_arc_builder = SimpleBlendScaled(scale=2.0)

    def _make_spine_points(self) -> None:
        self.bridge = self.geo.translate_x(self.form_center, 3 * self.unit / 4)
        self.form_bottom = self.geo.translate_x(self.form_center, 2 * self.unit)


class HannaNahatOud(LuteSoundboard):
    top_arc = TopArcType2()
    neck_profile = NeckQuartered()
    soundhole_placement = SoundholeAtNeckBridgeMidpoint()
    soundhole_sizing = SoundholeFixedFraction(fraction=0.75)
    small_soundhole_strategy = NoSmallSoundholes()
    lower_arc_builder = SideCircleTangentScaled(tangent_scale=3.0, blend_scale=1.25)
    unit_mm = 365 / 4

    def _make_spine_points(self) -> None:
        # In jdowning's “1921 Hanna Nahat Geometry” (Mike's Oud Forums, post
        # 77911), X–B measures 3/4 unit and B–F one unit. B is the front
        # edge of the bridge. These proportions were fitted to a photograph.
        self.bridge = self.geo.translate_x(self.form_center, 3 * self.unit / 4)
        self.form_bottom = self.geo.translate_x(self.bridge, self.unit)


class TurkishOud2(LuteSoundboard):
    top_arc = TopArcType2()
    neck_profile = NeckQuartered()
    soundhole_sizing = SoundholeFixedFraction(fraction=0.5)
    small_soundhole_strategy = SmallSoundholesTurkish()
    lower_arc_builder = SimpleBlend()
    unit_mm = 366 / 4

    def _make_spine_points(self) -> None:
        soundhole_center = self.geo.golden_ratio_divider(self.top_4, self.top_3)
        self._soundhole_center = soundhole_center
        self.vertical_unit = self.point_neck_joint.distance(soundhole_center)
        self.bridge = self.geo.translate_x(soundhole_center, self.vertical_unit)
        self.form_bottom = self.geo.translate_x(self.bridge, self.vertical_unit / 2)


class TurkishOud2_1(TurkishOud2):
    lower_arc_builder = SimpleBlendDynamic(
        lambda lute: lute.small_soundhole_centers[0].distance(lute.soundhole_center)
        if getattr(lute, "small_soundhole_centers", [])
        else lute.unit,
    )


class TurkishOud2_2(TurkishOud2):
    lower_arc_builder = SideCircleTangentScaled(tangent_scale=2.0, blend_scale=1.0)


class TurkishOud2_3(TurkishOud2):
    lower_arc_builder = StepCircleBuilder(step_scale=0.25, blend_scale=1.0)


class TurkishOud(LuteSoundboard):
    top_arc = TopArcType2()
    neck_profile = NeckQuartered()
    soundhole_sizing = SoundholeFixedFraction(fraction=0.5)
    small_soundhole_strategy = NoSmallSoundholes()
    lower_arc_builder = SimpleBlend()
    unit_mm = 366 / 4

    def _make_spine_points(self) -> None:
        """ Some sources state that the width of the Turkish oud
        soundboard (4 regular unit) should be 3/4th of the segment from
        neck-joint to form-bottom which is then divided into 5 and
        placing the bridge at 1 unit and the soundhole at 3 units (half-way)

        So, 4 regular units equals 3 /4 (5 vertical units), which means
        1 vertical unit is equal to 16/15 regular unit
        """
        self.vertical_unit = 16 * self.unit / 15
        soundhole_center = self.geo.translate_x(self.point_neck_joint, 2 * self.vertical_unit)
        self._soundhole_center = soundhole_center
        self.bridge = self.geo.translate_x(soundhole_center, 2 * self.vertical_unit)
        self.form_bottom = self.geo.translate_x(self.bridge, self.vertical_unit)


class TurkishOudSingleMiddleArc(TurkishOud):
    small_soundhole_strategy = SmallSoundholesTurkish()
    lower_arc_builder = SimpleBlendDynamic(
        lambda lute: 0.75
        * lute.small_soundhole_centers[0].distance(lute.small_soundhole_centers[1])
        if len(getattr(lute, "small_soundhole_centers", [])) >= 2
        else lute.unit,
    )


class TurkishOudDoubleMiddleArcs(TurkishOud):
    small_soundhole_strategy = SmallSoundholesTurkish()
    lower_arc_builder = SideCircleTangentScaled(tangent_scale=3.0, blend_scale=1.5)


class TurkishOudComplexLowerBout(TurkishOud):
    small_soundhole_strategy = SmallSoundholesTurkish()
    lower_arc_builder = StepCircleBuilder(step_scale=0.25, blend_scale=1.0)


class TurkishOudSoundholeThird(TurkishOud):
    small_soundhole_strategy = SmallSoundholesTurkish()
    soundhole_sizing = SoundholeOneThird()
    lower_arc_builder = SimpleBlendDynamic(
        lambda lute: 0.75
        * lute.small_soundhole_centers[0].distance(lute.small_soundhole_centers[1])
        if len(getattr(lute, "small_soundhole_centers", [])) >= 2
        else lute.unit,
    )
