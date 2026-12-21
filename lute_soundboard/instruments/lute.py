"""European lute soundboard constructions."""
from __future__ import annotations

from typing import List, Tuple

from ..base import LuteSoundboard
from ..lower_arcs import SimpleBlendDynamic, SimpleBlendScaled
from ..neck_profiles import NeckManual
from ..soundholes import SmallSoundholesBrussels0164, SoundholeFixedFraction
from ..top_arcs import TopArcType1, TopArcType3


class Brussels0164(LuteSoundboard):
    top_arc = TopArcType1()
    neck_profile = NeckManual()
    small_soundhole_strategy = SmallSoundholesBrussels0164()
    lower_arc_builder = SimpleBlendDynamic(
        lambda lute: lute.soundhole_center.distance(lute.form_center)
        if getattr(lute, "soundhole_center", None) is not None
        else lute.unit,
    )

    def _make_spine_points(self) -> None:
        # In the half-sized vesica, top_3 is the upper intersection. Its
        # reflection through the form center gives the lower intersection.
        self.form_bottom = self.geo.reflect(self.top_3, self.form_center)
        self.bridge = self.geo.translate_x(self.form_bottom, -self.unit)

        first_trisection, _ = self.geo.divide_distance(self.top_3, self.form_center, 3)
        self._soundhole_center = first_trisection
        self._soundhole_radius = self.top_3.distance(self._soundhole_center)

        # The soundhole center bisects the interval from the bridge to the neck joint.
        self.point_neck_joint = self.geo.reflect(self.bridge, self._soundhole_center)

    def measurement_pairs(self) -> List[Tuple[str, float]]:
        pairs = super().measurement_pairs()
        if self.soundhole_radius:
            pairs.append(("Soundhole radius", self.soundhole_radius))
        return pairs


class Brussels0404(LuteSoundboard):
    top_arc = TopArcType3()
    neck_profile = NeckManual()
    soundhole_sizing = SoundholeFixedFraction(fraction=0.5)
    lower_arc_builder = SimpleBlendScaled(scale=2.0)

    def _make_spine_points(self) -> None:
        # In “Brussels #0404 Geometry” (jdowning, post 78824), R3 spans
        # half the board width. By symmetry, either vesica circle gives the
        # same two intersections with the spine, so one circle suffices here.
        half_vesica = self.geo.circle_by_center_and_radius(self.waist_2, 2 * self.unit)
        intersections = self.spine.intersection(half_vesica)
        self._vesica_piscis_intersections = intersections
        self.form_bottom = self.geo.pick_point_furthest_from(self.form_top, intersections)
        self.bridge = self.geo.translate_x(self.form_bottom, -self.unit)
        self._soundhole_center = self.geo.pick_point_closest_to(self.form_top, intersections)
        self.point_neck_joint = self.geo.reflect(self.bridge, self._soundhole_center)
