"""Shared soundboard construction sequence and measurements."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple

from utils.geo_dsl import GeoDSL

from .lower_arcs import LowerArcBuilder, SimpleBlend
from .neck_profiles import NeckProfile, NeckThroughTop2
from .soundholes import (
    NoSmallSoundholes,
    SmallSoundholeStrategy,
    SoundholeAtNeckBridgeMidpoint,
    SoundholeFixedFraction,
    SoundholePlacement,
    SoundholeSizing,
)
from .top_arcs import TopArc, TopArcType3


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


@dataclass
class SoundboardMeasurement:
    label: str
    value: float
    unit_in_mm: float

    @property
    def value_in_mm(self) -> float:
        return self.value * self.unit_in_mm


# ---------------------------------------------------------------------------
# Core soundboard base class
# ---------------------------------------------------------------------------


class LuteSoundboard(ABC):
    top_arc: TopArc
    neck_profile: NeckProfile
    soundhole_placement: SoundholePlacement
    soundhole_sizing: SoundholeSizing
    small_soundhole_strategy: SmallSoundholeStrategy
    lower_arc_builder: LowerArcBuilder

    def __init__(self, geo: GeoDSL | None = None, display_size: int = 100):
        self.geo = geo if geo is not None else GeoDSL(display_size)
        self.unit = self.geo.display_size
        self.top_arc = self.top_arc if hasattr(self, "top_arc") else TopArcType3()
        self.neck_profile = getattr(self, "neck_profile", NeckThroughTop2())
        self.soundhole_placement = getattr(self, "soundhole_placement", SoundholeAtNeckBridgeMidpoint())
        self.soundhole_sizing = getattr(self, "soundhole_sizing", SoundholeFixedFraction(0.5))
        self.small_soundhole_strategy = getattr(self, "small_soundhole_strategy", NoSmallSoundholes())
        self.lower_arc_builder = getattr(self, "lower_arc_builder", SimpleBlend())
        self._build_geometry()

    # --- high level pipeline -------------------------------------------------

    def _build_geometry(self) -> None:
        self.__base_construction()

        self.neck_profile.make_neck_joint(self)
        self._make_spine_points()
        self._make_bottom_arc_circle()
        self.__configure_soundhole()
        self.lower_arc_builder.build(self)
        self.__finalise_arcs()

    # --- base construction ---------------------------------------------------

    def __base_construction(self) -> None:
        self.form_center = self.geo.point(self.geo.display_size * 5.5, self.geo.display_size * 3)
        self.A = self.geo.point(self.form_center.x - self.unit, self.form_center.y - self.unit)
        self.B = self.geo.point(self.A.x + self.unit, self.A.y)
        self.waist_2 = self.geo.translate_y(self.form_center, -self.unit)
        self.form_side = self.geo.translate_y(self.form_center, -2 * self.unit)
        self.top_arc.configure(self)
        self.centerline = self.geo.line(self.top_arc_center, self.form_side)
        self.spine = self.centerline.perpendicular_line(self.form_center)
        intersections = self.top_arc_circle.intersection(self.spine)
        self.form_top = self.geo.pick_west_point(*intersections)

        self.__make_top_points()

    @abstractmethod
    def _make_spine_points(self) -> None:
        """Populate form_bottom, bridge, and any additional geometry helpers."""

    def __make_top_points(self) -> None:
        self.top_2, self.top_3, self.top_4 = self.geo.divide_distance(self.form_top, self.form_center, 4)

    def _make_bottom_arc_circle(self) -> None:
        self.bottom_arc_circle = self.geo.circle_by_center_and_point(self.form_top, self.form_bottom)

    def __configure_soundhole(self) -> None:
        center = self.soundhole_center()
        radius = self.soundhole_radius()
        if center is not None and radius is not None:
            self.soundhole_center = center
            self.soundhole_radius = radius
            self.soundhole_circle = self.geo.circle_by_center_and_radius(center, radius)
            self.small_soundhole_circles = list(self.small_soundhole_strategy.build(self))
            self.small_soundhole_centers = [circle.center for circle in self.small_soundhole_circles]
        else:
            self.soundhole_center = None
            self.soundhole_radius = None
            self.soundhole_circle = None
            self.small_soundhole_circles = []
            self.small_soundhole_centers = []

    def soundhole_center(self):
        if hasattr(self, "_soundhole_center"):
            return self._soundhole_center
        try:
            self._soundhole_center = self.soundhole_placement.center(self)
        except AttributeError:
            self._soundhole_center = None
        return self._soundhole_center

    def soundhole_radius(self):
        if hasattr(self, "_soundhole_radius"):
            return self._soundhole_radius
        try:
            self._soundhole_radius = self.soundhole_sizing.radius(self)
        except AttributeError:
            self._soundhole_radius = None
        return self._soundhole_radius

    def __finalise_arcs(self) -> None:
        self.final_arcs = [self.geo.arc_by_center_and_two_points(*params) for params in self.arc_params]
        self.final_reflected_arcs = [self.geo.reflect(arc, self.spine) for arc in self.final_arcs]

    # --- measurement helpers -------------------------------------------------

    def measurement_pairs(self) -> List[Tuple[str, float]]:
        return [
            ("Unit", self.unit),
            ("Form Width", self.__form_width()),
            ("Form Length", self.form_bottom.distance(self.form_top)),
            ("Neck to Bottom", self.form_bottom.distance(self.point_neck_joint)),
            ("Neck to Bridge", self.point_neck_joint.distance(self.bridge)),
            ("Neck to Form Center", self.point_neck_joint.distance(self.form_center)),
            ("(1/3-Neck) Scale", (3 / 2) * self.point_neck_joint.distance(self.bridge)),
            ("(1/3-Neck) Neck length", (1 / 2) * self.point_neck_joint.distance(self.bridge)),
            ("(Half-Neck) Scale", 2 * self.point_neck_joint.distance(self.bridge)),
            ("(Half-Neck) Neck", self.point_neck_joint.distance(self.bridge)),
            ("Neck-joint width", self.__form_width_at_point(self.point_neck_joint)),
        ]

    def __form_width_at_point(self, point) -> float:
        # Only measuring towards top_arc_circle, not generalized with all arcs
        perpendicular_line = self.spine.perpendicular_line(point)
        intersection = self.geo.pick_point_closest_to(
            self.spine,
            self.top_arc_circle.intersection(perpendicular_line),
        )
        return 2 * point.distance(intersection)

    def __form_width(self) -> float:
        # Loops through intersection points of the arcs and finds the most distance
        return max(2 * arc[1].distance(self.spine) for arc in self.arc_params)

    def measurements(self) -> List[SoundboardMeasurement]:
        unit_mm = self.unit_in_mm()
        return [
            SoundboardMeasurement(label, value, unit_mm / self.unit)
            for label, value in self.measurement_pairs()
        ]

    def unit_in_mm(self) -> float:
        return getattr(self, "unit_mm", 100.0)
