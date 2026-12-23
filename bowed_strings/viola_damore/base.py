"""Shared geometric construction for violas d’amore."""

from abc import ABC
from math import isfinite, sqrt

from ..geometry import Circle, Construction, side_centre, tip_circle
from .choices import UpperLowerBoutWidthRatio


class ViolaDAmoreBase(ABC):
    """Build a symmetric viol-form body from its shared proportional layout.

    Subclasses or composed choice objects supply the waist and return dimensions.
    Dimensions are ratios of the lower module M and upper module m.
    """

    waist_station = None
    waist_width = None
    waist_radius = None
    return_radii = None
    lower_bout = None
    upper_bout = None
    neck_shoulder = None
    corner_stations = None
    upper_lower_bout_width_ratio = UpperLowerBoutWidthRatio()

    def __init__(self, length=1, upper_unit_ratio=4 / 5, **choices):
        if not isfinite(length) or length <= 0:
            raise ValueError("Body length must be positive and finite")
        if not isfinite(upper_unit_ratio) or upper_unit_ratio <= 0:
            raise ValueError("Upper-unit ratio must be positive and finite")
        self.length = length
        self.BD = length
        self.M = length / 4
        self.m = self.M * upper_unit_ratio
        self.major, self.minor = self.M, self.m
        self.upper_unit_ratio = upper_unit_ratio
        for name in ("waist_station", "waist_width", "waist_radius", "return_radii",
                     "lower_bout", "upper_bout", "neck_shoulder", "corner_stations"):
            if choices.get(name) is not None:
                setattr(self, name, choices[name])
            elif getattr(type(self), name, None) is not None:
                setattr(self, name, getattr(type(self), name))
            else:
                raise TypeError(f"Missing class strategy or choice for {name}")

    def _construct_outline(self, waist_station, waist_width, waist_radius, return_radii):
        length, major, minor = self.length, self.major, self.minor
        origin = Circle(length / 2 * 1j, length / 2)
        lower_values = self.lower_bout.resolve(self)
        lower = side_centre(origin, lower_values.full_width / 2, lower_values.radius, True)
        upper_values = self.upper_bout.resolve(self)
        self.upper_station = upper_values.station
        upper_half_width = self.upper_lower_bout_width_ratio.upper_half_width(
            lower_values.full_width
        )
        upper = Circle(upper_half_width - upper_values.radius
                       + upper_values.station * 1j, upper_values.radius)

        waist_y = waist_station.resolve(self)
        waist_half = waist_width.resolve(self) / 2
        waist_r = waist_radius.resolve(self)
        if waist_r <= 0 or waist_half <= 0:
            raise ValueError("Waist dimensions must be positive")
        waist = Circle(waist_half + waist_r + waist_y * 1j, waist_r)

        neck_values = self.neck_shoulder.resolve(self)
        neck = neck_values.neck_half_width
        shoulder = tip_circle(upper, neck, neck_values.shoulder_radius,
                              inside=False, branch=1)
        corner_values = self.corner_stations.resolve(self)
        upper_corner_station = corner_values.upper
        lower_corner_station = corner_values.lower
        if not self.upper_station < waist_y < lower_corner_station:
            raise ValueError("Waist station must lie between upper bout and lower corner")

        corners = []
        for lobe, station, side_offset, side_radius in (
            (upper, upper_corner_station, upper_values.side_offset, upper_values.side_radius),
            (lower, lower_corner_station, 2 * lower_values.radius, 3 * lower_values.radius),
        ):
            side = Circle(lobe.centre - side_offset, side_radius)
            delta = station - side.centre.imag
            if abs(delta) >= side.radius:
                raise ValueError("Corner station is outside the bout circle")
            tip = side.centre.real + sqrt(side.radius**2 - delta**2) + 1j * station
            corners.append((side, tip))

        (top_side, top), (bottom_side, bottom) = corners
        return_values = return_radii.resolve(self)
        top_return = tip_circle(waist, top, return_values.upper, inside=True, branch=-1)
        bottom_return = tip_circle(waist, bottom, return_values.lower, inside=True, branch=1)
        if waist_half >= min(top.real, bottom.real):
            raise ValueError("Waist must be narrower than both corner points")

        build = Construction(self.instrument_name, length)
        build.outline.lines.append((0j, complex(neck)))
        build.chain(neck, [shoulder, upper, top_side], top)
        build.chain(top, [top_return, waist, bottom_return], bottom)
        build.chain(bottom, [bottom_side, lower, origin], length * 1j)
        build.outline.stations = [
            self.upper_station, waist_y, upper_corner_station, lower_corner_station,
        ]
        build.outline.bridge_station = length / 2
        return build.outline
