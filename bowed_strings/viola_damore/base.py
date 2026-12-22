"""Shared geometric construction for violas d’amore."""

from abc import ABC
from math import isfinite, sqrt

from ..geometry import Circle, Construction, side_centre, tip_circle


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
        lower_width, lower_radius = self.lower_bout.values(self)
        lower = side_centre(origin, lower_width / 2, lower_radius, True)
        upper_station, upper_half, upper_radius, upper_side_offset, upper_side_radius = self.upper_bout.values(self)
        upper = Circle(upper_half - upper_radius + upper_station * 1j, upper_radius)

        waist_y = waist_station.value(self)
        waist_half = waist_width.value(self) / 2
        waist_r = waist_radius.value(self)
        if waist_r <= 0 or waist_half <= 0:
            raise ValueError("Waist dimensions must be positive")
        waist = Circle(waist_half + waist_r + waist_y * 1j, waist_r)

        neck, shoulder_radius = self.neck_shoulder.values(self)
        shoulder = tip_circle(upper, neck, shoulder_radius, inside=False, branch=1)
        upper_corner_station = self.corner_stations.upper(upper_station, waist_y)
        lower_corner_station = self.corner_stations.lower(self)
        if not upper_station < waist_y < lower_corner_station:
            raise ValueError("Waist station must lie between upper bout and lower corner")

        corners = []
        for lobe, station, side_offset, side_radius in (
            (upper, upper_corner_station, upper_side_offset, upper_side_radius),
            (lower, lower_corner_station, 2 * lower_radius, 3 * lower_radius),
        ):
            side = Circle(lobe.centre - side_offset, side_radius)
            delta = station - side.centre.imag
            if abs(delta) >= side.radius:
                raise ValueError("Corner station is outside the bout circle")
            tip = side.centre.real + sqrt(side.radius**2 - delta**2) + 1j * station
            corners.append((side, tip))

        (top_side, top), (bottom_side, bottom) = corners
        upper_return_radius, lower_return_radius = return_radii.values(self)
        top_return = tip_circle(waist, top, upper_return_radius, inside=True, branch=-1)
        bottom_return = tip_circle(waist, bottom, lower_return_radius, inside=True, branch=1)
        if waist_half >= min(top.real, bottom.real):
            raise ValueError("Waist must be narrower than both corner points")

        build = Construction(self.instrument_name, length)
        build.outline.lines.append((0j, complex(neck)))
        build.chain(neck, [shoulder, upper, top_side], top)
        build.chain(top, [top_return, waist, bottom_return], bottom)
        build.chain(bottom, [bottom_side, lower, origin], length * 1j)
        return build.outline
