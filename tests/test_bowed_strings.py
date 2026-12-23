from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import numpy as np

from bowed_strings.viola_damore import (BohemianViolaDAmore, GoldenCornerViolaDAmore,
                                        GoldenWidthViolaDAmore)
from bowed_strings.viola_damore.choices import ReturnRadii, WaistStation, WaistWidth

def bohemian(length=1, upper_unit_ratio=4/5, **kwargs):
    class Variant(BohemianViolaDAmore):
        pass
    if "waist_station" in kwargs:
        Variant.waist_station = WaistStation(kwargs["waist_station"], "m")
    if "waist_width" in kwargs:
        Variant.waist_width = WaistWidth(kwargs["waist_width"], "M")
    if "upper_return_radius" in kwargs or "lower_return_radius" in kwargs:
        Variant.return_radii = ReturnRadii(
            kwargs.get("upper_return_radius", 3/10), "m",
            kwargs.get("lower_return_radius", 3/10), "M")
    return Variant(length, upper_unit_ratio).build()


class BowedOutlineTests(unittest.TestCase):
    def test_bohemian_modules(self):
        outline = bohemian()
        major, minor = outline.length / 4, outline.length / 5
        radii = [minor/2, minor, 3*minor, 3*minor/10, minor, 3*major/10,
                 3*major, major, 2*major]
        np.testing.assert_allclose([float(a.radius) for a in outline.arcs], radii)
        for index, half_width in [(1, 5*minor/4), (7, 5*major/4)]:
            arc = outline.arcs[index]
            self.assertAlmostEqual(float(arc.center.x + arc.radius), half_width)
        waist = outline.arcs[4]
        self.assertAlmostEqual(float(waist.center.x - waist.radius), 5*major/8)

    def test_upper_bout_width_is_four_fifths_of_lower_bout(self):
        for construction in (BohemianViolaDAmore(), GoldenWidthViolaDAmore()):
            outline = construction.build()
            upper_half_width = float(outline.arcs[1].center.x + outline.arcs[1].radius)
            lower_half_width = float(outline.arcs[7].center.x + outline.arcs[7].radius)
            self.assertAlmostEqual(upper_half_width / lower_half_width, 4 / 5)

    def test_golden_corner_station_is_one_third_toward_waist(self):
        construction = GoldenCornerViolaDAmore()
        construction.build()
        upper_station = construction.upper_bout.resolve(construction).station
        waist_station = construction.waist_station.resolve(construction)
        corner_station = construction.corner_stations.resolve(construction).upper
        self.assertAlmostEqual(corner_station, upper_station + (waist_station - upper_station) / 3)

    def test_bohemian_waist_and_return_controls(self):
        for length in (1, 3):
            outline = bohemian(length, 3/4, waist_station=21/10, waist_width=13/10,
                               upper_return_radius=1/4, lower_return_radius=1/3)
            major = length / 4
            minor = major * 3 / 4
            upper, waist, lower = outline.arcs[3:6]
            self.assertAlmostEqual(float(waist.center.y), 21/10 * minor)
            self.assertAlmostEqual(2 * float(waist.center.x - waist.radius), 13/10 * major)
            self.assertAlmostEqual(float(upper.radius), minor / 4)
            self.assertAlmostEqual(float(lower.radius), major / 3)
            for arc in (upper, lower):
                self.assertAlmostEqual(float(waist.center.distance(arc.center)),
                                       float(waist.radius - arc.radius))

    def test_bohemian_unreachable_waist_and_returns(self):
        for kwargs in ({"waist_station": 4}, {"waist_width": 3},
                       {"upper_return_radius": 1}, {"lower_return_radius": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                bohemian(**kwargs)

    def test_arc_endpoints_and_tangencies(self):
        for outline in [bohemian(), bohemian(upper_unit_ratio=3/4)]:
            for index, arc in enumerate(outline.arcs[:-1]):
                other = outline.arcs[index + 1]
                end, start = [complex(*map(float, p)) for p in (arc.point2, other.point1)]
                self.assertAlmostEqual(abs(end - start), 0)
                if index not in (2, 5):
                    self.assertAlmostEqual((arc.angle2 - other.angle1 + 90) % 180 - 90, 0)

    def test_impossible_geometry(self):
        for kwargs in ({"length": 0}, {"waist_station": 4}, {"waist_width": 3},
                       {"upper_return_radius": 1}, {"lower_return_radius": 0}):
            with self.assertRaises(ValueError):
                bohemian(**kwargs)
