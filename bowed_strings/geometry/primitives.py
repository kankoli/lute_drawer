"""Circle operations used by bowed-string geometric constructions."""
from dataclasses import dataclass, field
from math import sqrt
from pathlib import Path
import svgwrite
from sympy import Point
from utils.geo_dsl import GeoArc, GeoDSL

@dataclass(frozen=True)
class Circle:
    centre: complex
    radius: float

    def towards(self, point: complex) -> complex:
        direction = point - self.centre
        return self.centre + self.radius * direction / abs(direction)


def side_centre(origin: Circle, half_width: float, radius: float, lower: bool) -> Circle:
    """Internally tangent lobe whose right extremum has the given width."""
    x = half_width - radius
    separation = origin.radius - radius
    if not 0 < x < separation:
        raise ValueError("Bout radius and width do not fit the origin circle")
    dy = sqrt(separation**2 - x**2)
    return Circle(x + origin.centre + (1j if lower else -1j) * dy, radius)


def tip_circle(base: Circle, tip: complex, radius: float, *, inside: bool,
               branch: int) -> Circle:
    """Intersect the circle of possible tangent centres with a circle about the tip."""
    offset = base.radius - radius if inside else base.radius + radius
    vector = tip - base.centre
    distance = abs(vector)
    if not abs(offset - radius) < distance < offset + radius or offset <= 0:
        raise ValueError("Corner cannot reach the adjoining arc with these parameters")
    along = (offset**2 - radius**2 + distance**2) / (2 * distance)
    across = sqrt(max(0, offset**2 - along**2))
    centre = base.centre + vector / distance * (along + branch * 1j * across)
    return Circle(centre, radius)


@dataclass
class Outline:
    model: str
    length: float
    arcs: list[GeoArc]
    # Straight segments at the shoulder seam or clipped violin corner tips.
    lines: list[tuple[complex, complex]]
    stations: list[float] = field(default_factory=list)
    bridge_station: float | None = None

    def save(self, path: Path, construction: bool = False) -> None:
        pen = self.length / 750
        margin = self.length / 50
        extent = max(x for arc in self.arcs for x, _ in arc.sample_points())
        top = 0
        bottom = self.length
        if construction:
            extent = max(
                extent,
                max(abs(float(arc.center.x)) + float(arc.radius) for arc in self.arcs),
            )
            top = min(
                top,
                min(float(arc.center.y) - float(arc.radius) for arc in self.arcs),
            )
            bottom = max(
                bottom,
                max(float(arc.center.y) + float(arc.radius) for arc in self.arcs),
            )
            if self.stations:
                top = min(top, min(self.stations))
                bottom = max(bottom, max(self.stations))
        extent += margin
        height = bottom - top + 2 * margin
        drawing = svgwrite.Drawing(str(path), size=("100%", "100%"))
        drawing.viewbox(-extent, top - margin, 2 * extent, height)
        if construction:
            guides = drawing.g(stroke="#96a6a8", stroke_width=pen / 2, id="construction")
            guides.add(drawing.line((0, 0), (0, self.length)))
            for arc in self.arcs:
                centre = (float(arc.center.x), float(arc.center.y))
                guides.add(drawing.circle(
                    center=centre,
                    r=float(arc.radius),
                    fill="none",
                    stroke="#96a6a8",
                    stroke_width=pen / 2,
                    stroke_dasharray="2,2",
                ))
                for end in (arc.point1, arc.point2):
                    guides.add(drawing.line(centre, tuple(map(float, end))))
            for station in self.stations or []:
                guides.add(drawing.line(
                    (-extent, station), (extent, station),
                    stroke="#c45b32",
                    stroke_width=pen,
                    stroke_dasharray="6,3",
                ))
            if self.bridge_station is not None:
                guides.add(drawing.line(
                    (-extent, self.bridge_station), (extent, self.bridge_station),
                    stroke="#2878b5",
                    stroke_width=pen,
                    stroke_dasharray="6,3",
                ))
            drawing.add(guides)
        half = drawing.g(id="right-half", fill="none", stroke="#242022", stroke_width=pen)
        for arc in self.arcs:
            arc.draw_svg(drawing, parent=half, stroke="#242022", stroke_width=pen)
        for a, b in self.lines:
            half.add(drawing.line((a.real, a.imag), (b.real, b.imag)))
        drawing.add(half)
        drawing.add(drawing.use("#right-half", transform="scale(-1,1)"))
        drawing.save()


class Construction:
    def __init__(self, model: str, length: float):
        self.geo = GeoDSL(length)
        self.outline = Outline(model, length, [], [])

    def chain(self, start: complex, circles: list[Circle], end: complex) -> None:
        """Adjacent tangent circles meet on their line of centres."""
        for i, circle in enumerate(circles):
            joint = end
            if i + 1 < len(circles):
                other = circles[i + 1]
                joint = (circle.towards(other.centre) if circle.radius >= other.radius
                         else other.towards(circle.centre))
            points = [Point(z.real, z.imag, evaluate=False) for z in (circle.centre, start, joint)]
            self.outline.arcs.append(self.geo.arc_by_center_and_two_points(*points))
            start = joint


def positive(*values: float) -> None:
    if any(not isfinite(value) or value <= 0 for value in values):
        raise ValueError("Dimensions and scale factors must be positive and finite")


