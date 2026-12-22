# lute_drawer
A symbolic geometry library for drawing lute soundboard shapes.

- A lightweight wrapper around SymPy is utilized for common operations.
- Several python classses for drawing specific designs

## Reading the soundboard drawings

The Manol lavta below shows the landmarks shared by the instrument definitions. Start at `form_top` on the neck side and move along the spine toward `form_center`. The three interior marks divide that segment into quarters, so `top_3` is its midpoint. Across the spine, `form_side` lies two units from `form_center`, giving a full board width of four units. The segment from `A` to `B` shows one unit at the same scale.

![Manol lavta outline with the spine horizontal, its quarter points labeled, and the one-unit segment from A to B below it. B coincides with waist_2.](docs/soundboard-landmarks.png)

The [shared construction](lute_soundboard/base.py) establishes these marks before the [instrument drawings](lute_soundboard/instruments/) place the bridge, soundholes, and lower arcs.

## Prerequisites

- SymPy: https://www.sympy.org/en/index.html
- NumPy: https://numpy.org


## Reference and inspiration
The construction notes cite jdowning’s drawings in [Mike’s Oud Forums](https://www.mikeouds.com/messageboard/viewthread.php?tid=11186) by figure or post number. The [printable thread](https://www.mikeouds.com/messageboard/viewthread.php?action=printable&tid=11186) collects the discussion and figure captions on one page.

## Bowed-string drawings

Run `python3 scripts/demo_viola_damores.py` to render the viola d’amore construction classes to `output_svg/viola_damore/`. See the [compass-and-straightedge instructions and reading notes](docs/coates-bowed-strings.md).
