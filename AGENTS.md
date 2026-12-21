# Repository Guidelines

## Project Structure & Module Organization
The geometry DSL in `utils/geo_dsl.py` wraps SymPy primitives for circles, arcs, and helper transforms. Instrument definitions live in `lute_soundboard/instruments/`, grouped with their variants. The shared construction sequence lives in `lute_soundboard/base.py`. Top arc, neck placement, soundhole, and lower arc methods live in their respective modules under `lute_soundboard/`. Bowl construction helpers live in `lute_bowl/`; `bowl_from_soundboard.py` turns 2D outlines into 3D bowls and ships with a Matplotlib demo under `main()`, while `rib_form_builder.py` reuses the same sampling helpers to surface individual ribs for form cutting. Generated SVGs reside in `output_svg/`; treat them as reproducible artifacts and refresh them when geometry logic changes.

## Environment Setup
Use Python 3.10+ and isolate dependencies with `python -m venv .venv && source .venv/bin/activate`. Install the lightweight stack directly: `pip install numpy sympy matplotlib svgwrite`. Matplotlib is optional for headless CI, but `svgwrite` is required for exporting drawings, and `numpy` underpins interpolation kernels.

## Build, Test, and Development Commands
Run `python -m lute_bowl.bowl_from_soundboard` to render the reference bowl and open the interactive plot. Execute `python -m lute_bowl.rib_form_builder` to rebuild a single rib profile; adjust parameters in `plot_lute_ribs(...)` before running for batch exports. Use `python scripts/demo_soundboards.py` to emit SVG previews for each soundboard class, and `python -m utils.geo_dsl` to sanity-check the DSL helpers; the module prints example primitives.

## Coding Style & Naming Conventions
Follow 4-space indentation, `snake_case` for functions, and PascalCase for mixins or instrument classes. Keep imports grouped as standard library, third-party, then local modules. Type hints are already present on most public APIs--extend them rather than removing. Favor short helper methods over inline procedural blocks when working on soundboard definitions.

## Testing Guidelines
No automated suite exists yet; validate changes by running the bowl and rib scripts and verifying the resulting plot/SVG files. When adjusting geometry algorithms, compare new `output_svg/*.svg` files against prior exports (e.g., `ManolLavta_fullview.svg`) and document any intentional deltas in the PR. For numerical helpers, add quick `pytest`-style assertions under a `tests/` directory that sample curves and check monotonicity or expected radii.

## Commit & Pull Request Guidelines
Commit messages should mirror the existing log--single-sentence, imperative summaries such as "Move lute.draw_all call." For pull requests, include a concise overview, list the affected instruments or curves, and attach screenshots or SVG diffs when altering rendered output. Reference related issues or research materials, and note any dependency bumps or environment steps testers must reproduce.
