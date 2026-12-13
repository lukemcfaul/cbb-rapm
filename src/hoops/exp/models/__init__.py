"""Bake-off models. The four `b_*` modules are the reference baselines.

    b_home         league-average scoring + a fixed home-court split (the floor)
    b_line         the closing spread and total, inverted into two scores (the ceiling)
    b_torvik_sked  Bart Torvik's own pregame projection from super_sked
    b_rapm         the site's player-level RAPM model (2026-2027 only, retrospective)
"""
