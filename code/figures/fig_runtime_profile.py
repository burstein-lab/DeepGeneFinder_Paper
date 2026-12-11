#!/usr/bin/env python
"""Stage merging of the run-time profile for fig_runtime_ed.py (Extended Data Fig. 4); not run on its own."""
from __future__ import annotations

POST = {"key": "post", "label": "Post-processing (incl. partial genes)"}


def merged(stages):
    """'partial' + 'wis' as one post-processing segment.

    With partial genes on, the engine runs post-processing inside the partial-gene module, so split bars mislabel it."""
    out, post = [], None
    for s in stages:
        if s["key"] in ("partial", "wis"):
            if post is None:
                post = dict(POST, ms=0.0, pct_wall=0.0)
                out.append(post)
            post["ms"] += s.get("ms", 0.0)
            post["pct_wall"] += s.get("pct_wall", 0.0)
        else:
            out.append(s)
    return out
