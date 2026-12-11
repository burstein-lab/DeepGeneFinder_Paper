"""Loaded by Balrog's helper Python (PYTHONPATH set in balrog_shards.py): keep torch.hub offline.

torch.hub asks GitHub for the default branch of the cached Balrog model repo on every load; answer "main" locally so
a network error cannot kill a long run. The weights are unchanged.
"""

try:
    import torch.hub as _hub

    def _parse_repo_info(github):
        owner, name = github.split("/", 1)
        if ":" in name:
            name, ref = name.split(":", 1)
        else:
            ref = "main"
        return owner, name, ref

    _hub._parse_repo_info = _parse_repo_info
except Exception:  # torch missing: Balrog reports that itself
    pass
