"""One version shared by standard, lean, and their reader process."""
__version__ = "0.1.0a1"
READER_PROTOCOL = 1


def build_identity() -> str:
    import json
    from config.helper_paths import resource_root
    try:
        return str(json.loads((resource_root() / "release-manifest.json").read_text(encoding="utf-8"))["build_id"])
    except (OSError, ValueError, KeyError):
        return __version__ + "+source"
