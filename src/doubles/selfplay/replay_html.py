"""Standalone Showdown replay page template shared by the exhibition service and M-D eval tools.

Format with ``title``, ``log`` (HTML-escaped battle log) and the other placeholders used by callers.
"""

SHOWDOWN_REPLAY_HTML = """<!DOCTYPE html>
<meta charset="utf-8" />
<title>{title}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #14171f; color: #e8ecf3; }}
  .banner {{ padding: 12px 20px; background: #1e2330; border-bottom: 1px solid #2d3548; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
  .banner a {{ color: #7cc4ff; text-decoration: none; }}
  .meta {{ font-size: 13px; color: #a7b3c9; }}
  .wrapper {{ max-width: 1100px; margin: 16px auto; padding: 0 12px; }}
</style>
<div class="banner">
  <div>
    <strong>{title}</strong>
    <div class="meta">{subtitle}</div>
  </div>
  <div><a href="index.html">&larr; Back to Replay Gallery</a></div>
</div>
<div class="wrapper">
  <div class="battle"></div>
  <div class="battle-log"></div>
  <div class="replay-controls"></div>
  <div class="replay-controls-2"></div>
</div>
<script type="text/plain" class="battle-log-data">
{log}
</script>
<script src="https://play.pokemonshowdown.com/js/replay-embed.js"></script>
"""
