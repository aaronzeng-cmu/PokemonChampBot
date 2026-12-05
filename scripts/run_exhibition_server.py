"""HTTP server for the personal-site Showdown-like VGC Doubles Exhibition.

Serves:
  - Static GitHub-Pages-compatible UI from `web/exhibition/` at `/`
  - JSON REST API under `/api/*` with CORS headers (so GitHub Pages can talk to a separate backend)
  - Standalone Showdown HTML replay export at `/api/battles/<id>/replay`
"""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlparse
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.exhibition.service import ExhibitionConfig, ExhibitionService  # noqa: E402

WEB_DIR = ROOT / 'web/exhibition'


def make_handler(service: ExhibitionService, static_dir: Path = WEB_DIR):
    class ExhibitionHandler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt: str, *args) -> None:
            # Quiet standard stderr access log unless debugging.
            return

        def _cors_headers(self) -> None:
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Player-Token')

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload, separators=(',', ':')).encode('utf-8')
            self.send_response(status)
            self._cors_headers()
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self._cors_headers()
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get('Content-Length', '0') or '0')
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode('utf-8'))

        def _player_token(self, query: dict) -> str:
            tok = self.headers.get('X-Player-Token')
            if not tok and 'token' in query:
                tok = query['token'][0]
            return tok or ''

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._cors_headers()
            self.send_header('Content-Length', '0')
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            try:
                if path == '/api/health':
                    return self._send_json({'ok': True, 'regulation': service.regulation, 'format_id': service.format_id})
                if path == '/api/config':
                    return self._send_json(service.public_config())
                if path == '/api/scoreboard':
                    reg = query.get('regulation', [None])[0]
                    bt = query.get('battle_type', [None])[0]
                    return self._send_json(service.scoreboard(regulation=reg, battle_type=bt))
                if path.startswith('/api/battles/'):
                    parts = [p for p in path.split('/') if p]
                    if len(parts) == 3:
                        bid = parts[2]
                        return self._send_json(service.get_battle(bid, self._player_token(query)))
                    if len(parts) == 4 and parts[3] == 'replay':
                        bid = parts[2]
                        html_doc = service.render_replay_html(bid)
                        return self._send_bytes(html_doc.encode('utf-8'), 'text/html; charset=utf-8')
                    return self._send_json({'error': 'Not found'}, status=404)

                # Serve static GitHub-Pages-compatible UI assets
                rel = 'index.html' if path in ('/', '') else path.lstrip('/')
                target = (static_dir / rel).resolve()
                if not str(target).startswith(str(static_dir.resolve())) or not target.is_file():
                    return self._send_json({'error': 'File not found'}, status=404)
                ctype, _ = mimetypes.guess_type(str(target))
                return self._send_bytes(target.read_bytes(), (ctype or 'application/octet-stream'))
            except KeyError as e:
                return self._send_json({'error': str(e)}, status=404)
            except PermissionError as e:
                return self._send_json({'error': str(e)}, status=403)
            except Exception as e:
                return self._send_json({'error': str(e)}, status=500)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            try:
                body = self._read_json_body()
                if path == '/api/battles':
                    res = service.create_battle(
                        human_team_id=str(body.get('team_id', '')),
                        sheet_mode=str(body.get('sheet_mode', 'ots')),
                        model_version=body.get('model_version'),
                        bot_team_id=body.get('bot_team_id'),
                        is_test=bool(body.get('is_test', False)),
                        seed=body.get('seed'),
                        bot_policy_seed=body.get('bot_policy_seed'),
                    )
                    return self._send_json(res, status=201)

                if path == '/api/battles/reap':
                    n = service.reap_abandoned()
                    return self._send_json({'reaped': n})

                if path.startswith('/api/battles/'):
                    parts = [p for p in path.split('/') if p]
                    if len(parts) == 4 and parts[3] == 'action':
                        bid = parts[2]
                        state = service.submit_action(
                            bid,
                            self._player_token(query),
                            decision_id=body.get('decision_id'),
                            command_index=body.get('command_index'),
                            command=body.get('command'),
                            order=body.get('order'),
                        )
                        return self._send_json(state)
                    if len(parts) == 4 and parts[3] == 'forfeit':
                        bid = parts[2]
                        state = service.forfeit_battle(bid, self._player_token(query))
                        return self._send_json(state)

                return self._send_json({'error': 'Not found'}, status=404)
            except ValueError as e:
                return self._send_json({'error': str(e)}, status=400)
            except KeyError as e:
                return self._send_json({'error': str(e)}, status=404)
            except PermissionError as e:
                return self._send_json({'error': str(e)}, status=403)
            except Exception as e:
                return self._send_json({'error': str(e)}, status=500)

    return ExhibitionHandler


def create_server(host: str, port: int, cfg: ExhibitionConfig) -> tuple[ThreadingHTTPServer, ExhibitionService]:
    service = ExhibitionService(cfg)
    httpd = ThreadingHTTPServer((host, port), make_handler(service))
    return httpd, service


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8787)
    p.add_argument('--db', type=Path, default=ROOT / 'data/exhibition/exhibition.sqlite')
    p.add_argument('--device', default='auto')
    p.add_argument('--search', action='store_true', help='Enable qualified OTS simultaneous Bayesian matrix search by default')
    p.add_argument('--open-browser', action='store_true', help='Open the exhibition UI in default browser once ready')
    args = p.parse_args()

    cfg = ExhibitionConfig(db_path=args.db, device=args.device, enable_search=bool(args.search))
    httpd, service = create_server(args.host, args.port, cfg)
    url = f'http://{args.host}:{args.port}'
    print(
        f'VGC Exhibition Server ready at {url} '
        f'(reg={service.regulation}, fmt={service.format_id}, model={service.default_model_version}, '
        f'search={cfg.enable_search}, cold_start={service.cold_start_ms:.0f}ms)',
        flush=True,
    )
    if args.open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        service.close()


if __name__ == '__main__':
    main()
