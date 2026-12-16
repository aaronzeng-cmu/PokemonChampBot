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
from ipaddress import ip_address
import mimetypes
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from urllib.parse import parse_qs, urlparse
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.exhibition.service import ExhibitionConfig, ExhibitionError, ExhibitionService  # noqa: E402

WEB_DIR = ROOT / 'web/exhibition'
# Fixed types for static assets: the Windows registry can map .js to text/plain, and browsers refuse to run
# ES modules served that way.
STATIC_TYPES = {
    '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
    '.mjs': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
    '.json': 'application/json; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png',
    '.ico': 'image/x-icon', '.webmanifest': 'application/manifest+json',
}


def make_handler(service: ExhibitionService, static_dir: Path = WEB_DIR):
    inflight = threading.BoundedSemaphore(service.cfg.max_inflight_requests)

    class ExhibitionHandler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        timeout = 15

        def log_message(self, fmt: str, *args) -> None:
            # Quiet standard stderr access log unless debugging.
            return

        def _cors_headers(self) -> None:
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Player-Token, X-Admin-Token, If-None-Match')
            self.send_header('Access-Control-Expose-Headers', 'ETag, Retry-After')

        def send_error(self, code, message=None, explain=None):
            if code == HTTPStatus.NOT_IMPLEMENTED and self.path.startswith('/api/'):
                self.close_connection = True
                self._error(ExhibitionError('not_found', 'Not found', 404))
                return
            super().send_error(code, message, explain)

        def _error(self, exc: Exception) -> None:
            if isinstance(exc, ExhibitionError):
                code, message, status = exc.code, str(exc), exc.status
            elif isinstance(exc, ValueError):
                code, message, status = 'bad_request', str(exc), 400
            elif isinstance(exc, KeyError):
                code, message, status = 'not_found', str(exc), 404
            elif isinstance(exc, PermissionError):
                code, message, status = 'invalid_token', str(exc), 403
            else:
                traceback.print_exc(file=sys.stderr)
                code, message, status = 'server_error', 'Internal server error', 500
            self._send_json({'error': message, 'code': code}, status, retry_after=getattr(exc, 'retry_after', None))

        def handle_one_request(self):
            self.owns_slot = False
            try:
                super().handle_one_request()
            finally:
                if self.owns_slot:
                    inflight.release()

        def parse_request(self) -> bool:
            if not super().parse_request():
                return False
            try:
                if self.command != 'GET' or urlparse(self.path).path != '/api/health':
                    self.owns_slot = inflight.acquire(timeout=0.5)
                    if not self.owns_slot:
                        raise ExhibitionError('server_busy', 'Server busy', 503, 2)
                lengths = self.headers.get_all('Content-Length', [])
                if self.headers.get('Transfer-Encoding') or len(lengths) > 1:
                    raise ExhibitionError('bad_request', 'Unsupported request body framing')
                value = lengths[0] if lengths else '0'
                if not value.isascii() or not value.isdecimal():
                    raise ExhibitionError('bad_request', 'Invalid Content-Length')
                digits = value.lstrip('0') or '0'
                if len(digits) > 5 or int(digits) > 16 * 1024:
                    raise ExhibitionError('payload_too_large', 'Request body exceeds 16 KiB', 413)
                self.body_length = int(digits)
                if self.body_length and self.command != 'POST':
                    raise ExhibitionError('bad_request', 'Unexpected request body')
            except ExhibitionError as exc:
                self.close_connection = True
                self._error(exc)
                return False
            return True

        def _send_json(self, payload: dict, status: int = 200, *, retry_after=None) -> None:
            body = json.dumps(payload, separators=(',', ':')).encode('utf-8')
            self.send_response(status)
            self._cors_headers()
            if retry_after is not None:
                self.send_header('Retry-After', str(retry_after))
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(body)

        def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self._cors_headers()
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict:
            if not self.body_length:
                return {}
            raw = self.rfile.read(self.body_length)
            data = json.loads(raw.decode('utf-8'))
            if not isinstance(data, dict):
                raise ExhibitionError('bad_request', 'Expected a JSON object')
            return data

        @staticmethod
        def _log_offset(value) -> int:
            if isinstance(value, str) and value.isascii() and value.isdecimal():
                value = int(value)
            if type(value) is not int or value < 0:
                raise ExhibitionError('bad_request', 'Log offset must be a nonnegative integer')
            return value

        def _send_dex(self, lang: str) -> None:
            body, etag = service.dex.responses.get(lang, service.dex.responses['en'])
            tags = [tag.strip().removeprefix('W/') for tag in self.headers.get('If-None-Match', '').split(',')]
            cached = '*' in tags or etag in tags
            self.send_response(304 if cached else 200)
            self._cors_headers()
            self.send_header('ETag', etag)
            self.send_header('Cache-Control', 'public, max-age=86400')
            if not cached:
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            if not cached:
                self.wfile.write(body)

        def _player_token(self, query: dict) -> str:
            tok = self.headers.get('X-Player-Token')
            if not tok and 'token' in query:
                tok = query['token'][0]
            return tok or ''

        def _client_ip(self):
            if service.cfg.trust_proxy:
                for header in ('CF-Connecting-IP', 'X-Forwarded-For'):
                    value = self.headers.get(header, '').split(',', 1)[0].strip()
                    try:
                        return str(ip_address(value))
                    except ValueError:
                        continue
            return self.client_address[0]

        def _limit_action(self):
            if not service.is_admin(self.headers.get('X-Admin-Token')):
                service.limiter.action(self._client_ip())

        def do_DELETE(self):
            try:
                parts = urlparse(self.path).path.split('/')
                if len(parts) != 4 or parts[:3] != ['', 'api', 'queue']:
                    raise ExhibitionError('not_found', 'Not found', 404)
                service.cancel_ticket(parts[3])
                self.send_response(204)
                self._cors_headers()
                self.end_headers()
            except Exception as exc:
                self._error(exc)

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
                    return self._send_json(service.health())
                if path.startswith('/api/queue/') and path.count('/') == 3:
                    return self._send_json(service.queue_status(path.rsplit('/', 1)[1]))
                if path == '/api/config':
                    return self._send_json(service.public_config())
                if path == '/api/dex':
                    return self._send_dex(query.get('lang', ['en'])[0])
                if path == '/api/scoreboard':
                    reg = query.get('regulation', [None])[0]
                    bt = query.get('battle_type', [None])[0]
                    return self._send_json(service.scoreboard(regulation=reg, battle_type=bt))
                if path.startswith('/api/battles/'):
                    self._limit_action()
                    parts = [p for p in path.split('/') if p]
                    if len(parts) == 3:
                        bid = parts[2]
                        offset = self._log_offset(query.get('since', [0])[0])
                        return self._send_json(service.get_battle(bid, self._player_token(query), offset))
                    if len(parts) == 4 and parts[3] == 'replay':
                        bid = parts[2]
                        html_doc = service.render_replay_html(bid)
                        return self._send_bytes(html_doc.encode('utf-8'), 'text/html; charset=utf-8')
                if path.startswith('/api/'):
                    raise ExhibitionError('not_found', 'Not found', 404)

                # Serve static GitHub-Pages-compatible UI assets
                rel = 'index.html' if path in ('/', '') else path.lstrip('/')
                target = (static_dir / rel).resolve()
                if not target.is_relative_to(static_dir.resolve()) or not target.is_file():
                    raise ExhibitionError('not_found', 'File not found', 404)
                ctype = STATIC_TYPES.get(target.suffix.lower()) or mimetypes.guess_type(str(target))[0]
                return self._send_bytes(target.read_bytes(), (ctype or 'application/octet-stream'))
            except Exception as e:
                return self._error(e)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            try:
                body = self._read_json_body()
                if path == '/api/battles':
                    res = service.create_battle(
                        ticket=body.get('ticket'), client_ip=self._client_ip(),
                        human_team_id=body.get('team_id'),
                        sheet_mode=str(body.get('sheet_mode', 'ots')),
                        model_version=body.get('model_version'),
                        bot_team_id=body.get('bot_team_id'),
                        is_test=body.get('is_test', False),
                        admin_token=self.headers.get('X-Admin-Token'),
                        seed=body.get('seed'),
                        bot_policy_seed=body.get('bot_policy_seed'),
                    )
                    return self._send_json(res, status=202 if res.get('queued') else 201)

                if path == '/api/battles/reap':
                    if not service.test_controls_allowed(self.headers.get('X-Admin-Token')):
                        raise ExhibitionError('not_found', 'Not found', 404)
                    n = service.reap_abandoned()
                    return self._send_json({'reaped': n})

                if path.startswith('/api/battles/'):
                    parts = [p for p in path.split('/') if p]
                    if len(parts) == 4 and parts[3] == 'action':
                        self._limit_action()
                        bid = parts[2]
                        state = service.submit_action(
                            bid,
                            self._player_token(query),
                            decision_id=body.get('decision_id'),
                            command_index=body.get('command_index'),
                            command=body.get('command'),
                            order=body.get('order'),
                            log_since=self._log_offset(body.get('log_since', 0)),
                        )
                        return self._send_json(state)
                    if len(parts) == 4 and parts[3] == 'forfeit':
                        self._limit_action()
                        bid = parts[2]
                        offset = self._log_offset(body.get('log_since', 0))
                        state = service.forfeit_battle(bid, self._player_token(query), offset,
                                                       cancel_preview=body.get('cancel_preview') is True)
                        return self._send_json(state)

                raise ExhibitionError('not_found', 'Not found', 404)
            except Exception as e:
                return self._error(e)

    return ExhibitionHandler


class ExhibitionHTTPServer(ThreadingHTTPServer):
    """Caps worker threads before they are created: ThreadingHTTPServer otherwise starts one thread per
    connection, so a flood would pile up threads ahead of the in-flight semaphore."""
    request_queue_size = 128
    max_threads = 64
    BUSY = json.dumps({'error': 'Server busy', 'code': 'server_busy'}).encode()

    def server_activate(self):
        self._slots = threading.BoundedSemaphore(self.max_threads)
        super().server_activate()

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            try:
                request.sendall(b'HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n'
                                b'Retry-After: 2\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n'
                                b'Content-Length: ' + str(len(self.BUSY)).encode() + b'\r\n\r\n' + self.BUSY)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


def create_server(host: str, port: int, cfg: ExhibitionConfig, *, clock=time.monotonic) -> tuple[ThreadingHTTPServer, ExhibitionService]:
    service = ExhibitionService(cfg, clock=clock)
    try:
        httpd = ExhibitionHTTPServer((host, port), make_handler(service))
    except OSError:
        service.close()
        raise
    return httpd, service


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8787)
    p.add_argument('--db', type=Path, default=ROOT / 'data/exhibition/exhibition.sqlite')
    p.add_argument('--device', default='auto')
    p.add_argument('--torch-threads', type=int, default=os.getenv('EXHIBITION_TORCH_THREADS'))
    p.add_argument('--max-active-battles', type=int, default=os.getenv('EXHIBITION_MAX_ACTIVE', 16))
    p.add_argument('--max-search-battles', type=int, default=os.getenv('EXHIBITION_MAX_SEARCH', 3))
    p.add_argument('--trust-proxy', action='store_true')
    p.add_argument('--allow-test-controls', action='store_true')
    p.add_argument('--checkpoint', type=Path, default=ExhibitionConfig.checkpoint_path)
    p.add_argument('--search', action='store_true', help='Enable qualified OTS simultaneous Bayesian matrix search by default')
    p.add_argument('--open-browser', action='store_true', help='Open the exhibition UI in default browser once ready')
    args = p.parse_args()

    # A staged deployment keeps the promoted model's identity in model.json next to the checkpoint, so the
    # scoreboard keys games by the right model version even without the original checkpoint folder.
    identity = {}
    meta_path = Path(args.checkpoint).with_name('model.json')
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        identity = {'model_version': str(meta['model_version']), 'model_label': str(meta['label'])}

    cfg = ExhibitionConfig(db_path=args.db, device=args.device, enable_search=bool(args.search), **identity,
                           torch_threads=args.torch_threads, checkpoint_path=args.checkpoint,
                           max_active_battles=args.max_active_battles, max_search_battles=args.max_search_battles,
                           trust_proxy=args.trust_proxy,
                           allow_test_controls=args.allow_test_controls, admin_token=os.getenv('EXHIBITION_ADMIN_TOKEN'))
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
