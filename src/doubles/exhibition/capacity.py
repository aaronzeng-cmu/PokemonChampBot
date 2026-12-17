"""In-memory exhibition admission and per-client limits. Tickets live for one server run."""
from collections import Counter, deque
from dataclasses import dataclass
from math import ceil
from threading import Lock
from uuid import uuid4


class ExhibitionError(Exception):
    def __init__(self, code: str, message: str, status: int = 400, retry_after: int | None = None):
        super().__init__(message)
        self.code = code
        self.status = status
        self.retry_after = retry_after


def rate_limited(seconds):
    return ExhibitionError('rate_limited', 'Too many requests', 429, max(1, ceil(seconds)))


class IpLimiter:
    def __init__(self, cfg, clock):
        self.cfg = cfg
        self.clock = clock
        self.creates = {}
        self.actions = {}
        self.next_cleanup = clock() + 60
        self.lock = Lock()

    def _cleanup(self, now):
        if now >= self.next_cleanup:
            self.creates = {ip: times for ip, times in self.creates.items() if times[-1] > now - 3600}
            refill_seconds = 10 / self.cfg.actions_per_ip_per_second
            self.actions = {ip: bucket for ip, bucket in self.actions.items() if bucket[1] > now - refill_seconds}
            self.next_cleanup = now + 60

    def create(self, ip):
        with self.lock:
            now = self.clock()
            self._cleanup(now)
            times = self.creates.setdefault(ip, deque())
            while times and times[0] <= now - 3600:
                times.popleft()
            waits = [times[-limit] + window - now
                     for limit, window in ((self.cfg.create_burst_per_ip, 60), (self.cfg.create_per_ip_per_hour, 3600))
                     if len(times) >= limit]
            if waits and max(waits) > 0:
                raise rate_limited(max(waits))
            times.append(now)

    def action(self, ip):
        with self.lock:
            now = self.clock()
            self._cleanup(now)
            tokens, last = self.actions.get(ip, (10, now))
            rate = self.cfg.actions_per_ip_per_second
            tokens = min(10, tokens + (now - last) * rate)
            if tokens < 1:
                raise rate_limited((1 - tokens) / rate)
            self.actions[ip] = (tokens - 1, now)


@dataclass
class Ticket:
    kind: str
    options: dict
    owner: str | None
    last_poll: float
    hold_until: float | None = None


class WaitingLine:
    """Call under the service lock. Insertion order breaks ties across eligible queues."""

    def __init__(self, cfg, clock):
        self.cfg = cfg
        self.clock = clock
        self.tickets = {}
        self.durations = {kind: deque(maxlen=50) for kind in ('standard', 'expert')}

    def refresh(self, rooms):
        now = self.clock()
        active = [r for r in rooms.values() if r['status'] == 'active']
        used = len(active)
        expert = sum(r['use_search'] for r in active)
        owners = Counter(r['client_ip'] for r in active)
        for key, t in list(self.tickets.items()):
            if now - t.last_poll >= self.cfg.ticket_idle_seconds or (t.hold_until is not None and now >= t.hold_until):
                del self.tickets[key]
            elif t.hold_until is not None:
                used += 1
                expert += t.kind == 'expert'
                owners[t.owner] += 1
        for t in self.tickets.values():
            if used >= self.cfg.max_active_battles:
                break
            if t.hold_until is not None or (t.kind == 'expert' and expert >= self.cfg.max_search_battles):
                continue
            if t.owner is not None and owners[t.owner] >= self.cfg.max_active_per_ip:
                continue
            t.hold_until = now + self.cfg.queue_hold_seconds
            used += 1
            expert += t.kind == 'expert'
            owners[t.owner] += 1
        return used, expert, owners

    def lookup(self, key):
        ticket = self.tickets.get(key) if isinstance(key, str) else None
        if ticket is None:
            raise ExhibitionError('ticket_not_found', 'Unknown or expired ticket', 404)
        return ticket

    def enqueue(self, kind, options, owner):
        if sum(t.kind == kind for t in self.tickets.values()) >= self.cfg.queue_max:
            raise rate_limited(3)
        key = uuid4().hex
        self.tickets[key] = Ticket(kind, options, owner, self.clock())
        return self.queued(key)

    def status(self, key):
        ticket = self.lookup(key)
        ticket.last_poll = self.clock()
        ready = ticket.hold_until is not None
        position = 0
        if not ready:
            for k, t in self.tickets.items():
                position += t.kind == ticket.kind and t.hold_until is None
                if k == key:
                    break
        cap = self.cfg.max_active_battles
        if ticket.kind == 'expert':
            cap = min(cap, self.cfg.max_search_battles)
        history = self.durations[ticket.kind]
        mean = sum(history) / len(history) if history else 300
        return dict(position=position, eta_seconds=ceil(position / cap) * mean, ready=ready)

    def queued(self, key):
        state = self.status(key)
        return dict(queued=True, ticket=key, kind=self.tickets[key].kind,
                    position=state['position'], eta_seconds=state['eta_seconds'])

    def depth(self):
        return {kind: sum(t.kind == kind and t.hold_until is None for t in self.tickets.values())
                for kind in self.durations}
