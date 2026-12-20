"""One decision, shared by the monitor tick and the native account refresh: may the account be queried now?

``configured`` False never queries, True always polls, None (automatic) waits ``grace`` after the first look: an
AccountState the adapter published on its own within the grace period marks it as push-type (official IB) and the
account is never queried; otherwise the account is polled with back-off (the interval doubles, up to 15 minutes,
while a query produced no new AccountState, and resets when one does).
"""


class AccountPushDetector:
    def __init__(self, configured=None, grace_seconds=60, max_backoff_seconds=900):
        self.configured = configured
        self.grace_ns = grace_seconds * 10**9
        self.max_backoff_ns = max_backoff_seconds * 10**9
        self.started_ns = None
        self.pushes = False
        self.factor = 1
        self.last_query_ns = None
        self.last_query_marker = None
        self.queried_once = False

    def due(self, now_ns, marker, period_ns):
        """True when a query may be sent now. ``marker`` identifies the latest AccountState (None = none yet)."""
        if self.configured is False:
            return False
        if self.configured is None:
            if self.started_ns is None:
                self.started_ns = now_ns
            if self.pushes:
                return False
            if now_ns - self.started_ns < self.grace_ns:
                if marker is not None:
                    self.pushes = True
                return False
        return now_ns - (self.last_query_ns or 0) >= period_ns * self._factor(marker, period_ns)

    def _factor(self, marker, period_ns):
        # Back-off applies only while nothing new has arrived since the last query was sent.
        return self.factor if self.queried_once and marker == self.last_query_marker else 1

    def queried(self, now_ns, marker, period_ns):
        """Record a sent query. A query sent while the state was still the one the previous query saw means the
        previous query was in vain: double the interval (up to the cap); any new state resets it."""
        vain = self.queried_once and marker == self.last_query_marker
        self.factor = min(self.factor * 2, max(1, self.max_backoff_ns // period_ns)) if vain else 1
        self.queried_once = True
        self.last_query_ns = now_ns
        self.last_query_marker = marker
