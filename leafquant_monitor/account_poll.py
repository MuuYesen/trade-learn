"""One decision, shared by the monitor tick and the native account refresh: may the account be queried now?

Whether an adapter pushes its account state or has to be asked is a fact of the adapter and lives in its descriptor
(``account_updates``: push | poll); ``MonitorSettings.account_poll`` True/False overrides it. A pushing adapter (official
IB) is never queried. A polling adapter (MT5, cTrader) is queried every ``period``, with back-off while the queries
bring no new AccountState (the interval doubles, up to 15 minutes, and resets when a new state arrives), so its
``ts_event`` keeps advancing in quiet periods. A source without a descriptor is not queried unless configured.
"""


def polls(settings):
    """True when the adapter of ``settings.source`` has to be asked for its account (explicit setting first)."""
    if settings.account_poll is not None:
        return settings.account_poll
    from . import adapters
    try:
        return adapters.find_by_source(settings.source)["account_updates"] == "poll"
    except KeyError:
        return False


class AccountPoller:
    def __init__(self, polls, max_backoff_seconds=900):
        self.polls = polls
        self.max_backoff_ns = max_backoff_seconds * 10**9
        self.factor = 1
        self.last_query_ns = None
        self.last_query_marker = None
        self.queried_once = False

    def due(self, now_ns, marker, period_ns):
        """True when a query may be sent now. ``marker`` identifies the latest AccountState (None = none yet)."""
        if not self.polls:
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
