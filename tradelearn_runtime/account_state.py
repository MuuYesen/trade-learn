"""Default account projection from the Nautilus ``AccountState`` the adapter keeps in the cache.

Any adapter that publishes an ``AccountState`` can be read without a strategy-owned provider. The projection is
generic and deliberately small:

* the account currency is the account's ``base_currency``; an account with several balances and no base currency has
  no unambiguous projection and raises instead of guessing;
* ``equity`` = that currency's ``total`` balance and ``cash`` = its ``free`` balance, as the adapter reports them (a
  margin adapter that reports net liquidation as ``total`` therefore gives equity directly; nothing is derived from
  positions or quotes here);
* ``margin_init`` / ``margin_maint`` = the sums of the reported margin balances in that currency (absent if none);
* ``account_ts_event`` / ``account_ts_init`` expose the latest ``AccountState`` clock so a strategy can tell that
  the account has been updated after an execution; ``source_observed_utc_ns`` carries ``ts_init`` for the timed
  account refresh.
"""
from decimal import Decimal


def _number(money):
    return float(money.as_decimal()) if hasattr(money, 'as_decimal') else float(money)


class AccountUnavailable(ValueError):
    """The account has no usable AccountState (none yet, or an empty/failed one); never a reason to stop the run."""


class NativeAccountProvider:
    """``account_provider='native'`` on the Store resolves to this callable (``provider(cache, portfolio)``).

    An AccountState with no balances (the adapter's failed or rate-limited account query, e.g. IB error 322) is not
    projected: the last valid projection is kept and returned marked ``stale``; with none yet the projection is
    reported unavailable (cash/equity ``None``). Reading ``getcash`` then raises "unavailable" at the reader, the run
    itself continues."""

    def __init__(self, account_id):
        from leafquant_monitor.adapters import find_by_account_id
        self.account_id = str(account_id)
        try:
            descriptor = find_by_account_id(self.account_id)
        except KeyError:
            descriptor = {}
        self.equity_total_key = descriptor.get('account_info', {}).get('equity_total')
        self.last_valid = None

    def __call__(self, cache, portfolio=None):
        from nautilus_trader.model import AccountId
        account = cache.account(AccountId(self.account_id))
        try:
            if account is None:
                raise AccountUnavailable('no native account in the cache yet; wait for the adapter AccountState')
            snapshot = project_account_state(account, equity_total_key=self.equity_total_key)
        except AccountUnavailable:
            if self.last_valid is not None:
                stale = dict(self.last_valid, stale=True)
                if self.equity_total_key is not None:
                    # The strategy can display the last verified equity. It cannot qualify a new execution observation.
                    for clock_key in ('account_ts_event', 'account_ts_init', 'source_observed_utc_ns'):
                        stale.pop(clock_key, None)
                return stale
            return dict(cash=None, equity=None, unavailable=True)
        self.last_valid = snapshot
        return snapshot


def project_account_state(account, *, equity_total_key=None):
    state = getattr(account, 'last_event', None)
    if state is None:
        raise AccountUnavailable('native account has no AccountState yet')
    balances = list(state.balances)
    if not balances:
        raise AccountUnavailable('AccountState carries no balances (failed or empty account query)')
    base = getattr(account, 'base_currency', None)
    if base is not None:
        chosen = [b for b in balances if b.total.currency == base]
    elif len(balances) == 1:
        chosen = balances
    elif equity_total_key is not None:
        raise AccountUnavailable('native account equity currency could not be verified')
    else:
        raise ValueError('account has several balances and no base currency; an explicit provider is required')
    if len(chosen) != 1:
        raise AccountUnavailable('account has no single balance in its account currency')
    balance = chosen[0]
    if equity_total_key is not None:
        from leafquant_monitor.log.reports import equity_total_verified
        if not equity_total_verified(state, equity_total_key, balance.total.as_decimal()):
            raise AccountUnavailable('native account equity source could not be verified')
    currency = balance.total.currency
    margins = [m for m in getattr(state, 'margins', ()) or () if getattr(m, 'currency', currency) == currency]
    snapshot = dict(cash=_number(balance.free), equity=_number(balance.total), currency=currency.code,
                    account_ts_event=int(state.ts_event), account_ts_init=int(state.ts_init),
                    source_observed_utc_ns=int(state.ts_init) or None)
    if margins:
        snapshot['margin_init'] = float(sum((Decimal(str(_number(m.initial))) for m in margins), Decimal(0)))
        snapshot['margin_maint'] = float(sum((Decimal(str(_number(m.maintenance))) for m in margins), Decimal(0)))
    if snapshot['source_observed_utc_ns'] is None:
        del snapshot['source_observed_utc_ns']
    return snapshot
