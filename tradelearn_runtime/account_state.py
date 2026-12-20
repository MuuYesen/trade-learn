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


class NativeAccountProvider:
    """``account_provider='native'`` on the Store resolves to this callable (``provider(cache, portfolio)``)."""

    def __init__(self, account_id):
        self.account_id = str(account_id)

    def __call__(self, cache, portfolio=None):
        from nautilus_trader.model import AccountId
        account = cache.account(AccountId(self.account_id))
        if account is None:
            raise ValueError('no native account in the cache yet; wait for the adapter AccountState')
        return project_account_state(account)


def project_account_state(account):
    state = getattr(account, 'last_event', None)
    if state is None:
        raise ValueError('native account has no AccountState yet')
    balances = list(state.balances)
    base = getattr(account, 'base_currency', None)
    if base is not None:
        chosen = [b for b in balances if b.total.currency == base]
    elif len(balances) == 1:
        chosen = balances
    else:
        raise ValueError('account has several balances and no base currency; an explicit provider is required')
    if len(chosen) != 1:
        raise ValueError('account has no single balance in its account currency')
    balance = chosen[0]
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
