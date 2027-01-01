"""The simple way in for the official NautilusTrader adapters: ``NautilusStore(adapter='ibkr', account=..., demo=..., credentials={...})``.

Each entry builds the official configs and factories from a handful of named parameters; nothing connects here. Whoever
needs more passes the official ``LiveNodeConfig`` and factories to ``NautilusStore`` themselves.
"""
from __future__ import annotations

_TIMEFRAMES = {'Seconds': 'SECOND', 'Minutes': 'MINUTE', 'Days': 'DAY'}
_RENAMED = {'practice': 'demo', 'testnet': 'demo', 'sandbox': 'demo'}
_IN_CREDENTIALS = ('api_key', 'api_secret', 'passphrase', 'api_passphrase')


def _read(adapter, config, given, credential_names=(), optional=None):
    """``account``, ``demo``, ``credentials`` (and the address parameters with defaults), checked; every mistake
    names the adapter and the parameter."""
    if config is not None:
        raise ValueError(f'{adapter} 只接受命名参数；要整段传官方配置，请用 NautilusStore(config=LiveNodeConfig(...), '
                         'data_factories=..., exec_factories=...)')
    optional = optional or {}
    known = ('account', 'demo', *(('credentials',) if credential_names else ()), *optional)
    for name in given:
        if name not in known:
            if name in _RENAMED:
                raise ValueError(f'{adapter} 的参数 {name} 已改名为 demo：模拟环境写 demo=True，实盘写 demo=False')
            if name in _IN_CREDENTIALS:
                raise ValueError(f'{adapter} 的 {name} 写在 credentials 里：credentials={{"{name}": ...}}')
            raise ValueError(f'{adapter} 不认识参数 {name}；可用参数：{", ".join(known)}')
    account = given.get('account')
    if account is None:
        raise ValueError(f'{adapter} 缺少参数 account（账户；自己起名的，起好别改，改了会被当成新账户）')
    if type(account) is int:
        account = str(account)
    if type(account) is not str or not account.strip() or account != account.strip():
        raise ValueError(f'{adapter} 参数 account 要是字符串')
    demo = given.get('demo')
    if type(demo) is not bool:
        raise ValueError(f'{adapter} 要写明参数 demo：模拟环境 demo=True，实盘 demo=False')
    credentials = {}
    if credential_names:
        credentials = given.get('credentials')
        if not isinstance(credentials, dict) or set(credentials) != set(credential_names) or not all(
                isinstance(v, str) and v.strip() for v in credentials.values()):
            wanted = ', '.join(f'"{name}": ...' for name in credential_names)
            raise ValueError(f'{adapter} 参数 credentials 要写成 {{{wanted}}}')
    values = dict(account=account, demo=demo, credentials=credentials)
    for name, (kind, default) in optional.items():
        value = given.get(name)
        if value is not None and type(value) is not kind:
            raise ValueError(f'{adapter} 参数 {name} 要是{"整数" if kind is int else "字符串"}')
        values[name] = default if value is None else value
    return values


def _compiler(adapter, instrument):
    """``getdata(dataname=, timeframe=, compression=, price=)`` -> the official BarType text."""
    def compile_feed(**parameters):
        unknown = set(parameters) - {'dataname', 'timeframe', 'compression', 'price'}
        if unknown:
            raise ValueError(f'{adapter} 的 getdata 不认识参数 {", ".join(sorted(unknown))}')
        from tradelearn.engine import TimeFrame
        dataname = parameters.get('dataname')
        if not isinstance(dataname, str) or not dataname.strip():
            raise ValueError(f'{adapter} 的 getdata 缺少参数 dataname（标的代码）')
        frames = {getattr(TimeFrame, name): text for name, text in _TIMEFRAMES.items()}
        timeframe = parameters.get('timeframe', TimeFrame.Minutes)
        if timeframe not in frames:
            raise ValueError(f'{adapter} 的 getdata 参数 timeframe 只支持 TimeFrame.Seconds / Minutes / Days')
        compression = parameters.get('compression', 1)
        if type(compression) is not int or compression < 1:
            raise ValueError(f'{adapter} 的 getdata 参数 compression 要是正整数')
        price = str(parameters.get('price', 'mid')).upper()
        if price not in ('MID', 'BID', 'ASK', 'LAST'):
            raise ValueError(f'{adapter} 的 getdata 参数 price 只支持 mid / bid / ask / last')
        # Trade prices come ready-made from the venue; quote prices are aggregated here from its quotes.
        source = 'EXTERNAL' if price == 'LAST' else 'INTERNAL'
        return f'{instrument(dataname)}-{compression}-{frames[timeframe]}-{price}-{source}'
    return compile_feed


def _node(venue, data_config, exec_config):
    from nautilus_trader.live import LiveNodeConfig
    from nautilus_trader.model import TraderId
    return LiveNodeConfig(trader_id=TraderId('TL-001'), data_clients={venue: data_config},
                          exec_clients={venue: exec_config})


def ibkr(config=None, **given):
    p = _read('ibkr', config, given, optional={'host': (str, '127.0.0.1'), 'port': (int, None), 'client_id': (int, 101)})
    code = p['account'].removeprefix('IB-')
    if p['demo'] != code.startswith('D'):
        raise ValueError(f'ibkr demo={p["demo"]} 与账户号 {code} 不符：模拟账户以 D 开头（如 DU1234567），实盘账户不是')
    port = p['port'] if p['port'] is not None else (4002 if p['demo'] else 4001)   # IB Gateway; TWS is 7497 / 7496
    from nautilus_trader.adapters import interactive_brokers as ib

    def build(instrument_ids):
        provider = ib.InteractiveBrokersInstrumentProviderConfig(load_ids=set(instrument_ids))
        connection = dict(host=p['host'], port=port, client_id=p['client_id'], instrument_provider=provider)
        return _node('IB', ib.InteractiveBrokersDataClientConfig(**connection),
                     ib.InteractiveBrokersExecutionClientConfig(account_id=f'IB-{code}', **connection))

    def instrument(dataname):
        symbol, dot, exchange = dataname.rpartition('.')
        if not (dot and symbol and exchange):
            raise ValueError(f'ibkr 的标的要写成 代码.交易所（如 AAPL.NASDAQ、EUR/USD.IDEALPRO），收到 {dataname!r}')
        return dataname

    return dict(api_version=2, config=build(()), account_id=f'IB-{code}',
                data_factories={'IB': ib.InteractiveBrokersDataClientFactory()},
                exec_factories={'IB': ib.InteractiveBrokersExecutionClientFactory()},
                compile_feed=_compiler('ibkr', instrument), prepare=lambda ids: dict(config=build(ids)))


def _venue_id(adapter, venue, dataname, rule, example):
    symbol = dataname.removesuffix(f'.{venue}')
    if rule is not None and not rule(symbol):
        raise ValueError(f'{adapter} 的标的要写官方合约标识（如 {example}），收到 {dataname!r}')
    return f'{symbol}.{venue}'


def _crypto(adapter, venue, example, rule, build, data_factory, exec_factory, account):
    """The binding of one crypto venue. ``build(symbols)`` is the node config for the subscribed instruments: which
    product they are is read from their official identifiers, so nothing else has to say it."""
    return dict(api_version=2, config=build(()), account_id=f'{venue}-{account}',
                data_factories={venue: data_factory}, exec_factories={venue: exec_factory},
                compile_feed=_compiler(adapter, lambda dataname: _venue_id(adapter, venue, dataname, rule, example)),
                prepare=lambda ids: dict(config=build([str(i).rpartition('.')[0] for i in ids])))


def binance(config=None, **given):
    p = _read('binance', config, given, ('api_key', 'api_secret'))
    from nautilus_trader.adapters import binance as venue
    from nautilus_trader.model import AccountId

    def product(symbol):      # BTCUSDT spot, BTCUSDT-PERP USD-M perpetual, BTCUSD_PERP COIN-M perpetual
        return 'USD_M' if symbol.endswith('-PERP') else 'COIN_M' if symbol.endswith('_PERP') else 'SPOT'

    def build(symbols):
        found = {product(s) for s in symbols} or {'SPOT'}
        if len(found) > 1:
            raise ValueError('binance 一个账户一次只能交易一类：现货（BTCUSDT）、U本位永续（BTCUSDT-PERP）、'
                             '币本位永续（BTCUSD_PERP）不能混订')
        shared = dict(product_type=getattr(venue.BinanceProductType, found.pop()), api_key=p['credentials']['api_key'],
                      api_secret=p['credentials']['api_secret'],
                      environment=venue.BinanceEnvironment.DEMO if p['demo'] else venue.BinanceEnvironment.LIVE)
        return _node('BINANCE', venue.BinanceDataClientConfig(**shared),
                     venue.BinanceExecutionClientConfig(account_id=AccountId(f'BINANCE-{p["account"]}'), **shared))

    return _crypto('binance', 'BINANCE', 'BTCUSDT、BTCUSDT-PERP、BTCUSD_PERP',
                   lambda s: '_' not in s or s.endswith('_PERP'), build, venue.BinanceDataClientFactory(),
                   venue.BinanceExecutionClientFactory(), p['account'])


def bybit(config=None, **given):
    p = _read('bybit', config, given, ('api_key', 'api_secret'))
    from nautilus_trader.adapters import bybit as venue
    from nautilus_trader.model import AccountId
    kinds = ('LINEAR', 'SPOT', 'INVERSE')

    def build(symbols):
        found = sorted({s.rpartition('-')[2] for s in symbols}) or ['LINEAR']
        shared = dict(product_types=[getattr(venue.BybitProductType, name) for name in found],
                      api_key=p['credentials']['api_key'], api_secret=p['credentials']['api_secret'],
                      environment=venue.BybitEnvironment.DEMO if p['demo'] else venue.BybitEnvironment.MAINNET)
        return _node('BYBIT', venue.BybitDataClientConfig(**shared),
                     venue.BybitExecutionClientConfig(account_id=AccountId(f'BYBIT-{p["account"]}'), **shared))

    return _crypto('bybit', 'BYBIT', 'BTCUSDT-LINEAR、BTCUSDT-SPOT、BTCUSD-INVERSE',
                   lambda s: s.rpartition('-')[2] in kinds and '-' in s, build, venue.BybitDataClientFactory(),
                   venue.BybitExecutionClientFactory(), p['account'])


def okx(config=None, **given):
    p = _read('okx', config, given, ('api_key', 'api_secret', 'passphrase'))
    from nautilus_trader.adapters import okx as venue
    from nautilus_trader.model import AccountId

    def product(symbol):      # BTC-USDT spot, BTC-USDT-SWAP, BTC-USD-250328 futures
        tail = symbol.rpartition('-')[2]
        return 'SWAP' if tail == 'SWAP' else 'FUTURES' if tail.isdigit() else 'SPOT'

    def build(symbols):
        found = sorted({product(s) for s in symbols}) or ['SPOT']
        shared = dict(instrument_types=[getattr(venue.OKXInstrumentType, name) for name in found],
                      api_key=p['credentials']['api_key'], api_secret=p['credentials']['api_secret'],
                      api_passphrase=p['credentials']['passphrase'],
                      environment=venue.OKXEnvironment.DEMO if p['demo'] else venue.OKXEnvironment.LIVE)
        return _node('OKX', venue.OKXDataClientConfig(**shared),
                     venue.OKXExecutionClientConfig(account_id=AccountId(f'OKX-{p["account"]}'), **shared))

    return _crypto('okx', 'OKX', 'BTC-USDT-SWAP、BTC-USDT', lambda s: '-' in s, build,
                   venue.OKXDataClientFactory(), venue.OKXExecutionClientFactory(), p['account'])


BUILTIN = {'ibkr': ibkr, 'binance': binance, 'bybit': bybit, 'okx': okx}
