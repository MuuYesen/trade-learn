"""Read public framework cache on its owning thread; never query a broker."""
from decimal import Decimal
import math


def public_value(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError('non-finite public numeric value')
        return format(value, 'f')
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('non-finite public numeric value')
        # Do not introduce additional binary-float conversions.
        return str(value)
    if isinstance(value, dict):
        return {str(k): public_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [public_value(v) for v in value]
    if hasattr(value, 'as_decimal'):
        return public_value(value.as_decimal())
    if hasattr(value, 'code'):
        return str(value.code)
    if hasattr(value, 'name'):
        return str(value.name)
    return str(value)


def public_fields(value, names):
    return {name: public_value(getattr(value, name, None)) for name in names}
