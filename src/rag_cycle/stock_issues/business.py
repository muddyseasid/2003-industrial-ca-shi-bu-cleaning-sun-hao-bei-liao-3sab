from math import ceil, floor
from ..settings import SPEC

PACK = 5


def demand(y, limit):
    """Whole packs justified by one credible prediction."""
    return int(ceil(max(0.0, y) / PACK) * PACK) if y >= limit else 0


def thin_material(signals):
    """Physical signature of thin stock sent through repeated washing."""
    _, _, c, d = signals
    return c > .82 and d < .35


def normalized(readings):
    return tuple((value - low) / (high - low)
                 for value, (low, high) in zip(readings, SPEC['ranges']))


def issue_ceiling(weighings, stock=None):
    """Largest whole-pack quantity allowed by *every* credible pending weighing.

    The issued amount may not exceed any single pending weight, nor the batch's
    physical on-hand inventory. Rounded down to complete packs.
    """
    limits = [weighing[0] for weighing in weighings if weighing]
    if stock is not None:
        limits.append(stock)
    if not limits:
        return 0
    return int(floor(max(0.0, min(limits)) / PACK) * PACK)


def evaluate(row, signals, y, limit, slack):
    a, b, c, d = signals
    quantity = ceil(y / PACK) * PACK
    if quantity > row.readings[0]:
        return y, quantity, '人工称重', '整包超过实际重量'
    if thin_material(signals):
        return y, quantity, '复核纤维损耗', '薄料重复翻洗'
    return y, demand(y, limit), '增加整包返还备料', None


def conservative(weighings, predictions, limit, stock=None):
    """Size a contested batch from every credible reading at once.

    At least one credentialed reading says the batch needs material, so the
    confident first pack leaves for the shift: take the smallest whole-pack
    demand any reading that clears the threshold supports. That amount is capped
    by every pending weight and the batch inventory, so it cannot overdraw
    other owners.
    """
    ceiling = issue_ceiling(weighings, stock)
    clearing = [prediction for prediction in predictions if prediction >= limit]
    # Report the reading that sized the request so the basis is auditable.
    value = min(clearing) if clearing else (min(predictions) if predictions else 0.0)
    if ceiling <= 0:
        return value, 0, '人工称重', '整包超过实际重量或库存不足'
    if any(thin_material(normalized(weighing)) for weighing in weighings):
        return value, 0, '复核纤维损耗', '薄料重复翻洗'
    requested = min((demand(prediction, limit) for prediction in clearing), default=0)
    requested = min(requested, ceiling)
    route = '同批称重冲突，保守整包备料' if len(set(weighings)) > 1 else '增加整包返还备料'
    return value, requested, route, None
