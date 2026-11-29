from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import math

from ..settings import SPEC


def instant(value):
    if not isinstance(value, str):
        raise ValueError('时间必须包含时区')
    point = datetime.fromisoformat(value)
    if point.tzinfo is None:
        raise ValueError('时间必须包含时区')
    return point.astimezone(timezone.utc)


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('读数必须为有限数值')
    return float(value)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def signature(value):
    return sha256(canonical(value).encode()).hexdigest()


from .contracts import Record


def required_text(source, key):
    value = source[key]
    if not isinstance(value, str) or not value.strip() or len(value) > 60:
        raise ValueError(f'{key} 必须为 1–60 个字符')
    return value.strip()


def decode(source):
    if not isinstance(source, dict):
        raise ValueError('记录必须是对象')
    observed = instant(source['observed'])
    received = instant(source['received'])
    if received < observed:
        raise ValueError('收单时间早于观测时间')
    values = source['readings']
    if not isinstance(values, list) or len(values) != len(SPEC['features']):
        raise ValueError('读数维度不匹配')
    readings = tuple(finite(item) for item in values)
    for value, (low, high) in zip(readings, SPEC['ranges']):
        if not low <= value <= high:
            raise ValueError('现场读数超出设备量程')
    actual = source.get('actual')
    verified = source.get('verified')
    if (actual is None) != (verified is None):
        raise ValueError('实绩与实绩确认时间应成对送达')
    if verified is not None:
        verified = instant(verified)
        actual = finite(actual)
        if verified < received or actual < 0:
            raise ValueError('实绩时间或数值无效')
        if SPEC['kind'] == 'probability' and actual not in (0, 1):
            raise ValueError('风险结果必须为二元标签')
    zone = required_text(source, 'zone')
    revision = source['revision']
    if type(revision) is not int or revision < 1:
        raise ValueError('修订号必须为正整数')
    reweigh = source.get('reweigh', source.get('late_reweigh', False))
    if not isinstance(reweigh, bool):
        raise ValueError('复称标记必须为布尔值')
    stock = source.get('stock')
    if stock is not None:
        stock = finite(stock)
        if stock < 0:
            raise ValueError('实盘库存不能为负数')
    return Record(required_text(source, 'ticket'), required_text(source, 'group'), zone,
                  observed, received, readings, actual, verified, revision,
                  disputed=False, reweighed=reweigh, stock=stock)


def _conservative(weighings):
    """One canonical weighing per ticket: least material first, then stable tuple order."""
    return min(weighings, key=lambda weight: (weight[0], weight))


def _merge_same_batch(ticket, variants, diagnostics):
    """Same batch, same revision, several credible records: keep every weighing.

    Weighing conflicts keep every reading for conservative planning. A label is
    admissible only when all copies agree and no weighing is contested; otherwise
    the label is withheld from the record so it can never reach training.
    """
    base = variants[0]
    weighings = tuple(sorted({row.readings for row in variants}))
    truths = {(row.actual, row.verified) for row in variants}
    contested_weight = len(weighings) > 1
    contested_label = len(truths) > 1
    # Keep an agreed truth for readback, but a disputed record is never trained.
    actual, verified = (None, None) if contested_label else next(iter(truths))
    stocks = [row.stock for row in variants if row.stock is not None]
    reweighed = any(row.reweighed for row in variants)
    merged = replace(base, readings=_conservative(weighings), alternatives=weighings,
                     actual=actual, verified=verified,
                     disputed=contested_weight or contested_label,
                     reweighed=reweighed,
                     stock=min(stocks) if stocks else None)
    diagnostics.append({'ticket': ticket,
                        'reason': '同批称重冲突' if contested_weight and not reweighed else
                                  '晚到复称' if reweighed else '同批实绩冲突',
                        'weighings': len(weighings), 'label_retained': actual is not None})
    return merged


def snapshot(rows, cutoff):
    """A conflicting final revision quarantines the ticket. A later receipt cannot hide the earlier version.

    Same-batch weighing conflicts are not discarded: all credible readings stay on
    the record for conservative planning, while any disputed label is withheld.
    Late re-weigh records only refresh a still-pending arrangement.
    """
    candidates = defaultdict(list)
    late = []
    diagnostics = []
    for line, payload in enumerate(rows, start=1):
        try:
            row = decode(payload)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            diagnostics.append({'line': line, 'reason': '无效证据', 'detail': str(exc)})
            continue
        if row.received > cutoff:
            if row.reweighed:
                # Re-weigh evidence is late by nature; it can only revise a pending plan.
                late.append(replace(row, actual=None, verified=None))
                diagnostics.append({'ticket': row.ticket, 'reason': '晚到复称'})
            else:
                diagnostics.append({'ticket': row.ticket, 'reason': '收单晚于截点'})
            continue
        if row.verified and row.verified > cutoff:
            # A future confirmation is not evidence at this cutoff; keep everything else.
            row = replace(row, actual=None, verified=None)
        candidates[row.ticket].append(row)
    selected = []
    for ticket, revisions in sorted(candidates.items()):
        latest = max(row.revision for row in revisions)
        distinct = list(dict.fromkeys(row for row in revisions if row.revision == latest))
        if len(distinct) == 1:
            selected.append(distinct[0])
            continue
        base = distinct[0]
        # Same batch = same group and zone; a repeated weighing may carry its own
        # observation minute. A zone mismatch is a genuine conflict, not a reweigh.
        if all(row.group == base.group and row.zone == base.zone for row in distinct):
            selected.append(_merge_same_batch(ticket, distinct, diagnostics))
        else:
            diagnostics.append({'ticket': ticket, 'reason': '同修订号证据冲突'})
    by_ticket = {row.ticket: row for row in selected}
    for row in late:
        original = by_ticket.get(row.ticket)
        if original is None:
            diagnostics.append({'ticket': row.ticket, 'reason': '复称缺少原始记录'})
            continue
        if original.actual is not None:
            diagnostics.append({'ticket': row.ticket, 'reason': '复称对象已确认，未改动实绩'})
            continue
        if (row.group, row.zone) != (original.group, original.zone):
            diagnostics.append({'ticket': row.ticket, 'reason': '复称与原始批次不符'})
            continue
        weighings = tuple(sorted({*original.weighings, row.readings}))
        stocks = [value for value in (original.stock, row.stock) if value is not None]
        by_ticket[row.ticket] = replace(
            original, readings=_conservative(weighings), alternatives=weighings,
            disputed=len(weighings) > 1 or original.disputed, reweighed=True,
            stock=min(stocks) if stocks else None)
    return [by_ticket[row.ticket] for row in selected], diagnostics



def batch_stock(inventory):
    """Physical on-hand inventory (kg), keyed by ticket line or batch group."""
    if inventory is None:
        return {}
    if not isinstance(inventory, dict):
        raise ValueError('实盘库存须按单号映射')
    stock = {}
    for ticket, value in inventory.items():
        if not isinstance(ticket, str) or not ticket.strip():
            raise ValueError('实盘库存单号无效')
        amount = finite(value)
        if amount < 0:
            raise ValueError('实盘库存不能为负数')
        stock[ticket.strip()] = amount
    return stock


def apply_stock(row, stocks):
    """Declared on-hand inventory is authoritative; ticket line wins over batch line."""
    if row.ticket in stocks:
        return replace(row, stock=stocks[row.ticket])
    if row.group in stocks:
        return replace(row, stock=stocks[row.group])
    return row


def read_fixture():
    location = Path(__file__).resolve().parents[3] / 'sample_data' / 'shift.json'
    return json.loads(location.read_text(encoding='utf-8'))
