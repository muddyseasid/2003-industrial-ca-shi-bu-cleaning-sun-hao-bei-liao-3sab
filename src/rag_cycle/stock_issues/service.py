from dataclasses import dataclass, replace

from ..settings import SPEC
from ..mass_regression.service import predict
from .allocation import choose, group
from .business import conservative, evaluate, issue_ceiling, normalized


@dataclass(frozen=True)
class Candidate:
    ticket: str
    group: str
    zone: str
    value: float
    raw: tuple[float, ...]
    score: float
    requested: int
    route: str
    held: str | None
    novelty: str | None
    weighings: tuple[tuple[float, ...], ...] = ()
    disputed: bool = False
    reweighed: bool = False
    ceiling: int | None = None
    predictions: tuple[float, ...] = ()

    @property
    def eligible(self):
        return not self.held and self.requested > 0


def _variants(row):
    return row.weighings if row.weighings else (row.readings,)


def wanted(row, model, limit, slack):
    """Predict from every credible reading; size conservatively, prioritise confidently."""
    weighings = _variants(row)
    outcomes = [predict(model, replace(row, readings=weighing)) for weighing in weighings]
    result = min(outcomes, key=lambda item: (item.value, item.distance))
    predictions = tuple(item.value for item in outcomes)
    ceiling = issue_ceiling(weighings, row.stock)
    if row.disputed:
        value, requested, route, held = conservative(weighings, predictions, limit, row.stock)
        value = round(value, 6)
        # Rank by the strongest credible reading so a confident first pack still
        # reaches shift start; the issued amount stays at the conservative size.
        score = round(max(predictions), 6) if predictions else 0.0
    else:
        _, requested, route, held = evaluate(row, normalized(row.readings), result.value, limit, slack or 0)
        value = result.value
        score = value
        # A declared batch inventory always caps the issue, even for a lone reading.
        if row.stock is not None:
            requested = min(int(requested), issue_ceiling(weighings, row.stock))
    # An uncertainty in any credible reading keeps the batch off the shift.
    novelty = next((item.novelty for item in outcomes if item.novelty), None)
    if novelty and not held:
        held = novelty
    return Candidate(row.ticket, row.group, row.zone, value, row.readings,
                     score, int(requested), route, held, novelty,
                     tuple(weighings), row.disputed, row.reweighed, ceiling, predictions)


def assemble(rows, model, capacity, limit, slack):
    candidates = [wanted(row, model, limit, slack) for row in rows]
    notes = {}
    if SPEC['code'] in {'2007', '2009'}:
        grouped = group(candidates, 'group')
        for row in candidates:
            members = grouped[row.group]
            if len(members) != 2 or any(member.held for member in members):
                notes[row.ticket] = '同组证据不完整或仍有异常'
        candidates = [replace(row, held=row.held or notes.get(row.ticket)) for row in candidates]
    decision = choose(candidates, capacity)
    if isinstance(decision, tuple):
        approved, notes = decision
    else:
        approved = decision
    overhead = 2 * len({row.group for row in candidates if approved.get(row.ticket)}) if SPEC['code'] == '2013' else 0
    if any(qty < 0 for qty in approved.values()) or sum(approved.values()) + overhead > capacity:
        raise RuntimeError('计划超出本班额度')
    output = []
    for row in sorted(candidates, key=lambda item: (-item.score, item.ticket)):
        qty = approved.get(row.ticket, 0)
        if qty and (not row.eligible or qty > row.requested):
            raise RuntimeError('业务规则发出了无效资源')
        status = '已分流' if notes.get(row.ticket) and not row.held and not qty else '复核' if row.held else ('已安排' if qty else ('等候' if row.requested else '观察'))
        reason = row.held or notes.get(row.ticket) or (row.route if qty else ('能力不足或组合约束未满足' if row.requested else '当前无需调度'))
        output.append({'ticket': row.ticket, 'zone': row.zone, 'group': row.group, 'status': status,
                       'prediction': row.value, 'score': row.score, 'requested': row.requested,
                       'units': qty, 'reason': reason, 'readings': list(row.raw), 'route': row.route,
                       'weighings': [list(weighing) for weighing in row.weighings],
                       'predictions': list(row.predictions),
                       'disputed': row.disputed, 'reweighed': row.reweighed, 'ceiling': row.ceiling})
    return output
