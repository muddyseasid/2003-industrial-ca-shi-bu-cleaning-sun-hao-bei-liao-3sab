from copy import deepcopy
from datetime import timedelta
import json

from rag_cycle.laundry_intake.service import snapshot
from rag_cycle.loss_backtest.service import split_samples
from rag_cycle.stock_issues.business import conservative, demand, issue_ceiling
from rag_cycle.stock_issues.service import wanted
from rag_cycle.workbench import Workbench


def contested(sample, spread):
    first = dict(sample, readings=[sample['readings'][0], *sample['readings'][1:]])
    second = dict(sample, readings=[sample['readings'][0] + spread, *sample['readings'][1:]])
    return first, second


def test_same_batch_conflict_keeps_every_weighing(bench, sample):
    first, second = contested(sample, 40)
    rows, diagnostics = snapshot([first, second], bench.cutoff)
    assert len(rows) == 1
    row = rows[0]
    assert row.disputed and len(row.weighings) == 2
    assert row.actual is None and row.verified is None
    assert diagnostics[0]['reason'] == '同批称重冲突'


def labeled_source(row):
    return {'ticket': row.ticket, 'group': row.group, 'zone': row.zone,
            'observed': row.observed.isoformat(), 'received': row.received.isoformat(),
            'readings': list(row.readings), 'actual': row.actual,
            'verified': row.verified.isoformat(), 'revision': row.revision}


def test_disputed_label_never_enters_training(bench):
    base = labeled_source(bench.split.train[0])
    first = dict(base)
    second = dict(base, readings=[base['readings'][0] + 40, *base['readings'][1:]])
    rows, _ = snapshot([first, second], bench.cutoff)
    split = split_samples(rows, bench.cutoff)
    assert not split.train and not split.audit and not split.pending
    assert split.purged == tuple(rows)
    # The agreed truth stays readable on the record for evidence review.
    assert rows[0].actual == base['actual'] and rows[0].disputed


def test_conflicting_truth_on_conflict_is_withheld(bench):
    base = labeled_source(bench.split.train[0])
    first = dict(base)
    second = dict(base, readings=[base['readings'][0] + 40, *base['readings'][1:]],
                  actual=base['actual'] + 5)
    row = snapshot([first, second], bench.cutoff)[0][0]
    assert row.disputed and row.actual is None


def test_identical_label_on_conflict_is_still_withheld(bench):
    base = labeled_source(bench.split.train[0])
    first = dict(base)
    second = dict(base, readings=[base['readings'][0] + 30, *base['readings'][1:]])
    row = snapshot([first, second], bench.cutoff)[0][0]
    assert row.disputed and row.actual == base['actual']
    assert not split_samples((row,), bench.cutoff).train


def test_conflict_on_different_batch_still_quarantines(bench, sample):
    first, second = contested(sample, 40)
    second['group'] = '另一批'
    rows, diagnostics = snapshot([first, second], bench.cutoff)
    assert not rows and diagnostics[0]['reason'] == '同修订号证据冲突'


def test_late_reweigh_only_changes_pending_plan(bench, sample):
    late = dict(sample, revision=2, reweigh=True,
                received=(bench.cutoff + timedelta(minutes=1)).isoformat(),
                readings=[sample['readings'][0] - 20, *sample['readings'][1:]])
    rows, diagnostics = snapshot([sample, late], bench.cutoff)
    assert len(rows) == 1 and rows[0].reweighed
    assert sample['readings'][0] - 20 in {weight[0] for weight in rows[0].weighings}
    assert any(item['reason'] == '晚到复称' for item in diagnostics)


def test_late_reweigh_cannot_touch_a_confirmed_label(bench):
    confirmed = next(row for row in bench.rows if row.actual is not None)
    source = {'ticket': confirmed.ticket, 'group': confirmed.group, 'zone': confirmed.zone,
              'observed': confirmed.observed.isoformat(), 'received': confirmed.received.isoformat(),
              'readings': list(confirmed.readings), 'actual': confirmed.actual,
              'verified': confirmed.verified.isoformat(), 'revision': confirmed.revision}
    late = dict(source, actual=None, verified=None, revision=99, reweigh=True,
                received=(bench.cutoff + timedelta(minutes=1)).isoformat())
    rows, diagnostics = snapshot([source, late], bench.cutoff)
    assert rows[0].actual == confirmed.actual and not rows[0].reweighed
    assert any(item['reason'] == '复称对象已确认，未改动实绩' for item in diagnostics)


def test_issue_ceiling_respects_every_weight_and_stock():
    weighings = ((40.0, .1, 1, 100), (26.0, .1, 1, 100))
    assert issue_ceiling(weighings) == 25
    assert issue_ceiling(weighings, stock=12) == 10
    assert issue_ceiling(((140.0, .1, 1, 100),), stock=9) == 5


def test_conservative_takes_smallest_supported_pack():
    predictions = [15.2, 12.1, 19.9]
    weighings = ((90.0, .1, 1, 100),) * 3
    value, units, route, held = conservative(weighings, predictions, limit=11.0)
    assert units == demand(12.1, 11.0) == 15 and value == 12.1
    assert route == '增加整包返还备料' and held is None
    conflicting = ((90.0, .1, 1, 100), (60.0, .1, 1, 100))
    _, units, route, _ = conservative(conflicting, predictions[:2], limit=11.0)
    assert units == 15 and '冲突' in route


def test_confident_first_pack_still_ships_when_a_reading_falls_short():
    # One credible reading clears the threshold, another does not: the confident
    # first pack must still leave for the shift.
    weighings = ((120.0, .1, 1, 100), (40.0, .1, 1, 100))
    value, units, route, held = conservative(weighings, [16.0, 9.5], limit=11.0)
    assert units == 20 and held is None
    # If no reading clears the threshold, nothing is requested.
    _, units, _, _ = conservative(weighings, [9.5, 8.0], limit=11.0)
    assert units == 0


def test_conservative_holds_when_stock_cannot_supply_a_pack():
    value, units, route, held = conservative(((4.0, .1, 1, 100),), [15.0], limit=11.0)
    assert units == 0 and held == '整包超过实际重量或库存不足'


def test_disputed_batch_never_exceeds_any_pending_weight(bench, sample):
    first, second = contested(sample, 55)
    row = snapshot([first, second], bench.cutoff)[0][0]
    candidate = wanted(row, bench.model, 11.0, bench.slack)
    assert candidate.disputed and candidate.requested <= min(w[0] for w in row.weighings)


def test_fixture_ships_its_contested_batch_conservatively(bench):
    plan, _ = bench.preview()
    row = next(r for r in plan['rows'] if r['ticket'] == '2003-220')
    assert row['disputed'] and len(row['weighings']) == 2
    assert row['units'] <= int(min(w[0] for w in row['weighings']) // 5 * 5)
    assert row['ceiling'] == 60
    assert any(e.get('ticket') == '2003-220' and e['reason'] == '同批称重冲突'
               for e in bench.exceptions)


def test_reweigh_refreshes_pending_arrangement_without_retraining(bench):
    payload = deepcopy(bench.payload)
    pending = next(row for row in payload['tickets']
                   if row['ticket'] == bench.split.pending[0].ticket)
    pending_rows = [row for row in payload['tickets'] if row['ticket'] == pending['ticket']]
    before = Workbench(payload)
    assert before.audit['training_identity'] == bench.audit['training_identity']
    late = dict(pending_rows[0], reweigh=True, revision=pending.get('revision', 1) + 1,
                received=(bench.cutoff + timedelta(minutes=5)).isoformat(),
                readings=[pending['readings'][0] - 10, *pending['readings'][1:]])
    payload['tickets'].append(late)
    after = Workbench(payload)
    assert after.audit['training_identity'] == bench.audit['training_identity']
    changed = next(row for row in after.split.pending if row.ticket == pending['ticket'])
    assert changed.reweighed
    # The original arrangement is still readable from the untouched source row.
    original = next(row for row in before.split.pending if row.ticket == pending['ticket'])
    assert original.readings != changed.readings


def test_late_reweigh_keeps_receipt_evidence(bench, tmp_path):
    """A re-weigh refreshes only the pending plan; an issued receipt keeps its old basis."""
    from rag_cycle.return_register.service import Register
    plan, key = bench.preview()
    register = Register(tmp_path / 'receipts.sqlite3')
    receipt, created = register.commit(plan, key, None, '交班甲')
    assert created
    payload = deepcopy(bench.payload)
    source = next(row for row in payload['tickets']
                  if row['ticket'] == next(r['ticket'] for r in plan['rows'] if r['units']))
    late = dict(source, reweigh=True, revision=source['revision'] + 1,
                received=(bench.cutoff + timedelta(minutes=5)).isoformat())
    payload['tickets'].append(late)
    refreshed, _ = Workbench(payload).preview(capacity=plan['capacity'])
    assert refreshed['source_hash'] != plan['source_hash']
    stored = register.lookup(key)
    assert stored.plan['source_hash'] == plan['source_hash']
    assert next(r for r in stored.plan['rows'] if r['ticket'] == source['ticket'])['prediction'] \
        == next(r for r in plan['rows'] if r['ticket'] == source['ticket'])['prediction']


def test_plan_units_never_exceed_any_weighing_or_stock(bench):
    plan, _ = bench.preview()
    for row in plan['rows']:
        # Issued packs may not exceed the limit implied by any credible weight.
        for weighing in row['weighings']:
            assert row['units'] <= int(weighing[0] // 5 * 5)
        if row['ceiling'] is not None:
            assert row['units'] <= row['ceiling']


def test_inventory_caps_disputed_issue():
    payload = deepcopy(Workbench.fixture().payload)
    high = next(row for row in payload['tickets']
                if row['actual'] is None and row['readings'][0] > 100)
    twin = json.loads(json.dumps(high))
    twin['readings'][0] = high['readings'][0] - 20
    payload['tickets'].extend([high, twin])
    payload['inventory'] = {high['ticket']: 12}
    plan, _ = Workbench(payload).preview()
    row = next(r for r in plan['rows'] if r['ticket'] == high['ticket'])
    assert row['disputed'] and row['requested'] <= 10 and row['units'] <= 10

