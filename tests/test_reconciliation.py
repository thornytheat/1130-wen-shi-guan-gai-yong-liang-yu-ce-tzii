"""历史配水与计量对账规则测试。

规则：
- 足量实灌作需水实值，限水实灌只作下限，账目冲突棚日退出拟合；
- 晚到计量不进入入账前回放；
- 残差区间只用足量实值校准，足量样本不足则作物暂停自动配水。
"""
import pytest

from greenhouse.rootzone_history.analysis import RootVector
from greenhouse.watering_ledger.contracts import WaterSlip
from greenhouse.evapotranspiration.reconciliation import (
    FULL, LIMITED, CONFLICT, UNMETERED,
    reconcile, full_supply_examples, count_by_status,
)
from greenhouse.evapotranspiration.analysis import train
from greenhouse.evapotranspiration.forecast_audit import backtest, benchmark_choice, summarize


def vector(zone, day, crop="黄瓜", water=500.0, solar=18.0, pub=None):
    return RootVector(zone, day, crop, 0.32, solar, 21.0, 0.55, water, 2,
                      pub if pub is not None else day)


def slip(zone, day, delivered, *, ticket=None, revision=1, pub=None, opening=100.0):
    return WaterSlip(
        ticket or f"T-{zone}-{day}", zone, "西渠", opening,
        round(opening + delivered, 3), 480, revision, day,
        pub if pub is not None else day,
    )


def test_full_supply_volume_becomes_actual_demand():
    row = vector("棚-01", 1, water=600)
    reconciled, dropped = reconcile([row], [slip("棚-01", 1, 600)], asof=2)
    assert not dropped
    record, = reconciled
    assert record.status == FULL
    assert record.actual_l == 600 and record.water == 600
    assert full_supply_examples(reconciled) == [(record.features(), 600)]


def test_restricted_day_is_kept_as_lower_bound_not_demand():
    # 高光限水日：实灌只有计划的 55%，丢掉会漏掉最缺水工况
    row = vector("棚-04", 4, water=1000, solar=32)
    reconciled, dropped = reconcile([row], [slip("棚-04", 4, 550)], asof=5)
    assert not dropped
    record, = reconciled
    assert record.status == LIMITED
    assert record.lower_l == 550
    assert record.water == 550  # 限水标签是下限
    assert full_supply_examples(reconciled) == []  # 不进回归拟合
    assert record.evidence()["计量供水（升）"] is None


def test_tolerance_boundary_matches_ledger_allowance():
    exact = reconcile([vector("B", 1, water=100)], [slip("B", 1, 92)], asof=2)[0]
    short = reconcile([vector("C", 1, water=100)], [slip("C", 1, 91.9)], asof=2)[0]
    assert exact[0].status == FULL
    assert short[0].status == LIMITED


def test_duplicate_same_revision_slip_evicts_zone_day():
    roots = [vector("棚-07", 12, water=700)]
    slips = [slip("棚-07", 12, 700, ticket="C5"),
             slip("棚-07", 12, 280, ticket="C5", opening=2000)]
    reconciled, dropped = reconcile(roots, slips, asof=13)
    assert not reconciled
    assert dropped == ({"zone": "棚-07", "day": 12, "reason": CONFLICT},)


def test_meter_rollback_is_a_ledger_conflict():
    roots = [vector("棚-11", 8, water=400)]
    bad = WaterSlip("RB", "棚-11", "西渠", 500, 420, 480, 1, 8, 8)
    reconciled, dropped = reconcile(roots, [bad], asof=9)
    assert not reconciled
    assert dropped[0]["reason"] == CONFLICT


def test_unmetered_zone_day_does_not_enter_fit():
    row = vector("棚-02", 3)
    reconciled, dropped = reconcile([row], [], asof=4)
    assert not reconciled
    assert dropped == ({"zone": "棚-02", "day": 3, "reason": UNMETERED},)


def test_late_published_slip_is_hidden_before_booking_day():
    row = vector("棚-09", 15)
    late = slip("棚-09", 15, 500, pub=28)
    before, drops_before = reconcile([row], [late], asof=28)
    assert not before and drops_before[0]["reason"] == UNMETERED
    after, _ = reconcile([row], [late], asof=29)
    assert after[0].status == FULL


def test_multiple_slips_same_day_accumulate_when_distinct_tickets():
    row = vector("棚-05", 6, water=100)
    slips = [slip("棚-05", 6, 60, ticket="M1"),
             slip("棚-05", 6, 40, ticket="M2")]
    reconciled, _ = reconcile([row], slips, asof=7)
    assert reconciled[0].status == FULL
    assert reconciled[0].actual_l == 100


def test_reconcile_rejects_invalid_tolerance():
    with pytest.raises(ValueError, match="TOLERANCE"):
        reconcile([vector("A", 1)], [], asof=2, tolerance=1)


def test_full_supply_threshold_suspends_undersized_crop():
    roots = [vector("A", d, crop="草莓", water=500 + d) for d in range(1, 8)]
    slips = [slip("A", d, 500 + d) for d in (1, 2, 3)]  # 仅 3 个足量日
    slips.append(slip("A", 4, 120))                      # 限水
    reconciled, _ = reconcile(roots, slips, asof=8)
    assert count_by_status(reconciled)[FULL] == 3
    with pytest.raises(ValueError, match="NEEDS_HISTORY"):
        train(full_supply_examples(reconciled))


def _history_with_restricted_day():
    roots = []
    for day in range(1, 13):
        roots.append(vector("西-1", day, crop="黄瓜", water=500 + day * 5, solar=15 + day % 4))
        roots.append(vector("西-2", day, crop="黄瓜", water=480 + day * 5, solar=15 + day % 4))
    slips = []
    for row in roots:
        if row.zone == "西-1" and row.day == 6:
            slips.append(slip(row.zone, row.day, row.water * 0.5))  # 限水日
        else:
            slips.append(slip(row.zone, row.day, row.water))
    return roots, slips


def test_backtest_marks_restricted_day_as_lower_bound_trial():
    roots, slips = _history_with_restricted_day()
    trials = backtest(roots, boundary=13, days=10, penalty=1, slips=slips)
    limited = [t for t in trials if t.label_status == LIMITED]
    assert len(limited) == 1
    trial = limited[0]
    assert (trial.zone, trial.day) == ("西-1", 6)
    assert trial.lower_bound == pytest.approx((500 + 6 * 5) * 0.5)
    import math
    assert math.isnan(trial.actual)
    assert trial.public()["实际（升）"] is None
    # 限水日不进误差指标
    summary, = summarize(trials)
    assert summary["回放行"] == len(trials) - 1
    assert summary["限水下限行"] == 1


def test_backtest_without_slips_keeps_legacy_full_supply_path():
    roots, _ = _history_with_restricted_day()
    trials = backtest(roots, boundary=13, days=6, penalty=1)
    assert trials and all(t.label_status == FULL for t in trials)


def test_late_slip_does_not_change_replay_before_booking():
    roots, slips = _history_with_restricted_day()
    late = slip("西-2", 5, roots[9].water, pub=12)
    with_late = list(slips) + [late]
    before = backtest(roots, boundary=12, days=8, penalty=1, slips=slips)
    after = backtest(roots, boundary=12, days=8, penalty=1, slips=with_late)
    assert [t.public() for t in before] == [t.public() for t in after]


def test_tuning_curve_counts_only_scored_full_supply_rows():
    roots, slips = _history_with_restricted_day()
    spec = {"candidates": [0.5, 2.0], "cutoff": 12, "days": 9, "default": 1.0}
    penalty, curve = benchmark_choice(roots, spec, slips=slips)
    assert penalty in spec["candidates"]
    assert all(row["限水下限行"] >= 1 for row in curve)
    assert all(row["回放量"] > 0 for row in curve)


def test_conflicting_zone_day_never_appears_in_replay():
    roots, slips = _history_with_restricted_day()
    slips.append(slip("西-1", 7, 999, ticket="DUP"))
    slips.append(slip("西-1", 7, 100, ticket="DUP"))
    trials = backtest(roots, boundary=13, days=10, penalty=1, slips=slips)
    assert not any(t.zone == "西-1" and t.day == 7 for t in trials)
