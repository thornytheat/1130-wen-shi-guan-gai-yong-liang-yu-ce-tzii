"""历史配水与计量对账。

棚日标签规则：
- 足量实灌（计量达到计划量）作为需水实值；
- 限水实灌只作为需水下限，不得直接当作需水；
- 计量单同修订冲突、表计倒退或同日多单互相矛盾的棚日退出拟合；
- 晚于试算日入账的计量记录不参与回放。
"""
from collections import defaultdict
from dataclasses import dataclass
from math import fsum

FULL = "足量实灌"
LIMITED = "限水实灌"
CONFLICT = "账目冲突"
UNMETERED = "缺少计量"

# 与农事账目授权容差保持同一量级
FULL_TOLERANCE = 0.08


@dataclass(frozen=True, slots=True)
class ReconciledDay:
    zone: str
    crop: str
    day: int
    moisture: float
    solar: float
    temp: float
    humidity: float
    planned_l: float
    actual_l: float
    lower_l: float
    probe_count: int
    published_day: int
    status: str
    note: str

    @property
    def water(self):
        """拟合标签：足量日为实值，限水日为下限。"""
        return self.actual_l if self.status == FULL else self.lower_l

    def features(self):
        return (self.moisture, self.solar, self.temp, 1 - self.humidity)

    def evidence(self):
        return {
            "棚区": self.zone,
            "作物": self.crop,
            "业务日": self.day,
            "计划供水（升）": round(self.planned_l, 1),
            "计量供水（升）": None if self.status != FULL else round(self.actual_l, 1),
            "需水标签（升）": round(self.water, 1),
            "标签性质": self.status,
            "说明": self.note,
        }


def _slip_conflicts(slips):
    """返回存在账目冲突的 (ticket) 与倒退表计的 (zone, day) 集合。"""
    by_ticket = defaultdict(list)
    for slip in slips:
        by_ticket[slip.ticket].append(slip)
    duplicate_tickets = {ticket for ticket, group in by_ticket.items()
                         if len({x.revision for x in group}) == 1 and len(group) > 1}
    rollback_keys = {(s.zone, s.day) for s in slips if s.delivered_l < 0}
    return duplicate_tickets, rollback_keys


def reconcile(roots, slips, *, asof, tolerance=FULL_TOLERANCE):
    """按棚日把根区聚合记录与计量单对账。

    只接受业务日与发布日均早于 asof 的计量单，晚到记录不进入回放。
    """
    if not 0 < tolerance < 1:
        raise ValueError("TOLERANCE_RANGE")
    visible = [s for s in slips if s.day < asof and s.published_day < asof]
    duplicate_tickets, rollback_keys = _slip_conflicts(visible)

    slips_by_day = defaultdict(list)
    for slip in visible:
        slips_by_day[(slip.zone, slip.day)].append(slip)

    reconciled = []
    dropped = []
    for row in sorted(roots, key=lambda item: (item.day, item.zone)):
        key = (row.zone, row.day)
        day_slips = slips_by_day.get(key, ())
        if not day_slips:
            dropped.append({"zone": row.zone, "day": row.day, "reason": UNMETERED})
            continue
        if key in rollback_keys or any(s.ticket in duplicate_tickets for s in day_slips):
            dropped.append({"zone": row.zone, "day": row.day, "reason": CONFLICT})
            continue

        # 同一棚日多张合法计量单按累计量差求和（不同票号代表多次灌溉）
        metered = fsum(s.delivered_l for s in day_slips)
        if metered < 0:
            dropped.append({"zone": row.zone, "day": row.day, "reason": CONFLICT})
            continue
        planned = row.water
        if metered + 1e-9 >= planned * (1 - tolerance):
            status, note = FULL, "计量达到计划量，实灌作需水实值"
            actual, lower = metered, metered
        else:
            status, note = LIMITED, "高光限水日，实灌仅作需水下限"
            actual, lower = float("nan"), metered
        reconciled.append(ReconciledDay(
            zone=row.zone, crop=row.crop, day=row.day,
            moisture=row.moisture, solar=row.solar, temp=row.temp,
            humidity=row.humidity, planned_l=planned, actual_l=actual,
            lower_l=lower, probe_count=row.probe_count,
            published_day=row.published_day, status=status, note=note,
        ))
    return tuple(reconciled), tuple(dropped)


def full_supply_examples(rows):
    """仅足量实值进入回归拟合与残差区间校准。"""
    return [(row.features(), row.actual_l) for row in rows if row.status == FULL]


def count_by_status(rows):
    counts = defaultdict(int)
    for row in rows:
        counts[row.status] += 1
    return dict(sorted(counts.items()))
