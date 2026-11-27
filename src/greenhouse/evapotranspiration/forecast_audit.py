from collections import defaultdict
from dataclasses import dataclass
from math import fsum, isnan
from statistics import median

from .analysis import forecast, train
from .reconciliation import FULL, LIMITED, reconcile


@dataclass(frozen=True, slots=True)
class CropTrial:
    crop: str
    day: int
    zone: str
    estimate: float
    actual: float
    benchmark: float
    prefix_support: int
    label_status: str = FULL
    lower_bound: float | None = None

    def public(self):
        return {
            "作物":self.crop,
            "回放日":self.day,
            "棚区":self.zone,
            "估计（升）":round(self.estimate,2),
            "实际（升）":None if isnan(self.actual) else round(self.actual,2),
            "基线（升）":round(self.benchmark,2),
            "前缀训练量":self.prefix_support,
            "标签性质":self.label_status,
            "需水下限（升）":None if self.lower_bound is None else round(self.lower_bound,2),
        }


def backtest(previous, *, boundary, days, penalty, slips=None):
    if days <= 0 or boundary <= 0:
        raise ValueError("BACKTEST_WINDOW_INVALID")
    if slips is not None:
        history_rows, _conflicts = reconcile(previous, slips, asof=boundary)
    else:
        # 无计量单时保持原有行为：全部按足量实值处理
        history_rows = tuple(_LegacyDay(row) for row in previous)

    available = defaultdict(list)
    for sample in history_rows:
        if sample.day < boundary and sample.published_day < boundary:
            available[sample.crop].append(sample)
    trials = []
    for crop, history in sorted(available.items()):
        historical = sorted(history, key=lambda line: (line.day, line.zone))

        by_day = defaultdict(list)
        for record in historical:
            by_day[record.day].append(record)
        for day, fixtures in sorted(by_day.items()):
            fitting = [row for row in historical
                       if row.day < day and row.published_day < day and row.status == FULL]
            if day >= boundary - days and len(fitting) >= 4:
                training = [(row.features(), row.actual_l) for row in fitting]
                estimator = train(training, ridge=penalty)
                recent = [row.actual_l for row in fitting if row.day >= day - 7]
                benchmark = median(recent) if recent else median(row.actual_l for row in fitting)
                for row in fixtures:
                    estimate = forecast(estimator, row.features())
                    if row.status == FULL:
                        actual, lower, status = row.actual_l, None, FULL
                    else:
                        # 限水日保留为下限证据：不进指标，只暴露最缺水工况
                        actual, lower, status = float("nan"), row.lower_l, LIMITED
                    trials.append(CropTrial(crop, day, row.zone, estimate, actual,
                                            benchmark, len(training), status, lower))
    return trials


class _LegacyDay:
    """把无计量对账的 RootVector 适配成对账记录接口。"""

    __slots__ = ("row",)

    def __init__(self, row):
        self.row = row

    @property
    def zone(self):
        return self.row.zone

    @property
    def day(self):
        return self.row.day

    @property
    def crop(self):
        return self.row.crop

    @property
    def published_day(self):
        return self.row.published_day

    @property
    def status(self):
        return FULL

    @property
    def actual_l(self):
        return self.row.water

    @property
    def lower_l(self):
        return self.row.water

    def features(self):
        return self.row.features()


def summarize(trials):
    groups = defaultdict(list)
    for row in trials:
        groups[row.crop].append(row)
    output = []
    for crop, fields in sorted(groups.items()):
        scored = [row for row in fields if not isnan(row.actual)]
        limited = [row for row in fields if isnan(row.actual)]
        count = len(scored)
        if count:
            estimated = fsum(abs(row.actual-row.estimate) for row in scored)
            benchmark = fsum(abs(row.actual-row.benchmark) for row in scored)
            signed = fsum(row.actual-row.estimate for row in scored)
            denominator = fsum(row.actual for row in scored)
            output.append({"作物": crop, "回放行": count, "限水下限行": len(limited),
                           "平均误差（升）": round(estimated/count, 2),
                           "基线误差（升）": round(benchmark/count, 2),
                           "欠供偏差（升）": round(signed/count, 2),
                           "总量相对误差": round(estimated/denominator, 4) if denominator else None,
                           "留出棚区": len({row.zone for row in scored})})
        else:
            output.append({"作物": crop, "回放行": 0, "限水下限行": len(limited),
                           "平均误差（升）": None, "基线误差（升）": None,
                           "欠供偏差（升）": None, "总量相对误差": None,
                           "留出棚区": 0})
    return output


def benchmark_choice(history, spec, slips=None):
    results = []
    fractions = []
    for penalty in spec["candidates"]:
        trials = backtest(history, boundary=spec["cutoff"], days=spec["days"],
                          penalty=penalty, slips=slips)
        scored = [row for row in trials if not isnan(row.actual)]
        if not scored:
            continue
        total = fsum(abs(row.actual-row.estimate) for row in scored)
        fractions.append((total/len(scored), penalty))
        results.append({"岭回归惩罚": penalty, "验证平均绝对误差": round(total/len(scored), 2),
                        "回放量": len(scored), "限水下限行": len(trials)-len(scored)})
    if not fractions:
        return spec["default"], results
    return min(fractions)[1], results
