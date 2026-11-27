from dataclasses import replace

from greenhouse.pipeline import run


def test_seed_reconciles_pumps_and_holds_unobserved_zones():
    result=run(31)
    assert len(result["stages"])==6
    assert 0 < result["metrics"]["已配水（升）"] <= 3100
    reasons={item["reason"] for item in result["rows"]}
    assert {"根区探头不足","遥测断档","需水工况未见"} <= reasons
    assert result["metrics"]["待查计量单"]>=2


def test_reconciled_history_feeds_et_stage_with_status_breakdown():
    result=run(31)
    et_stage=next(stage for stage in result["stages"] if stage["title"]=="蒸腾回归")
    tagged=[row for row in et_stage["records"] if "标签性质" in row]
    statuses={row["标签性质"] for row in tagged}
    assert "足量实灌" in statuses
    assert "限水实灌" in statuses
    assert "账目冲突" in statuses
    # 限水日只保留下限，冲突日没有需水标签
    limited=[row for row in tagged if row["标签性质"]=="限水实灌"]
    assert limited and all(row["计量供水（升）"] is None for row in limited)
    conflicts=[row for row in tagged if row["标签性质"]=="账目冲突"]
    assert conflicts and all(row["需水标签（升）"] is None for row in conflicts)
    # 回放证据带标签性质与下限字段
    assert all("标签性质" in row and "需水下限（升）" in row for row in result["replay"])


def test_crop_without_enough_full_supply_days_is_suspended(monkeypatch):
    # 让番茄的历史计量几乎全部低于计划量：足量日跌破 4 个 → 暂停自动配水
    from greenhouse.watering_ledger import service as ledger
    real_inspect = ledger.inspect

    def starve_tomato(documents):
        # 只作用于历史计量文件（票号 H- 前缀），当班计量单保持不动
        historic = bool(documents) and all(
            isinstance(d, dict) and str(d.get("ticket", "")).startswith("H-")
            for d in documents
        )
        if not historic:
            return real_inspect(documents)
        intake = real_inspect(documents)
        tomato_zones = {"棚-02", "棚-05", "棚-08", "棚-11"}
        records = tuple(
            replace(s, closing_l=s.opening_l + max(1.0, s.delivered_l * 0.05))
            if s.zone in tomato_zones else s
            for s in intake.records
        )
        return ledger.Intake(records, intake.rejected, intake.read_count)

    monkeypatch.setattr(ledger, "inspect", starve_tomato)
    result = run(31)
    tomato_zones = {row["zone"] for row in result["rows"] if row["crop"] == "番茄"}
    suspended = [row for row in result["rows"]
                 if row["reason"] == "足量样本不足，暂停自动配水"]
    assert {row["zone"] for row in suspended} == tomato_zones
    assert all(row["amount_l"] == 0 and row["pump"] == "—" for row in suspended)
    band = next(s for s in result["stages"] if s["title"] == "偏差检验")
    tomato_summary = [row for row in band["records"]
                      if row.get("作物") == "番茄" and "处置" in row]
    assert tomato_summary and tomato_summary[0]["误差下界"] is None
    # 其他作物仍正常配水
    assert any(row["reason"] == "已批准" for row in result["rows"])


def test_budget_refresh_keeps_held_stages_fixed():
    restricted, expanded=run(1),run(85)
    assert restricted["metrics"]["已配水（升）"] < expanded["metrics"]["已配水（升）"]
    assert restricted["audit_id"] != expanded["audit_id"]
    assert [x["records"] for x in restricted["stages"][:4]] == [x["records"] for x in expanded["stages"][:4]]
