"""Use case: Flu-Surge Early Warning for hospital capacity planning.

Turns the champion ILINet forecast into an explicit, plain-language weekly bulletin for a
hospital planner:
  * next week's forecast in real units (% of outpatient visits that are influenza-like illness)
  * the risk level, with the exact thresholds that define it
  * where we are in the flu season, compared with last season and a typical season
  * what to do: an example action checklist for the current risk level
  * whether to trust it: a backtest on the last flu seasons against a naive baseline,
    plus how many real surge weeks were caught and how many false alarms occurred

All numbers come from real CDC ILINet data and the persisted champion model; none are hard-coded.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import requests

from ..config import ALGORITHM_LABELS, HTTP_HEADERS
from ..data.catalog import load_dataset
from ..data.sources.delphi import epiweek_to_date
from ..registry import artifacts, store
from ..risk import scoring
from .. import serving

DATASET = "ilinet_nat"
ALERT_BANDS = {"High", "Critical"}
EXCLUDED_SEASONS = {"2020–21"}  # COVID-19 measures suppressed influenza almost completely that winter

PLAYBOOK = {
    "Low": {
        "summary": "Normal activity: routine operations.",
        "actions": [
            "Keep standard staffing rosters.",
            "Continue staff and patient flu-vaccination campaigns.",
            "Review this bulletin weekly.",
        ],
    },
    "Moderate": {
        "summary": "Activity rising above the typical level: prepare.",
        "actions": [
            "Review staff rosters for the next 2 weeks and identify on-call cover.",
            "Check stock of antivirals, rapid flu tests, masks and other PPE; place top-up orders.",
            "Prepare a separate respiratory triage area in the emergency department.",
            "Remind staff to stay home when symptomatic.",
        ],
    },
    "High": {
        "summary": "Well above normal: activate early surge measures.",
        "actions": [
            "Add extra shifts in emergency, paediatrics and general medicine.",
            "Ring-fence beds for respiratory admissions; plan discharges proactively.",
            "Increase antiviral, test-kit and PPE orders to cover 2–3 weeks of high demand.",
            "Open a dedicated respiratory clinic or fast-track pathway.",
            "Brief management daily on bed occupancy and staff absence.",
        ],
    },
    "Critical": {
        "summary": "Among the highest levels ever recorded: activate the full surge plan.",
        "actions": [
            "Activate the hospital surge plan; hold a daily capacity huddle.",
            "Open overflow / escalation beds and defer non-urgent elective admissions where safe.",
            "Redeploy staff to front-line respiratory care; arrange agency or bank staff.",
            "Coordinate with regional hospitals and public-health authorities on transfers.",
            "Consider visitor restrictions and issue public messaging (vaccination, when to seek care).",
        ],
    },
}

GLOSSARY = [
    {"term": "Influenza-like illness (ILI)", "meaning": "A patient visit for fever of 37.8 °C or more plus cough or sore throat. "
     "It is the standard CDC signal for flu activity."},
    {"term": "Weighted ILI % (wILI)", "meaning": "The percentage of all outpatient doctor visits that are for ILI, "
     "weighted by state population. 4% means 4 of every 100 visits."},
    {"term": "Percentile", "meaning": "How a value ranks against the reference history (the weeks the "
     "model was trained on). The 93rd percentile means higher than 93% of those weeks."},
    {"term": "Likely range (90%)", "meaning": "Built from the model's past errors, calibrated separately for "
     "high-activity weeks (where errors are larger) and normal weeks. Its coverage was checked on past weeks that were not "
     "used to build it."},
    {"term": "Flu season", "meaning": "CDC surveillance year from epidemiological week 40 (early October) to week 39 of "
     "the next year. Peaks usually fall between December and February."},
]


# --------------------------------------------------------------------------- season helpers
def _season_start(year: int) -> pd.Timestamp:
    return pd.Timestamp(epiweek_to_date(year * 100 + 40))


def _season_of(d: pd.Timestamp) -> int:
    return d.year if d >= _season_start(d.year) else d.year - 1


def _label(y: int) -> str:
    return f"{y}–{str(y + 1)[-2:]}"


def _season_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df[["week_start", "wili"]].dropna().copy()
    df["season"] = df["week_start"].map(_season_of)
    df["week_idx"] = ((df["week_start"] - df["season"].map(_season_start)).dt.days // 7).astype(int)
    df["label"] = df["season"].map(_label)
    return df


def _delphi_last_update() -> str | None:
    try:
        r = requests.get("https://api.delphi.cmu.edu/epidata/fluview_meta/", headers=HTTP_HEADERS, timeout=15)
        return r.json()["epidata"][0]["latest_update"]
    except Exception:
        return None


# --------------------------------------------------------------------------- backtest
def _backtest(model: dict, profile: list[float]) -> dict:
    p = model["extra"]["predictions"]
    x = [str(t)[:10] for t in p["x"]]
    actual, pred = np.asarray(p["actual"], float), np.asarray(p["predicted"], float)
    # Naive benchmark: "next week will equal this week" (horizon = 1 week, consecutive test weeks)
    a, f, naive = actual[1:], pred[1:], actual[:-1]
    mae, naive_mae = float(np.mean(np.abs(a - f))), float(np.mean(np.abs(a - naive)))
    rmse, naive_rmse = float(np.sqrt(np.mean((a - f) ** 2))), float(np.sqrt(np.mean((a - naive) ** 2)))
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    band_a = [scoring.band(scoring.percentile_of(v, profile)) for v in a]
    band_f = [scoring.band(scoring.percentile_of(v, profile)) for v in f]
    alert_a = np.array([b in ALERT_BANDS for b in band_a])
    alert_f = np.array([b in ALERT_BANDS for b in band_f])
    crit_a = np.array([b == "Critical" for b in band_a])
    seasons = sorted({_label(_season_of(pd.Timestamp(t))) for t in x})
    return {
        "period": {"from": x[1], "to": x[-1], "weeks": int(len(a)), "seasons": seasons},
        "mae": mae, "rmse": rmse, "r2": 1 - float(np.sum((a - f) ** 2)) / ss_tot,
        "naive_mae": naive_mae, "naive_rmse": naive_rmse, "naive_r2": 1 - float(np.sum((a - naive) ** 2)) / ss_tot,
        "improvement_mae": 1 - mae / naive_mae, "improvement_rmse": 1 - rmse / naive_rmse,
        "within_half_point": float(np.mean(np.abs(a - f) <= 0.5)),
        "band_accuracy": float(np.mean([u == v for u, v in zip(band_a, band_f)])),
        "surge_weeks": int(alert_a.sum()), "surge_caught": int((alert_a & alert_f).sum()),
        "critical_weeks": int(crit_a.sum()), "critical_caught": int((crit_a & alert_f).sum()),
        "false_alarms": int((~alert_a & alert_f).sum()), "calm_weeks": int((~alert_a).sum()),
        "series": {"x": x[1:], "actual": a.round(4).tolist(), "forecast": f.round(4).tolist(),
                   "naive": naive.round(4).tolist()},
    }


# --------------------------------------------------------------------------- bulletin
def bulletin(refresh: bool = False) -> dict:
    champ = store.get_champion(DATASET)
    if champ is None:
        raise LookupError("No trained model for CDC ILINet yet: run the pipeline on 'ilinet_nat' first.")
    fc = serving.forecast(DATASET, refresh=refresh)
    model = store.get_model(fc["model_id"])
    bundle = artifacts.load_model(fc["model_id"])
    profile = bundle["risk"]["profile"]
    df, spec = load_dataset(DATASET)
    sf = _season_frame(df)

    # --- current situation
    last, prev = sf.iloc[-1], sf.iloc[-2]
    rising = 0
    for i in range(len(sf) - 1, 0, -1):
        if sf["wili"].iloc[i] > sf["wili"].iloc[i - 1]:
            rising += 1
        else:
            break
    cur_season = int(last["season"])
    target_week = pd.Timestamp(fc["target_time"])
    target_idx = int((target_week - _season_start(cur_season)).days // 7)

    # --- typical season: median of the last 10 completed seasons (excluding the COVID-suppressed one)
    done = [s for s in sorted(sf["season"].unique()) if s < cur_season and _label(s) not in EXCLUDED_SEASONS][-10:]
    hist = sf[sf["season"].isin(done)]
    typical = hist.groupby("week_idx")["wili"].median()
    peaks = hist.loc[hist.groupby("season")["wili"].idxmax()]
    typical_peak = float(peaks["wili"].median())
    typical_peak_week = int(peaks["week_idx"].median())
    typical_now = float(typical.get(target_idx, np.nan))
    last_season = sf[sf["season"] == cur_season - 1]
    ls_peak = last_season.loc[last_season["wili"].idxmax()]
    this_season = sf[sf["season"] == cur_season]
    ever_higher_at_this_point = int(sum(
        1 for s in done if (sf[(sf["season"] == s) & (sf["week_idx"] == target_idx)]["wili"] >= fc["prediction"]).any()))

    # --- thresholds in real units
    thresholds = {"moderate": profile[50], "high": profile[75], "critical": profile[90]}
    bt = _backtest(model, profile)
    ref = bundle["risk"].get("reference_period")
    ref_from, ref_to = ((pd.Timestamp(ref[0]), pd.Timestamp(ref[1])) if ref else
                        (pd.Timestamp(sf["week_start"].iloc[0]), pd.Timestamp(bt["period"]["from"]) - pd.Timedelta(weeks=1)))
    full_seasons = sum(1 for s_ in sf["season"].unique()
                       if _season_start(s_) >= pd.Timestamp(bt["period"]["from"])
                       and _season_start(s_ + 1) - pd.Timedelta(days=1) <= pd.Timestamp(bt["period"]["to"]))
    rise_start = pd.Timestamp(sf["week_start"].iloc[len(sf) - 1 - rising]) if rising else None

    # --- chart data: week-of-season axis with month labels from the current season's calendar
    start = _season_start(cur_season)
    weeks = list(range(0, 53))
    axis = [(start + pd.Timedelta(weeks=w)).strftime("%d %b") for w in weeks]
    cur_map = dict(zip(this_season["week_idx"], this_season["wili"]))
    ls_map = dict(zip(last_season["week_idx"], last_season["wili"]))
    chart = [{"week": w, "label": axis[w], "this_season": cur_map.get(w), "last_season": ls_map.get(w),
              "typical": float(typical[w]) if w in typical.index else None,
              "forecast": fc["prediction"] if w == target_idx else (cur_map.get(w) if w == target_idx - 1 else None),
              "low": fc["interval"]["low"] if w == target_idx else None,
              "high": fc["interval"]["high"] if w == target_idx else None} for w in weeks]

    v, pct, band = fc["prediction"], fc["percentile"], fc["risk_band"]
    week_end = target_week + pd.Timedelta(days=6)
    already_started = pd.Timestamp(dt.date.today()) >= target_week
    already_ended = pd.Timestamp(dt.date.today()) > week_end
    ratio = v / typical_now if typical_now and typical_now > 0 else None
    peak_date = (start + pd.Timedelta(weeks=typical_peak_week)).strftime("%B")
    change = float(last["wili"] - prev["wili"])

    narrative = {
        "headline": ((f"Next week ({target_week:%d %b} – {week_end:%d %b %Y})" if not already_started else
                      f"For the week of {target_week:%d %b} – {week_end:%d %b %Y}, the next week the CDC will report,")
                     + f" flu-like illness is forecast to account for {v:.1f}% of all outpatient doctor visits in the "
                       f"United States."),
        "timing": (f"CDC surveillance is published with a delay of about one to two weeks: the latest reported week is "
                   f"{pd.Timestamp(last['week_start']):%d %b}, so this forecast estimates the next week before its official "
                   f"figure is released" + (" (that week has already ended; its official figure is not published yet)." if already_ended
                                            else " (that week has already begun)." if already_started else ".")),
        "risk": (f"That is higher than {pct:.0f}% of all weeks in the reference history ({ref_from:%b %Y} – "
                 f"{ref_to:%b %Y}, the period the model learned from), which puts it at "
                 f"{band.upper()} risk. The {band} level starts at {_band_floor(band, thresholds):.2f}%."),
        "trend": (f"The latest observed week ({pd.Timestamp(last['week_start']):%d %b}) was {last['wili']:.2f}%, "
                  f"{'up' if change >= 0 else 'down'} {abs(change):.2f} points from the week before. "
                  + (f"Activity has risen every week since {rise_start:%d %b %Y} ({rising} weeks in a row)."
                     if rising else "Activity did not rise this week.")),
        "season": (f"The forecast week is week {target_idx + 1} of the {_label(cur_season)} flu season. In a typical season, "
                   f"activity at this point is about {typical_now:.1f}%" + (f", so this season is running {ratio:.1f}× the usual level"
                                                                  if ratio else "") +
                   f". A typical season peaks at around {typical_peak:.1f}% in {peak_date}; last season peaked at "
                   f"{ls_peak['wili']:.1f}% in the week of {pd.Timestamp(ls_peak['week_start']):%d %b %Y}. "
                   f"{ever_higher_at_this_point} of the last {len(done)} seasons "
                   f"{'was' if ever_higher_at_this_point == 1 else 'were'} this high at this point of the year."),
        "range": _range_sentence(fc["interval"]),
        "trust": (f"Tested on {bt['period']['weeks']} past weeks that the model never saw "
                  f"({pd.Timestamp(bt['period']['from']):%b %Y} – {pd.Timestamp(bt['period']['to']):%b %Y}, {full_seasons} full flu "
                  f"seasons): the forecast was off by {bt['mae']:.2f} percentage points on "
                  f"average, {bt['improvement_mae']:.0%} more accurate than simply assuming next week equals this week. "
                  f"It flagged {bt['surge_caught']} of the {bt['surge_weeks']} real High/Critical weeks, with "
                  f"{bt['false_alarms']} false alarm{'s' if bt['false_alarms'] != 1 else ''} in {bt['calm_weeks']} calm weeks."),
    }
    return {
        "title": "Flu Surge Early Warning — United States (national)",
        "generated_at": dt.datetime.now().isoformat(timespec="minutes"),
        "forecast": {"week_start": f"{target_week:%Y-%m-%d}", "week_end": f"{week_end:%Y-%m-%d}", "value": v,
                     "low": fc["interval"]["low"], "high": fc["interval"]["high"], "percentile": pct, "band": band,
                     "bands": fc["bands"]},
        "current": {"week_start": f"{pd.Timestamp(last['week_start']):%Y-%m-%d}", "value": float(last["wili"]),
                    "previous": float(prev["wili"]), "change": change, "rising_weeks": rising},
        "season": {"label": _label(cur_season), "week_of_season": target_idx + 1, "typical_now": typical_now,
                   "ratio_to_typical": ratio, "typical_peak": typical_peak, "typical_peak_month": peak_date,
                   "last_season_peak": float(ls_peak["wili"]),
                   "last_season_peak_week": f"{pd.Timestamp(ls_peak['week_start']):%Y-%m-%d}",
                   "seasons_compared": [_label(s) for s in done], "excluded": sorted(EXCLUDED_SEASONS),
                   "seasons_this_high_now": ever_higher_at_this_point},
        "thresholds": thresholds,
        "reference_period": {"from": f"{ref_from:%Y-%m-%d}", "to": f"{ref_to:%Y-%m-%d}"},
        "playbook": PLAYBOOK, "action_level": band,
        "backtest": bt,
        "chart": chart,
        "narrative": narrative,
        "model": {"id": model["id"], "algorithm": ALGORITHM_LABELS[model["algorithm"]], "version": model["version"],
                  "trained_at": model["created_at"], "run_id": model["run_id"], "params": model["params"]},
        "data": {"source": "CDC ILINet (US Outpatient Influenza-like Illness Surveillance Network) via the Delphi "
                           "Epidata API, Carnegie Mellon University",
                 "url": "https://cmu-delphi.github.io/delphi-epidata/api/fluview.html",
                 "latest_week_in_data": f"{pd.Timestamp(last['week_start']):%Y-%m-%d}",
                 "source_last_updated": _delphi_last_update(), "refreshed_now": refresh,
                 "fetched_at": spec.public().get("fetched_at")},
        "glossary": GLOSSARY,
        "disclaimer": ("Decision-support output for capacity planning. It is not medical advice. The action checklist is an "
                       "example based on common hospital surge-planning practice; adapt it to local protocols."),
    }


def _range_sentence(iv: dict) -> str:
    s = f"Likely range: {iv['low']:.1f}% to {iv['high']:.1f}% (90% range). "
    vc = iv.get("validated_coverage")
    if vc is None:
        return s + "Its coverage has not been validated for this model."
    level = "high-activity (High/Critical)" if iv.get("group") == "elevated" else "normal-activity"
    return s + (f"Checked on past {level} weeks that were not used to build it, ranges built this way contained the real "
                f"value {vc:.0f}% of the time.")


def _band_floor(band: str, t: dict) -> float:
    return {"Low": 0.0, "Moderate": t["moderate"], "High": t["high"], "Critical": t["critical"]}[band]
