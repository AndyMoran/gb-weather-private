"""
Chronos-2 with calendar and weather for live days (imbalance_cost/PLAN.md §6, frozen at tag imbalance-cost-plan).
The configuration is the backtest's chronos2_A, the weather study's check E5 (calendar_study.py): its calendar, its
code path and Chronos-2's pinned revision and settings, imported unchanged. Committed before it runs.

For each target day D it uses only inputs fixed before D:
  demand    INDO cut at 08:30 UK time on D-1, from the prospective run's cache (data/prospective_indo.csv, whose
            values are never overwritten). Its SHA-256 must equal the input_sha256 that the prospective run recorded
            for D (prospective/forecasts/days/<D>.json) when it forecast D, or the day is refused.
  weather   weather_study/inputs/<D>.csv, the inputs pushed for D, committed and unchanged; the adjusted columns, as
            the models receive them.
  calendar  E5's: six day-of-week indicators, bank holiday (data/bank_holidays_ew.json), 24 December to 2 January.
It forecasts one day per call and writes, in the public repository,
  imbalance_cost/calendar_live/<D>.csv    start_utc, settlement_period, chronos2_calendar_weather
  imbalance_cost/calendar_live/<D>.json   mode (issued or reconstructed), times, every input's hash, code hashes
  imbalance_cost/calendar_live/manifest.csv
then commits as Andy Moran, pushes, and confirms GitHub has the commit.

Issued or reconstructed (PLAN.md §6). A daily run for tomorrow writes mode "issued"; it refuses once 00:00 UK time on
D has passed. A day counts as issued only by GitHub's server-side push record, checked when stage 2 is scored.
--reconstruct makes days whose issue deadline has passed, from the same archived inputs, and labels them so.

Modes, in `gbwx`, from anywhere:
    python weather/calendar_live.py --check               six backtest days must reproduce chronos2_A within 1 MW;
                                                          writes and pushes imbalance_cost/calendar_live/check.json.
                                                          Every other real mode refuses until this has passed with
                                                          this script. The check confirms the code is E5's; it is
                                                          never used to tune anything.
    python weather/calendar_live.py                       tomorrow's forecast, issued (the daily task, after the
                                                          prospective run and the weather push)
    python weather/calendar_live.py --reconstruct A B     target days A to B (YYYY-MM-DD), reconstructed
    python weather/calendar_live.py --dry-run --day D     build and forecast D, write to ~/gb-weather-data/
                                                          calendar_live_test/, no git, no freeze check
    python weather/calendar_live.py --self-test           calendar and input checks on synthetic data; no models
"""
import argparse, datetime as dt, hashlib, json, os, subprocess, sys, tempfile, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); PRIVATE = os.path.dirname(HERE)
PUBLIC = os.path.expanduser(os.environ.get('GBFM_PUBLIC', '~/gb-foundation-model-tests'))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(PUBLIC, 'code'))
import calendar_study as E5                                   # E5's calendar and arm-A path, unchanged
import common as C, inputs as I
R, MW = E5.R, E5.MW

OUT_REL = os.path.join('imbalance_cost', 'calendar_live')
OUT = os.path.join(PUBLIC, OUT_REL)
TEST_OUT = os.path.expanduser('~/gb-weather-data/calendar_live_test')
FIRST_LIVE, LAST_LIVE = pd.Timestamp('2026-11-20'), pd.Timestamp('2027-03-31')
INDO_CACHE = os.path.join(C.DATA, 'prospective_indo.csv')
HOLIDAYS = os.path.join(C.DATA, 'bank_holidays_ew.json')
PROSP_DAYS = os.path.join(PUBLIC, 'prospective', 'forecasts', 'days')
PROSP_LOCK = os.path.join(PUBLIC, 'prospective', 'PROSPECTIVE_LOCK.json')
WX_REL = os.path.join('weather_study', 'inputs')
E5_FORECASTS = os.path.join(PUBLIC, 'weather_study', 'results', 'calendar_forecasts.csv')
E5_FORECASTS_SHA = '976e27ef28d0eef1ddf351c6557af9f771c308b94f389fe0f06b84ec86c8e2fe'
CODE_PRIVATE = ('weather/calendar_live.py', 'weather/calendar_study.py', 'weather/models_weather.py', 'weather/run_weather.py')
CODE_PUBLIC = ('code/common.py', 'code/inputs.py', 'code/models.py')
CHECK_JSON = os.path.join(OUT, 'check.json')
CHECK_EVERY, CHECK_TOL = 160, 1.0                             # six of the 960 backtest days; MW
COL = 'chronos2_calendar_weather'
ATTRIBUTION = ('Contains BMRS data © Elexon Limited copyright and database right. Contains modified Copernicus Climate '
               'Change Service information (ERA5) and modified Copernicus/ECMWF data (open-data forecasts).')


def say(*a): print(f'{dt.datetime.now():%H:%M:%S}', *a, flush=True)
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def sha_series(s): return hashlib.sha256(s.dropna().to_csv().encode()).hexdigest()   # as forecast_daily.py records it
def stamp(): return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def git(repo, *a):
    r = subprocess.run(['git', '-C', repo, *a], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def deadline(D):
    """00:00 UK time on D: an issued forecast must be pushed before it."""
    return pd.Timestamp(D).tz_localize(C.UK)


# ------------------------------------------------------------------ freeze checks --------------------------------------
def frozen():
    """Every code file this run depends on is committed and unchanged; returns their hashes."""
    for repo, files in ((PRIVATE, CODE_PRIVATE), (PUBLIC, CODE_PUBLIC)):
        for f in files:
            if git(repo, 'ls-files', '--error-unmatch', f)[0]: sys.exit(f'Refused: {f} is not committed.')
        code, out = git(repo, 'status', '--porcelain', '--', *files)
        if out: sys.exit('Refused: these must be committed and unchanged:\n' + out)
    return {f: sha(os.path.join(repo, f)) for repo, files in ((PRIVATE, CODE_PRIVATE), (PUBLIC, CODE_PUBLIC)) for f in files}


def weights_ok():
    """Chronos-2's weights match the prospective lock (the same pinned revision the no-weather live run uses)."""
    from huggingface_hub import hf_hub_download
    import models as M
    lock = json.load(open(PROSP_LOCK)); repo, rev = M.REVISIONS['chronos2']
    got = sha(hf_hub_download(repo, 'model.safetensors', revision=rev))
    if got != lock['weights_sha256']['chronos2']: sys.exit('Refused: Chronos-2 weights differ from the prospective lock.')
    return dict(repo=repo, revision=rev, weights_sha256=got)


def check_passed():
    if not os.path.exists(CHECK_JSON): sys.exit('Refused: run --check first.')
    c = json.load(open(CHECK_JSON))
    if not c.get('passed') or c.get('script_sha256') != sha(os.path.abspath(__file__)):
        sys.exit('Refused: the reproduction check has not passed with this script.')


# ------------------------------------------------------------------ inputs for a live day ------------------------------
def holidays():
    return {pd.Timestamp(d).normalize() for d in json.load(open(HOLIDAYS))}


def demand_context(D, series, recorded_sha):
    """INDO cut at 08:30 UK on D-1, which must hash to what the prospective run recorded for D."""
    s = series[series.index + C.HALF_HOUR <= C.input_end(D)]
    got = sha_series(s)
    if got != recorded_sha:
        raise ValueError(f'demand context hash {got[:12]} differs from the prospective record {recorded_sha[:12]}')
    ctx, cidx, filled = I.context(s, D)
    return ctx, cidx, filled, got


def weather_inputs(path, cidx, D):
    """The pushed weather inputs, renamed as run_weather.load_inputs does; context periods must match the demand's."""
    w = pd.read_csv(path)
    w['period_start_utc'] = pd.to_datetime(w['period_start_utc'], utc=True)
    w = w.set_index('period_start_utc').rename(columns={'t2m_c': 't2m', 'wind_ms': 'wind', 'solar_wm2': 'solar'})
    h, _ = C.horizon(D)
    if len(w) != C.CONTEXT_LEN + h: raise ValueError(f'weather has {len(w)} periods, expected {C.CONTEXT_LEN + h}')
    if not bool((w.index[:C.CONTEXT_LEN] == cidx).all()): raise ValueError('weather periods differ from the demand context')
    for v in R.VARS:
        if not np.isfinite(w[v].to_numpy(float)).all(): raise ValueError(f'weather {v} has missing values')
    return w


def build_day(D, series, hol, public=PUBLIC, need_committed=True):
    """Everything E5's arm A needs for D, built only from inputs fixed before D, with their provenance."""
    pj = os.path.join(public, 'prospective', 'forecasts', 'days', f'{D:%Y-%m-%d}.json')
    if not os.path.exists(pj): raise LookupError('no prospective record for D yet (the no-weather run makes it)')
    rec_p = json.load(open(pj))
    wrel = os.path.join(WX_REL, f'{D:%Y-%m-%d}.csv'); wpath = os.path.join(public, wrel)
    if not os.path.exists(wpath): raise LookupError('weather inputs for D not pushed yet')
    if need_committed:
        if git(public, 'ls-files', '--error-unmatch', wrel)[0] or git(public, 'status', '--porcelain', '--', wrel)[1]:
            raise LookupError('weather inputs for D are not committed and unchanged')
    ctx, cidx, filled, dsha = demand_context(D, series, rec_p['input_sha256'])
    w = weather_inputs(wpath, cidx, D)
    cal = E5.calendar(w.index, hol)
    cov_cw = {**{v: w[v].to_numpy(float) for v in R.VARS}, **cal}
    n = len(C.target_starts(D))
    r = dict(day=D, ctx=ctx, cov_cw=cov_cw,
             y=np.full(n, np.nan))                            # length only: model_forecasts reads len(y); no outturn
    prov = dict(demand_sha256=dsha, prospective_record=os.path.relpath(pj, public), prospective_record_sha256=sha(pj),
                last_input_halfhour_start_utc=str(cidx[-1]), context_fills_utc=[str(t) for t in filled],
                weather_inputs=wrel, weather_inputs_sha256=sha(wpath),
                weather_inputs_commit=git(public, 'log', '-1', '--format=%H', '--', wrel)[1] if need_committed else None,
                calendar_days_flagged=dict(bank_holiday=bool(cal['bank_holiday'][C.CONTEXT_LEN:].any()),
                                           christmas=bool(cal['christmas'][C.CONTEXT_LEN:].any())))
    return r, prov


def forecast_one(model, D, r):
    """E5's arm A for one day, one day per call."""
    f = E5.run_arm(model, {D: r}, E5.WX + E5.CAL, 'cov_cw')[D]
    if len(f) != len(r['y']) or not np.isfinite(f).all(): raise RuntimeError(f'{D:%Y-%m-%d}: forecast not finite or wrong length')
    return f


# ------------------------------------------------------------------ writing and pushing --------------------------------
def write_day(folder, D, f, record):
    os.makedirs(folder, exist_ok=True)
    idx = C.target_starts(D)
    out = pd.DataFrame({'start_utc': [t.isoformat() for t in idx], 'settlement_period': range(1, len(idx) + 1), COL: f})
    p_csv, p_json = os.path.join(folder, f'{D:%Y-%m-%d}.csv'), os.path.join(folder, f'{D:%Y-%m-%d}.json')
    out.to_csv(p_csv, index=False, float_format='%.3f')
    record['forecasts_sha256'] = sha(p_csv)
    json.dump(record, open(p_json, 'w'), indent=1)
    man = os.path.join(folder, 'manifest.csv'); new = not os.path.exists(man)
    with open(man, 'a') as m:
        if new: m.write('target_day,mode,written_utc,forecasts_sha256\n')
        m.write(f'{D:%Y-%m-%d},{record["mode"]},{record["written_utc"]},{record["forecasts_sha256"]}\n')
    return [p_csv, p_json, man]


def push(paths, message):
    rel = [os.path.relpath(p, PUBLIC) for p in paths]
    c, o = git(PUBLIC, 'add', *rel)
    if c: raise RuntimeError(f'git add: {o}')
    c, o = git(PUBLIC, '-c', 'user.name=Andy Moran', '-c', 'user.email=andrewgmoran@gmail.com', 'commit', '-q', '-m', message, '--', *rel)
    if c: raise RuntimeError(f'git commit: {o}')
    for attempt in range(3):
        git(PUBLIC, 'pull', '--rebase', '-q'); git(PUBLIC, 'push', '-q'); git(PUBLIC, 'fetch', '-q', 'origin')
        if git(PUBLIC, 'merge-base', '--is-ancestor', 'HEAD', 'origin/main')[0] == 0:
            return git(PUBLIC, 'rev-parse', '--short', 'HEAD')[1]
        say(f'push attempt {attempt + 1} failed; retrying in a minute'); time.sleep(60)
    raise RuntimeError('push not confirmed on GitHub')


def record(D, mode, prov, code, weights, started):
    import models as M
    return dict(target_day=f'{D:%Y-%m-%d}', mode=mode, configuration='chronos2_A (weather study E5, arm A: calendar + weather)',
                issue_time_utc=str(C.issue_time(D)), input_cut_utc=str(C.input_end(D)), issue_deadline_uk=str(deadline(D)),
                run_started_utc=started, written_utc=stamp(), **prov, settings=M.SETTINGS['chronos2'], model=weights,
                calendar_terms=list(E5.CAL), weather_terms=list(E5.WX), code_sha256=code,
                script_sha256=sha(os.path.abspath(__file__)), attribution=ATTRIBUTION)


# ------------------------------------------------------------------ modes ----------------------------------------------
def mode_check():
    code = frozen()
    if sha(E5_FORECASTS) != E5_FORECASTS_SHA: sys.exit('Refused: calendar_forecasts.csv differs from its recorded hash.')
    weights = weights_ok()
    series, pubs, hol, days_inputs, meta, era5_hh, built = R.load_real(full=True)
    hol = {pd.Timestamp(h).normalize() for h in hol}
    days = list(pd.date_range(R.FIRST, R.LAST))[::CHECK_EVERY]
    rec, excl = R.build(series, hol, pubs, days_inputs, meta, R.load_rung1(), era5_hh, days)
    if len(rec) != len(days) or excl: sys.exit(f'check: built {len(rec)} of {len(days)} days; excluded {excl}')
    e5 = pd.read_csv(E5_FORECASTS); e5 = {d: g['chronos2_A'].to_numpy(float) for d, g in e5.groupby('day', sort=False)}
    model = MW.get('chronos2'); rows = []
    for D, r in rec.items():
        r['cov_cw'] = {**r['cov'], **E5.calendar(r['wx'].index, hol)}
        f = forecast_one(model, D, r); want = e5[f'{D:%Y-%m-%d}']
        dev = float(np.max(np.abs(f - want))) if len(f) == len(want) else float('inf')
        rows.append(dict(day=f'{D:%Y-%m-%d}', max_abs_diff_mw=dev)); say(f'check {D:%Y-%m-%d}: max difference {dev:.4f} MW')
    worst = max(r['max_abs_diff_mw'] for r in rows); passed = worst <= CHECK_TOL
    out = dict(passed=bool(passed), tolerance_mw=CHECK_TOL, max_abs_diff_mw=worst, days=rows,
               e5_forecasts_sha256=E5_FORECASTS_SHA, model=weights, code_sha256=code,
               script_sha256=sha(os.path.abspath(__file__)), run_utc=stamp(),
               note='confirms the code is E5\'s arm A; never used to tune anything (imbalance_cost/PLAN.md §6)')
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(CHECK_JSON, 'w'), indent=1)
    say(f'check: {"PASS" if passed else "FAIL"} (worst {worst:.4f} MW)')
    say('pushed ' + push([CHECK_JSON], 'Chronos-2 calendar forecasts: reproduction check'))
    if not passed: sys.exit(1)


def mode_daily():
    started = stamp(); now = pd.Timestamp.now(tz=C.UK)
    D = now.normalize().tz_localize(None) + pd.Timedelta(days=1)
    if not FIRST_LIVE <= D <= LAST_LIVE: say(f'{D:%Y-%m-%d} is outside the live window; nothing to do'); return
    if now < C.input_end(D).tz_convert(C.UK) + pd.Timedelta(minutes=5): sys.exit('refused: too early for D-1\'s inputs')
    if os.path.exists(os.path.join(OUT, f'{D:%Y-%m-%d}.csv')): say(f'{D:%Y-%m-%d}: already made; nothing to do'); return
    check_passed(); code = frozen(); git(PUBLIC, 'pull', '--rebase', '-q')
    try:
        r, prov = build_day(D, I.load_indo(INDO_CACHE)[0], holidays())
    except LookupError as e:
        sys.exit(f'{D:%Y-%m-%d}: not ready ({e}); the next scheduled run will try again')
    weights = weights_ok(); f = forecast_one(MW.get('chronos2'), D, r)
    if pd.Timestamp.now(tz=C.UK) >= deadline(D): sys.exit(f'{D:%Y-%m-%d}: past the issue deadline; use --reconstruct')
    paths = write_day(OUT, D, f, record(D, 'issued', prov, code, weights, started))
    sha_ = push(paths, f'Chronos-2 calendar forecast for {D:%Y-%m-%d}')
    say(f'{D:%Y-%m-%d}: issued, pushed {sha_} at {stamp()}')


def mode_reconstruct(a, b):
    started = stamp(); check_passed(); code = frozen(); weights = weights_ok(); git(PUBLIC, 'pull', '--rebase', '-q')
    now = pd.Timestamp.now(tz=C.UK); series = I.load_indo(INDO_CACHE)[0]; hol = holidays(); model = MW.get('chronos2')
    paths, done, refused = [], [], []
    for D in pd.date_range(max(pd.Timestamp(a), FIRST_LIVE), min(pd.Timestamp(b), LAST_LIVE)):
        if now < deadline(D): refused.append((D, 'its issue deadline has not passed')); continue
        if os.path.exists(os.path.join(OUT, f'{D:%Y-%m-%d}.csv')): continue
        try:
            r, prov = build_day(D, series, hol)
        except (LookupError, ValueError) as e:
            refused.append((D, str(e))); continue
        paths += write_day(OUT, D, forecast_one(model, D, r), record(D, 'reconstructed', prov, code, weights, started))
        done.append(D); say(f'{D:%Y-%m-%d}: reconstructed')
    for D, why in refused: say(f'{D:%Y-%m-%d}: not made ({why})')
    if paths:
        say('pushed ' + push(sorted(set(paths)), f'Chronos-2 calendar forecasts reconstructed: {done[0]:%Y-%m-%d} to {done[-1]:%Y-%m-%d}'))


def mode_dry(day):
    started = stamp(); D = pd.Timestamp(day)
    r, prov = build_day(D, I.load_indo(INDO_CACHE)[0], holidays(), need_committed=False)
    f = forecast_one(MW.get('chronos2'), D, r)
    paths = write_day(TEST_OUT, D, f, record(D, 'test', prov, {}, {}, started))
    say(f'{D:%Y-%m-%d}: test forecast written to {paths[0]} (no git); first values {np.round(f[:3], 1).tolist()}')


def mode_self_test():
    ok = True
    def rec(name, good):
        nonlocal ok; ok &= bool(good); print(('PASS ' if good else 'FAIL ') + name, flush=True)
    # calendar on known dates (E5's function, unchanged)
    idx = pd.DatetimeIndex(['2026-12-24T12:00Z', '2026-12-28T12:00Z', '2027-01-02T12:00Z', '2027-01-03T12:00Z', '2027-01-05T12:00Z'])
    c = E5.calendar(idx, {pd.Timestamp('2026-12-28')})
    rec('christmas flags', c['christmas'].tolist() == [1, 1, 1, 0, 0])
    rec('bank holiday flag', c['bank_holiday'].tolist() == [0, 1, 0, 0, 0])
    rec('day of week', c['dow_thu'][0] == 1 and c['dow_tue'][4] == 1 and sum(c[k][3] for k in E5.CAL[:6]) == 1)  # 3 Jan 2027 is a Sunday
    # demand context: a matching hash passes, any change is refused
    D = pd.Timestamp('2026-12-01'); t = pd.date_range(C.input_end(D) - C.HALF_HOUR * 4000, periods=4200, freq='30min')
    s = pd.Series(25000 + 100 * np.sin(np.arange(len(t)) / 7), index=t)
    good = sha_series(s[s.index + C.HALF_HOUR <= C.input_end(D)])
    try:
        ctx, cidx, filled, h = demand_context(D, s, good); rec('context accepted when hashes match', len(ctx) == C.CONTEXT_LEN)
    except ValueError: rec('context accepted when hashes match', False)
    s2 = s.copy(); s2.iloc[100] += 1.0
    try: demand_context(D, s2, good); rec('context refused when a value changed', False)
    except ValueError: rec('context refused when a value changed', True)
    s3 = s.copy(); s3[s3.index + C.HALF_HOUR > C.input_end(D)] += 5000   # values after the cut must not matter
    try: demand_context(D, s3, good); rec('values after the cut ignored', True)
    except ValueError: rec('values after the cut ignored', False)
    # weather: right length and periods pass; shifted periods are refused
    h, _ = C.horizon(D)
    with tempfile.TemporaryDirectory() as td:
        per = pd.date_range(cidx[0], periods=C.CONTEXT_LEN + h, freq='30min')
        w = pd.DataFrame({'period_start_utc': [p.strftime('%Y-%m-%dT%H:%M:%SZ') for p in per], 't2m_c': 5.0, 'wind_ms': 4.0, 'solar_wm2': 0.0})
        p1 = os.path.join(td, 'w.csv'); w.to_csv(p1, index=False)
        try: weather_inputs(p1, cidx, D); rec('weather accepted', True)
        except ValueError: rec('weather accepted', False)
        w2 = w.copy(); w2['period_start_utc'] = [(p + C.HALF_HOUR).strftime('%Y-%m-%dT%H:%M:%SZ') for p in per]
        p2 = os.path.join(td, 'w2.csv'); w2.to_csv(p2, index=False)
        try: weather_inputs(p2, cidx, D); rec('shifted weather refused', False)
        except ValueError: rec('shifted weather refused', True)
    # deadlines
    rec('deadline is 00:00 UK on D', str(deadline(pd.Timestamp('2026-12-01'))) == '2026-12-01 00:00:00+00:00'
        and str(deadline(pd.Timestamp('2027-03-31'))) == '2027-03-31 00:00:00+01:00')
    print('self-test: ' + ('PASS' if ok else 'FAIL')); return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--check', action='store_true'); g.add_argument('--reconstruct', nargs=2, metavar=('FIRST', 'LAST'))
    g.add_argument('--dry-run', action='store_true'); g.add_argument('--self-test', action='store_true')
    ap.add_argument('--day', help='with --dry-run: the target day')
    a = ap.parse_args()
    if a.self_test: sys.exit(0 if mode_self_test() else 1)
    if a.dry_run:
        if not a.day: sys.exit('--dry-run needs --day')
        mode_dry(a.day)
    elif a.check: mode_check()
    elif a.reconstruct: mode_reconstruct(*a.reconstruct)
    else: mode_daily()
