"""
Chronos-2 quantiles for the 960 backtest days: the quantile study's stage 1 inputs (quantiles/PLAN.md §5, §8 check 1,
§11 item 2; frozen at tag quantiles-plan). Committed before it runs; its outputs are committed after.

It reruns the configuration scored as chronos2_A (the weather study's check E5, arm A: Chronos-2 with calendar and
weather) on the 960 backtest days, with the same code, inputs, pinned weights, settings and batching, asking the pipeline
for 21 quantile levels instead of the median alone. It imports calendar_study.py, calendar_live.py, calendar_quantiles.py,
run_weather.py, models_weather.py and code/models.py unchanged.

Check 1 (PLAN.md §8). Every day is written, with the largest difference between its raw 0.5 quantile and the scored
chronos2_A forecast (weather_study/results/calendar_forecasts.csv, three decimals, hash-checked):
    exact       every half-hour within 0.001 MW
    close       every half-hour within 0.01 MW
    mismatched  anything larger, or a different number of half-hours
The script decides nothing from the counts: it writes and reports them. Under the plan, any mismatched day stops the
scoring until the cause is found and recorded in quantiles/REVISIONS.md. Quantile crossing is counted, never repaired.

It reads outturn only to count each day's half-hours, as run_weather.build supplies it; it compares no quantile with
outturn or prices.

Writes, in the public repository, then commits as Andy Moran and pushes:
    quantiles/backtest_quantiles.csv    day, start_utc, settlement_period, q01 ... q99 (MW, three decimals)
    quantiles/backtest_check.csv        day, category, max_abs_diff_mw, halfhours_with_crossing, largest_crossing_mw
    quantiles/backtest_manifest.json    counts, file hashes, code and weights hashes, settings, grid, times
It refuses to run if any of them exists already.

Modes, in `gbwx`:
    JAX_PLATFORMS=cpu python weather/calendar_quantiles_backtest.py              the 960 days (CPU; about as long as
                                                                                 one arm of E5)
    JAX_PLATFORMS=cpu python weather/calendar_quantiles_backtest.py --dry-run    six days (every 160th), written to
                                                                                 ~/gb-weather-data/backtest_quantiles_test/,
                                                                                 no git, no freeze check. Run in a smaller
                                                                                 batch than the scored run, so expect
                                                                                 "close", not "exact".
    python weather/calendar_quantiles_backtest.py --self-test                    mapping, slicing, categories and
                                                                                 writing on a stand-in pipeline; no model
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import calendar_quantiles as Q                                # imported unchanged: grid, quantile wrapper, crossing
L, E5, R, MW, C = Q.L, Q.E5, Q.R, Q.MW, Q.C

OUT_REL = 'quantiles'
OUT = os.path.join(L.PUBLIC, OUT_REL)
TEST_OUT = os.path.expanduser('~/gb-weather-data/backtest_quantiles_test')
FILES = ('backtest_quantiles.csv', 'backtest_check.csv', 'backtest_manifest.json')
EXACT, CLOSE = 0.001, 0.01                                    # MW (PLAN.md §8 check 1)
CODE_OWN = 'weather/calendar_quantiles_backtest.py'
PLAN_TAG = 'quantiles-plan'


# ------------------------------------------------------------------ the forecast ---------------------------------------
class BacktestQuantiles(Q.QuantileChronos2):
    """QuantileChronos2, keeping every call's grid by day. run_weather.model_forecasts passes each day's own context
    array, so the array's identity names the day; the batching and the returned medians are unchanged."""

    def __init__(self, ids, pipeline=None):
        super().__init__(pipeline)
        self.ids, self.grid = ids, {}

    def forecast(self, contexts, cov, h):
        med = super().forecast(contexts, cov, h)
        for k, x in enumerate(contexts):
            D = self.ids[id(x)]
            if D in self.grid: raise RuntimeError(f'{D:%Y-%m-%d} forecast twice')
            self.grid[D] = self.last[k].copy()
        return med


def quantiles_all(qmodel, rec):
    """The grid for every day's target half-hours, sliced exactly as model_forecasts slices the median."""
    med = E5.run_arm(qmodel, rec, E5.WX + E5.CAL, 'cov_cw')
    out = {}
    for D, r in rec.items():
        h, first = C.horizon(D)
        G = qmodel.grid[D][first:first + len(r['y']), :]
        if G.shape != (len(r['y']), len(Q.GRID)) or not np.isfinite(G).all():
            raise RuntimeError(f'{D:%Y-%m-%d}: quantiles not finite or wrong shape {G.shape}')
        if not np.array_equal(G[:, Q.GRID.index(0.5)], med[D]): raise RuntimeError(f'{D:%Y-%m-%d}: sliced median differs from the returned one')
        out[D] = G
    return out


def category(G, scored):
    """Check 1: the raw 0.5 quantile against the scored chronos2_A forecast."""
    if scored is None or len(scored) != len(G): return 'mismatched', float('inf')
    dev = float(np.max(np.abs(G[:, Q.GRID.index(0.5)] - scored)))
    return ('exact' if dev <= EXACT else 'close' if dev <= CLOSE else 'mismatched'), dev


def scored_forecasts():
    if L.sha(L.E5_FORECASTS) != L.E5_FORECASTS_SHA: sys.exit('Refused: calendar_forecasts.csv differs from its recorded hash.')
    e5 = pd.read_csv(L.E5_FORECASTS)
    return {d: g['chronos2_A'].to_numpy(float) for d, g in e5.groupby('day', sort=False)}


# ------------------------------------------------------------------ writing --------------------------------------------
def write_all(folder, grids, scored, meta):
    os.makedirs(folder, exist_ok=True)
    paths = [os.path.join(folder, f) for f in FILES]
    if any(os.path.exists(p) for p in paths): raise FileExistsError(f'outputs already exist in {folder}; nothing written')
    rows, checks = [], []
    for D, G in grids.items():
        k = f'{D:%Y-%m-%d}'; idx = C.target_starts(D)
        if len(idx) != len(G): raise RuntimeError(f'{k}: {len(G)} quantile rows for {len(idx)} settlement periods')
        cat, dev = category(G, scored.get(k)); cr = Q.crossing(G)
        checks.append(dict(day=k, category=cat, max_abs_diff_mw=dev, **cr))
        f = pd.DataFrame({'day': k, 'start_utc': [t.isoformat() for t in idx], 'settlement_period': range(1, len(idx) + 1)})
        for j, q in enumerate(Q.GRID): f[Q.qcol(q)] = G[:, j]
        rows.append(f)
    tmp = [p + '.tmp' for p in paths]
    pd.concat(rows).to_csv(tmp[0], index=False, float_format='%.3f')
    ck = pd.DataFrame(checks); ck.to_csv(tmp[1], index=False, float_format='%.6f')
    counts = {c: int((ck['category'] == c).sum()) for c in ('exact', 'close', 'mismatched')}
    man = dict(meta, days=len(ck), counts=counts,
               halfhours_with_crossing=int(ck['halfhours_with_crossing'].sum()),
               largest_crossing_mw=float(ck['largest_crossing_mw'].max()),
               max_abs_diff_mw=float(ck['max_abs_diff_mw'].max()),
               files_sha256={FILES[0]: L.sha(tmp[0]), FILES[1]: L.sha(tmp[1])})
    with open(tmp[2], 'w') as fh: json.dump(man, fh, indent=1)
    for t, p in zip(tmp, paths): os.replace(t, p)
    return paths, man


# ------------------------------------------------------------------ modes ----------------------------------------------
def build_backtest(every=1):
    series, pubs, hol, days_inputs, meta, era5_hh, built = R.load_real(full=True)
    hol = {pd.Timestamp(h).normalize() for h in hol}
    days = list(pd.date_range(R.FIRST, R.LAST))[::every]
    rec, excl = R.build(series, hol, pubs, days_inputs, meta, R.load_rung1(), era5_hh, days)
    if len(rec) != len(days) or excl: sys.exit(f'built {len(rec)} of {len(days)} days; excluded {excl}')
    for D, r in rec.items(): r['cov_cw'] = {**r['cov'], **E5.calendar(r['wx'].index, hol)}   # as E5's main()
    return rec


def run(rec, folder, code, weights, started, mode):
    import models as M
    qmodel = BacktestQuantiles({id(r['ctx']): D for D, r in rec.items()})
    grids = quantiles_all(qmodel, rec)
    meta = dict(study='quantiles (quantiles/PLAN.md, tag quantiles-plan)', mode=mode,
                configuration='chronos2_A (weather study E5, arm A: calendar + weather), quantile grid',
                quantile_levels=Q.GRID, native_quantiles=[float(x) for x in getattr(qmodel.p, 'quantiles', [])] or None,
                check1_mw=dict(exact=EXACT, close=CLOSE), scored_forecasts=os.path.relpath(L.E5_FORECASTS, L.PUBLIC),
                scored_forecasts_sha256=L.E5_FORECASTS_SHA, first_day=f'{min(rec):%Y-%m-%d}', last_day=f'{max(rec):%Y-%m-%d}',
                settings_except_levels={k: v for k, v in M.SETTINGS['chronos2'].items() if k != 'quantile_levels'},
                run_batch=C.RUN_BATCH, model=weights, code_sha256=code, script_sha256=L.sha(os.path.abspath(__file__)),
                run_started_utc=started, written_utc=L.stamp(),
                note='no quantile compared with outturn or prices; outturn read only for each day\'s length',
                attribution=L.ATTRIBUTION)
    return write_all(folder, grids, scored_forecasts(), meta)


def frozen_all():
    code = Q.frozen_all()
    for f in (CODE_OWN,):
        if L.git(L.PRIVATE, 'ls-files', '--error-unmatch', f)[0] or L.git(L.PRIVATE, 'status', '--porcelain', '--', f)[1]:
            sys.exit(f'Refused: {f} must be committed and unchanged.')
        code[f] = L.sha(os.path.join(L.PRIVATE, f))
    return code


def plan_tagged():
    L.git(L.PUBLIC, 'fetch', '-q', 'origin', '--tags')
    if L.git(L.PUBLIC, 'rev-parse', '-q', '--verify', f'refs/tags/{PLAN_TAG}')[0]: sys.exit(f'Refused: tag {PLAN_TAG} not found.')
    return L.git(L.PUBLIC, 'rev-parse', f'{PLAN_TAG}^{{commit}}')[1]


def mode_full():
    started = L.stamp(); L.git(L.PUBLIC, 'pull', '--rebase', '-q')
    if any(os.path.exists(os.path.join(OUT, f)) for f in FILES): sys.exit('Refused: backtest quantiles already exist.')
    plan = plan_tagged(); code = frozen_all(); weights = L.weights_ok(); scored_forecasts()
    rec = build_backtest(); L.say(f'built {len(rec)} days; forecasting')
    paths, man = run(rec, OUT, code, weights, started, f'backtest (plan {PLAN_TAG} at {plan[:7]})')
    L.say(f'check 1: {man["counts"]}; largest difference {man["max_abs_diff_mw"]:.4f} MW; '
          f'crossing in {man["halfhours_with_crossing"]} half-hours, at most {man["largest_crossing_mw"]:.1f} MW')
    if man['counts']['mismatched']: L.say('MISMATCHED DAYS: under the plan, scoring must not run until the cause is recorded in quantiles/REVISIONS.md')
    L.say('pushed ' + L.push(paths, f'Chronos-2 quantiles for the 960 backtest days (quantile study stage 1; check 1: {man["counts"]})'))


def mode_dry():
    started = L.stamp()
    code, clean = Q.code_unchecked(); code[CODE_OWN] = L.sha(os.path.join(L.PRIVATE, CODE_OWN))
    weights = L.weights_ok(); rec = build_backtest(every=L.CHECK_EVERY)
    for f in FILES:
        p = os.path.join(TEST_OUT, f)
        if os.path.exists(p): os.remove(p)
    paths, man = run(rec, TEST_OUT, code, weights, started, 'test' if clean else 'test (code not all committed: unverified)')
    L.say(f'dry run, {man["days"]} days, written to {TEST_OUT} (no git): check 1 {man["counts"]}, '
          f'largest difference {man["max_abs_diff_mw"]:.4f} MW; crossing {man["halfhours_with_crossing"]} half-hours')


def mode_self_test():
    import tempfile
    ok = True
    def rec_(name, good):
        nonlocal ok; ok &= bool(good); print(('PASS ' if good else 'FAIL ') + name, flush=True)
    days = [pd.Timestamp(d) for d in ('2026-03-28', '2026-03-29', '2026-03-30', '2026-10-25')]   # two clock changes
    rec = {}
    for i, D in enumerate(days):
        h, _ = C.horizon(D); T = 12
        rec[D] = dict(ctx=np.full(T, float(i)), y=np.zeros(len(C.target_starts(D))),
                      cov_cw={v: np.zeros(T + h) for v in E5.WX + E5.CAL})
    qm = BacktestQuantiles({id(r['ctx']): D for D, r in rec.items()}, pipeline=Q._StandIn())
    grids = quantiles_all(qm, rec)
    rec_('every day forecast once, with its own number of half-hours',
         set(grids) == set(days) and [len(grids[D]) for D in days] == [48, 46, 48, 50])
    rec_('covariate list restored after the run', tuple(MW.VARS) == tuple(E5.WX) and tuple(R.VARS) == tuple(E5.WX))
    G = grids[days[0]]; med = G[:, Q.GRID.index(0.5)]
    rec_('exact within 0.001 MW', category(G, med + 0.0009)[0] == 'exact')
    rec_('close within 0.01 MW', category(G, med + 0.004)[0] == 'close')
    rec_('mismatched above 0.01 MW', category(G, med + 0.02)[0] == 'mismatched')
    rec_('mismatched on a length difference', category(G, med[:46])[0] == 'mismatched' and category(G, None)[0] == 'mismatched')
    try:
        BacktestQuantiles({id(rec[days[0]]['ctx']): days[0]}, pipeline=Q._StandIn()).forecast(
            [rec[days[0]]['ctx'], rec[days[0]]['ctx']], {v: [np.zeros(12 + C.horizon(days[0])[0])] * 2 for v in MW.VARS}, C.horizon(days[0])[0])
        rec_('a day forecast twice is refused', False)
    except RuntimeError: rec_('a day forecast twice is refused', True)
    scored = {f'{D:%Y-%m-%d}': grids[D][:, Q.GRID.index(0.5)].round(3) for D in days}
    scored['2026-03-30'] = scored['2026-03-30'] + 0.004; scored['2026-10-25'] = scored['2026-10-25'] + 5.0
    with tempfile.TemporaryDirectory() as td:
        paths, man = write_all(td, grids, scored, dict(mode='self-test'))
        rec_('counts by category', man['counts'] == dict(exact=2, close=1, mismatched=1))
        rec_('file hashes recorded', all(man['files_sha256'][f] == L.sha(os.path.join(td, f)) for f in FILES[:2]))
        q = pd.read_csv(paths[0])
        rec_('one row per settlement period, 21 levels', len(q) == 192 and [c for c in q.columns if c.startswith('q')] == [Q.qcol(x) for x in Q.GRID])
        rec_('no temporary files left', not any(f.endswith('.tmp') for f in os.listdir(td)))
        try: write_all(td, grids, scored, dict(mode='self-test')); rec_('existing outputs are not overwritten', False)
        except FileExistsError: rec_('existing outputs are not overwritten', True)
    print('self-test: ' + ('PASS' if ok else 'FAIL')); return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--dry-run', action='store_true'); g.add_argument('--self-test', action='store_true')
    a = ap.parse_args()
    if a.self_test: sys.exit(0 if mode_self_test() else 1)
    mode_dry() if a.dry_run else mode_full()
