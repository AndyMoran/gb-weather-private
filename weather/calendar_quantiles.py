"""
Chronos-2 quantiles for live days, alongside the issued medians (imbalance_cost/REVISIONS.md 19). Committed before it
runs. It changes nothing in calendar_live.py, calendar_study.py, models_weather.py, run_weather.py or code/models.py,
whose hashes the issued forecasts record: it imports them unchanged and only adds a second output.

Why: every forecast in the benchmark so far is Chronos-2's median. Whether its quantiles carry useful information
(for example, ranking a battery's hours by an upper quantile) can be tested cleanly only on days no model could have
seen. This script records the quantiles for the live window, so that test can be planned and run later. It decides
nothing and scores nothing.

For each target day D it rebuilds exactly the inputs calendar_live.py used (its build_day, imported unchanged, with
the same hash checks on demand and weather), loads the same pinned Chronos-2 pipeline, and asks for the quantile grid
below instead of the median alone. Before writing, the grid's 0.5 quantile must equal the median calendar_live.py
wrote for D, to the 0.001 MW its file records; if not, nothing is written for D. Quantile crossing is recorded, never
repaired.

Writes, in the public repository,
  imbalance_cost/calendar_quantiles/<D>.csv    start_utc, settlement_period, q01 ... q99 (MW)
  imbalance_cost/calendar_quantiles/<D>.json   mode, times, the grid, the median check, the issued record's hashes
  imbalance_cost/calendar_quantiles/manifest.csv
then commits as Andy Moran and pushes, as calendar_live.py does. A day counts as made only when its CSV, its JSON (whose
hash of the CSV matches) and one manifest row all agree; the CSV and JSON are written to temporary files and moved into
place together, and the manifest row comes last. A day made but not yet on GitHub is pushed on the next run; a day
written part-way is cleared and remade; files and manifest that disagree stop the run for a person to inspect. Each
run pulls before it checks what exists.

Issued or reconstructed, as for the medians: a quantile file pushed before 00:00 UK time on D is "issued"; anything
made later is "reconstructed", whatever the median's own mode.

Modes, in `gbwx`, from anywhere:
    python weather/calendar_quantiles.py                       tomorrow's quantiles, issued (after calendar_live.py)
    python weather/calendar_quantiles.py --reconstruct A B     days A to B whose deadline has passed, reconstructed
    python weather/calendar_quantiles.py --dry-run --day D     build, forecast and check D; write to
                                                               ~/gb-weather-data/calendar_quantiles_test/, no git
    python weather/calendar_quantiles.py --self-test           slicing, grid and median-check logic on a stand-in
                                                               pipeline; no model
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import calendar_live as L                                     # imported unchanged: inputs, checks, push, deadlines
E5, R, MW, C, I = L.E5, L.R, L.MW, L.C, L.I

OUT_REL = os.path.join('imbalance_cost', 'calendar_quantiles')
OUT = os.path.join(L.PUBLIC, OUT_REL)
TEST_OUT = os.path.expanduser('~/gb-weather-data/calendar_quantiles_test')
GRID = [0.01, 0.05] + [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.95, 0.99]   # 21 levels, 0.5 included
MEDIAN_TOL = 0.0005                                            # MW: the issued file records three decimals
CODE_OWN = 'weather/calendar_quantiles.py'


def qcol(q): return f'q{int(round(q * 100)):02d}'


# ------------------------------------------------------------------ the forecast ---------------------------------------
class QuantileChronos2:
    """Calls the pinned Chronos-2 pipeline exactly as models_weather.Chronos2W.forecast does, with the quantile grid in
    place of [0.5]. Returns the median to run_weather.model_forecasts, so its batching and slicing are unchanged, and
    keeps the full grid of the last call in .last."""
    name = 'chronos2'

    def __init__(self, pipeline=None):
        self.p = pipeline if pipeline is not None else MW.get('chronos2').p
        self.last = None

    def forecast(self, contexts, cov, h):
        import models as M
        MW._check(cov, contexts, h); s = M.SETTINGS['chronos2']; T = len(contexts[0])
        inputs = [{'target': np.asarray(x, float),
                   'past_covariates': {v: np.asarray(cov[v][k][:T], float) for v in MW.VARS},
                   'future_covariates': {v: np.asarray(cov[v][k][T:], float) for v in MW.VARS}}
                  for k, x in enumerate(contexts)]
        q, _ = self.p.predict_quantiles(inputs, prediction_length=h, quantile_levels=GRID,
                                        batch_size=s['batch_size'], context_length=s['context_length'],
                                        cross_learning=s['cross_learning'], limit_prediction_length=s['limit_prediction_length'])
        full = np.stack([np.asarray(t)[0, :, :] for t in q]).astype(float)        # days x steps x levels
        if full.shape[1:] != (h, len(GRID)): raise ValueError(f'Chronos-2 returned shape {full.shape}, expected (*, {h}, {len(GRID)})')
        self.last = full
        return full[:, :, GRID.index(0.5)]


def quantiles_for(qmodel, D, r):
    """The grid for D's target half-hours, sliced exactly as model_forecasts slices the median."""
    med = E5.run_arm(qmodel, {D: r}, E5.WX + E5.CAL, 'cov_cw')[D]
    h, first = C.horizon(D)
    Q = qmodel.last[0, first:first + len(r['y']), :]
    if Q.shape != (len(r['y']), len(GRID)) or not np.isfinite(Q).all(): raise RuntimeError(f'{D:%Y-%m-%d}: quantiles not finite or wrong shape')
    if not np.array_equal(Q[:, GRID.index(0.5)], med): raise RuntimeError(f'{D:%Y-%m-%d}: sliced median differs from the returned one')
    return Q


def median_check(Q, issued_csv):
    """The grid's 0.5 quantile against the median calendar_live.py wrote for D."""
    issued = pd.read_csv(issued_csv)[L.COL].to_numpy(float)
    if len(issued) != len(Q): return dict(passed=False, reason=f'{len(issued)} issued periods, {len(Q)} forecast')
    dev = float(np.max(np.abs(np.round(Q[:, GRID.index(0.5)], 3) - issued)))
    return dict(passed=bool(dev <= MEDIAN_TOL), max_abs_diff_mw=dev)


def crossing(Q):
    d = np.diff(Q, axis=1)
    return dict(halfhours_with_crossing=int((d < 0).any(axis=1).sum()), largest_crossing_mw=float(max(0.0, -d.min())))


# ------------------------------------------------------------------ writing --------------------------------------------
def paths_for(folder, D):
    return (os.path.join(folder, f'{D:%Y-%m-%d}.csv'), os.path.join(folder, f'{D:%Y-%m-%d}.json'),
            os.path.join(folder, 'manifest.csv'))


def manifest_rows(man, D):
    if not os.path.exists(man): return []
    with open(man) as fh: return [l for l in fh.read().splitlines()[1:] if l.startswith(f'{D:%Y-%m-%d},')]


def day_state(folder, D):
    """absent: nothing for D. partial: a CSV or JSON without its manifest row (a write that stopped part-way).
    complete: CSV; JSON whose target_day is D and whose quantiles_sha256 matches the CSV; exactly one manifest row
    whose day, mode, time and hash all equal the JSON's.
    inconsistent: anything else (the run stops; a person must look)."""
    p_csv, p_json, man = paths_for(folder, D); rows = manifest_rows(man, D)
    have = os.path.exists(p_csv), os.path.exists(p_json)
    if not any(have) and not rows: return 'absent'
    if not rows: return 'partial'
    if all(have) and len(rows) == 1:
        h = L.sha(p_csv); f = rows[0].split(',')
        with open(p_json) as fh: j = json.load(fh)
        if (len(f) == 4 and f[0] == f'{D:%Y-%m-%d}' and j.get('target_day') == f[0] and j.get('mode') == f[1]
                and j.get('written_utc') == f[2] and j.get('quantiles_sha256') == h and f[3] == h): return 'complete'
    return 'inconsistent'


def on_github(paths):
    """Every path is committed, unchanged, and its last commit is on origin/main. Pass a day's CSV and JSON only: the
    manifest gains a row every day, so its state says nothing about one day."""
    L.git(L.PUBLIC, 'fetch', '-q', 'origin')
    for p in paths:
        rel = os.path.relpath(p, L.PUBLIC)
        c, h = L.git(L.PUBLIC, 'log', '-1', '--format=%H', '--', rel)
        if c or not h or L.git(L.PUBLIC, 'merge-base', '--is-ancestor', h, 'origin/main')[0]: return False
        if L.git(L.PUBLIC, 'status', '--porcelain', '--', rel)[1]: return False
    return True


def drop_manifest_row(man, D):
    """Remove D's rows from a manifest, keeping every other day's (dry runs only)."""
    if not os.path.exists(man): return
    with open(man) as fh: lines = fh.read().splitlines()
    keep = lines[:1] + [l for l in lines[1:] if not l.startswith(f'{D:%Y-%m-%d},')]
    with open(man, 'w') as fh: fh.write('\n'.join(keep) + '\n')


def clear_partial(folder, D):
    for p in paths_for(folder, D)[:2]:
        if os.path.exists(p): os.remove(p)


def write_day(folder, D, Q, rec):
    """CSV and JSON go to temporary files first and are moved into place together; the manifest row is appended last,
    so a day is complete only once all three agree (day_state)."""
    os.makedirs(folder, exist_ok=True)
    if ',' in rec['mode'] or ',' in rec['written_utc']: raise ValueError('manifest fields must not contain commas')
    rec['target_day'] = f'{D:%Y-%m-%d}'
    idx = C.target_starts(D)
    out = pd.DataFrame({'start_utc': [t.isoformat() for t in idx], 'settlement_period': range(1, len(idx) + 1)})
    for j, q in enumerate(GRID): out[qcol(q)] = Q[:, j]
    p_csv, p_json, man = paths_for(folder, D)
    t_csv, t_json = p_csv + '.tmp', p_json + '.tmp'
    out.to_csv(t_csv, index=False, float_format='%.3f')
    rec['quantiles_sha256'] = L.sha(t_csv)
    with open(t_json, 'w') as fh: json.dump(rec, fh, indent=1)
    os.replace(t_csv, p_csv); os.replace(t_json, p_json)
    new = not os.path.exists(man)
    with open(man, 'a') as m:
        if new: m.write('target_day,mode,written_utc,quantiles_sha256\n')
        m.write(f'{D:%Y-%m-%d},{rec["mode"]},{rec["written_utc"]},{rec["quantiles_sha256"]}\n')
    return [p_csv, p_json, man]


def record(D, mode, prov, check, cross, code, weights, started, pipeline):
    import models as M
    issued_json = os.path.join(L.OUT, f'{D:%Y-%m-%d}.json')
    issued = json.load(open(issued_json)) if os.path.exists(issued_json) else {}
    return dict(target_day=f'{D:%Y-%m-%d}', mode=mode, configuration='chronos2_A (weather study E5, arm A), quantile grid',
                quantile_levels=GRID, native_quantiles=[float(x) for x in getattr(pipeline, 'quantiles', [])] or None,
                median_check=check, quantile_crossing=cross, issue_deadline_uk=str(L.deadline(D)),
                run_started_utc=started, written_utc=L.stamp(), **prov,
                median_record=os.path.relpath(issued_json, L.PUBLIC), median_mode=issued.get('mode'),
                median_forecasts_sha256=issued.get('forecasts_sha256'),
                settings_except_levels={k: v for k, v in M.SETTINGS['chronos2'].items() if k != 'quantile_levels'},
                model=weights, code_sha256=code, script_sha256=L.sha(os.path.abspath(__file__)), attribution=L.ATTRIBUTION)


# ------------------------------------------------------------------ modes ----------------------------------------------
def frozen_all():
    code = L.frozen()
    c, out = L.git(L.PRIVATE, 'status', '--porcelain', '--', CODE_OWN)
    if L.git(L.PRIVATE, 'ls-files', '--error-unmatch', CODE_OWN)[0] or out: sys.exit(f'Refused: {CODE_OWN} must be committed and unchanged.')
    code[CODE_OWN] = L.sha(os.path.join(L.PRIVATE, CODE_OWN))
    return code


def make(D, qmodel, series, hol, mode, code, weights, started, folder=OUT, need_committed=True, before_write=None):
    issued_csv = os.path.join(L.OUT, f'{D:%Y-%m-%d}.csv')
    if not os.path.exists(issued_csv): raise LookupError('no median for D yet (calendar_live.py makes it first)')
    st_ = day_state(folder, D)
    if st_ == 'partial': clear_partial(folder, D)
    elif st_ != 'absent': raise ValueError(f'quantiles for D are {st_}; not remade')
    r, prov = L.build_day(D, series, hol, need_committed=need_committed)
    Q = quantiles_for(qmodel, D, r)
    check = median_check(Q, issued_csv)
    if not check['passed']: raise ValueError(f'grid median differs from the issued median ({check})')
    if before_write: before_write()                         # e.g. the issue deadline, checked before anything is written
    return write_day(folder, D, Q, record(D, mode, prov, check, crossing(Q), code, weights, started, qmodel.p))


def mode_daily():
    started = L.stamp(); now = pd.Timestamp.now(tz=C.UK)
    D = now.normalize().tz_localize(None) + pd.Timedelta(days=1)
    if not L.FIRST_LIVE <= D <= L.LAST_LIVE: L.say(f'{D:%Y-%m-%d} is outside the live window; nothing to do'); return
    L.git(L.PUBLIC, 'pull', '--rebase', '-q')                 # pull first, so a day made elsewhere is seen
    st_ = day_state(OUT, D)
    if st_ == 'inconsistent': sys.exit(f'{D:%Y-%m-%d}: quantile files and manifest disagree; nothing done, please inspect')
    if st_ == 'complete':
        paths = list(paths_for(OUT, D))
        if on_github(paths[:2]): L.say(f'{D:%Y-%m-%d}: quantiles already made and pushed; nothing to do'); return
        L.say(f'{D:%Y-%m-%d}: quantiles made but not on GitHub; pushing again')
        L.say('pushed ' + L.push(paths, f'Chronos-2 quantiles for {D:%Y-%m-%d} (push retried)')); return
    L.check_passed(); code = frozen_all()
    weights = L.weights_ok(); qmodel = QuantileChronos2()
    def in_time():
        if pd.Timestamp.now(tz=C.UK) >= L.deadline(D): sys.exit(f'{D:%Y-%m-%d}: past the issue deadline; use --reconstruct')
    try:
        paths = make(D, qmodel, I.load_indo(L.INDO_CACHE)[0], L.holidays(), 'issued', code, weights, started, before_write=in_time)
    except LookupError as e:
        sys.exit(f'{D:%Y-%m-%d}: not ready ({e}); the next scheduled run will try again')
    L.say(f'{D:%Y-%m-%d}: quantiles issued, pushed {L.push(paths, f"Chronos-2 quantiles for {D:%Y-%m-%d}")} at {L.stamp()}')


def mode_reconstruct(a, b):
    started = L.stamp(); L.git(L.PUBLIC, 'pull', '--rebase', '-q'); L.check_passed(); code = frozen_all(); weights = L.weights_ok()
    now = pd.Timestamp.now(tz=C.UK); series = I.load_indo(L.INDO_CACHE)[0]; hol = L.holidays(); qmodel = QuantileChronos2()
    paths, done, refused = [], [], []
    for D in pd.date_range(max(pd.Timestamp(a), L.FIRST_LIVE), min(pd.Timestamp(b), L.LAST_LIVE)):
        if now < L.deadline(D): refused.append((D, 'its issue deadline has not passed')); continue
        st_ = day_state(OUT, D)
        if st_ == 'complete':
            if not on_github(paths_for(OUT, D)[:2]): paths += list(paths_for(OUT, D)); L.say(f'{D:%Y-%m-%d}: made earlier, not on GitHub; pushing')
            continue
        if st_ == 'inconsistent': refused.append((D, 'quantile files and manifest disagree; please inspect')); continue
        try:
            paths += make(D, qmodel, series, hol, 'reconstructed', code, weights, started)
        except (LookupError, ValueError, RuntimeError) as e:
            refused.append((D, str(e))); continue
        done.append(D); L.say(f'{D:%Y-%m-%d}: quantiles reconstructed')
    for D, why in refused: L.say(f'{D:%Y-%m-%d}: not made ({why})')
    if paths:
        what = f'{done[0]:%Y-%m-%d} to {done[-1]:%Y-%m-%d}' if done else 'push retried'
        L.say('pushed ' + L.push(sorted(set(paths)), f'Chronos-2 quantiles reconstructed: {what}'))


def code_unchecked():
    """Code hashes without requiring a commit, and whether every file is committed and unchanged (dry runs only)."""
    files = [(L.PRIVATE, f) for f in L.CODE_PRIVATE + (CODE_OWN,)] + [(L.PUBLIC, f) for f in L.CODE_PUBLIC]
    clean = all(not L.git(r, 'ls-files', '--error-unmatch', f)[0] and not L.git(r, 'status', '--porcelain', '--', f)[1] for r, f in files)
    return {f: L.sha(os.path.join(r, f)) for r, f in files}, clean


def mode_dry(day):
    started = L.stamp(); D = pd.Timestamp(day)
    code, clean = code_unchecked(); weights = L.weights_ok()
    clear_partial(TEST_OUT, D); drop_manifest_row(paths_for(TEST_OUT, D)[2], D)   # reset this day only
    paths = make(D, QuantileChronos2(), I.load_indo(L.INDO_CACHE)[0], L.holidays(),
                 'test' if clean else 'test (code not all committed: unverified)', code, weights, started,
                 folder=TEST_OUT, need_committed=False)
    rec = json.load(open(paths[1]))
    L.say(f'{D:%Y-%m-%d}: test quantiles written to {paths[0]} (no git); median check {rec["median_check"]}; '
          f'crossing {rec["quantile_crossing"]}')


class _StandIn:
    """A stand-in for Chronos2Pipeline.predict_quantiles: level q at step t is 1000*t + 100*q, per series."""
    quantiles = GRID
    def predict_quantiles(self, inputs, prediction_length, quantile_levels, **kw):
        t = np.arange(prediction_length)[:, None]; q = np.asarray(quantile_levels)[None, :]
        return [(1000.0 * t + 100.0 * q + k)[None, :, :] for k, _ in enumerate(inputs)], None


def mode_self_test():
    import tempfile
    ok = True
    def rec(name, good):
        nonlocal ok; ok &= bool(good); print(('PASS ' if good else 'FAIL ') + name, flush=True)
    rec('grid has 21 increasing levels and includes 0.5', len(GRID) == 21 and GRID == sorted(GRID) and 0.5 in GRID
        and len(set(GRID)) == 21 and GRID[0] == 0.01 and GRID[-1] == 0.99)
    rec('column names', [qcol(q) for q in (0.01, 0.05, 0.5, 0.95, 0.99)] == ['q01', 'q05', 'q50', 'q95', 'q99'])
    qm = QuantileChronos2(pipeline=_StandIn())
    MW.VARS = ['a']; ctx = [np.zeros(10), np.ones(10)]; cov = {'a': [np.zeros(16), np.zeros(16)]}
    med = qm.forecast(ctx, cov, 6)
    rec('forecast returns the median and keeps the grid', med.shape == (2, 6) and qm.last.shape == (2, 6, 21)
        and np.allclose(med[1], 1000 * np.arange(6) + 50 + 1) and np.allclose(qm.last[0, 2, 0], 2000 + 1))
    MW.VARS = R.VARS
    Q = np.tile(np.array(GRID) * 100, (48, 1)) + 30000
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'm.csv')
        pd.DataFrame({L.COL: np.round(Q[:, GRID.index(0.5)], 3)}).to_csv(p, index=False, float_format='%.3f')
        rec('median check passes when the medians match', median_check(Q, p)['passed'])
        Q2 = Q.copy(); Q2[7, GRID.index(0.5)] += 0.01
        rec('median check fails on a 0.01 MW difference', not median_check(Q2, p)['passed'])
        rec('median check fails on a length mismatch', not median_check(Q[:46], p)['passed'])
    rec('no crossing in an ordered grid', crossing(Q)['halfhours_with_crossing'] == 0)
    Q3 = Q.copy(); Q3[5, 3] = Q3[5, 4] + 2.0
    c3 = crossing(Q3); rec('crossing counted, not repaired', c3['halfhours_with_crossing'] == 1 and abs(c3['largest_crossing_mw'] - 2.0) < 1e-9
                         and Q3[5, 3] == Q[5, 4] + 2.0)
    # completion: absent, partial, complete, inconsistent; no temporary files left behind
    with tempfile.TemporaryDirectory() as td:
        D = pd.Timestamp('2026-12-01'); n = len(C.target_starts(D)); Qd = np.tile(np.array(GRID) * 100, (n, 1)) + 30000
        rec('state absent before any write', day_state(td, D) == 'absent')
        write_day(td, D, Qd, dict(mode='test', written_utc='x'))
        rec('state complete after a write', day_state(td, D) == 'complete' and not any(f.endswith('.tmp') for f in os.listdir(td)))
        p_csv, p_json, man = paths_for(td, D)
        with open(man) as fh: lines = fh.read().splitlines()
        with open(man, 'w') as fh: fh.write('\n'.join(lines[:1]) + '\n')
        rec('state partial when the manifest row is missing', day_state(td, D) == 'partial')
        clear_partial(td, D); rec('partial cleared', day_state(td, D) == 'absent')
        write_day(td, D, Qd, dict(mode='test', written_utc='x'))
        with open(p_csv, 'a') as fh: fh.write('tampered\n')
        rec('state inconsistent when the CSV no longer matches its hash', day_state(td, D) == 'inconsistent')
        D2 = D + pd.Timedelta(days=1); write_day(td, D2, Qd[:len(C.target_starts(D2))], dict(mode='test', written_utc='y'))
        rec('another day\'s row does not change this day\'s state', day_state(td, D2) == 'complete' and day_state(td, D) == 'inconsistent')
        clear_partial(td, D); drop_manifest_row(man, D)
        rec('resetting one day keeps the other days\' rows', day_state(td, D) == 'absent' and day_state(td, D2) == 'complete')
        write_day(td, D, Qd, dict(mode='test', written_utc='x'))
        j = json.load(open(p_json)); j['mode'] = 'issued'; json.dump(j, open(p_json, 'w'))
        rec('mode in the JSON differs from the manifest: inconsistent', day_state(td, D) == 'inconsistent')
        j['mode'] = 'test'; j['target_day'] = '2026-12-02'; json.dump(j, open(p_json, 'w'))
        rec('target_day differs from the file\'s day: inconsistent', day_state(td, D) == 'inconsistent')
        try: write_day(td, D2 + pd.Timedelta(days=1), Qd, dict(mode='a,b', written_utc='z')); rec('commas refused', False)
        except ValueError: rec('commas refused', True)
    print('self-test: ' + ('PASS' if ok else 'FAIL')); return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--reconstruct', nargs=2, metavar=('FIRST', 'LAST'))
    g.add_argument('--dry-run', action='store_true'); g.add_argument('--self-test', action='store_true')
    ap.add_argument('--day', help='with --dry-run: the target day')
    a = ap.parse_args()
    if a.self_test: sys.exit(0 if mode_self_test() else 1)
    if a.dry_run:
        if not a.day: sys.exit('--dry-run needs --day')
        mode_dry(a.day)
    elif a.reconstruct: mode_reconstruct(*a.reconstruct)
    else: mode_daily()
