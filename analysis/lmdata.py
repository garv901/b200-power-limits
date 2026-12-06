"""Loader and helpers shared by the analysis scripts.

Data location: LM_DATA = one or more directories (separated by ':') that hold <set>_<job>_r<rank>.jsonl.
Each jsonl row points to its float32 trace [9 series][2 quantities][nbin]: series 0-7 = the 8 tracer SMs (one per
clock domain), series 8 = all SMs; quantity 0 = SM clock (MHz, from clock64 / globaltimer), 1 = clock-probe ("ruler") FFMA per us.
If a trace path does not exist, the loader looks for it in $LM_TRACES/<job>/.
Only rows with reset_ok (no NVML 0x4 before the launch) are kept. Per-GPU values are medians over events;
tables give median [min, max] over GPUs. No fitted or extrapolated value is used."""
import collections, glob, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIRS = os.environ.get('LM_DATA', os.path.join(ROOT, 'data')).split(':')
FL_B = 64 * 2 * 128 * 256 * 16          # FLOP per MMA batch (64 x M128 N256 K16)

# Jobs that produced results/. Override with JOB_<SET>=<id>.
JOBS = dict(p1='24316', p2='24317', p3='24317', l1='24360', l3='24360', rul='24580', wa='24580', wb='24580', e1s='24604')
JOBS.update(cdx='24792', cds='24789')   # cross-domain throttle (results/cross_domain_throttle.md)
JOBS.update(k='24633', g0='24634', t2='24635', s3='24636', q4='24634')   # ablations (wa / wb reruns: JOB_WA=24633 JOB_WB=24634)
JOBS.update(qd='24672', qt='24672')   # schedule kernel with shared pools (results/schedule_shared_pools.md)
JOBS.update(qo='24802', qk='24802', qcs='24801', qn='24803')   # schedule kernel, light co-runner (results/schedule_light_corunner.md)
JOBS.update(amd_smoke='582155', amd_p1='582173', amd_l1='582173', amd_l3='582173', amd_gv='582173')   # MI300X port, one GPU (amd/README.md; 582174-582176: two more GPUs)
JOBS.update(hm='24857', rep='25297')   # HBM clock under the cap (results/hbm_clock.md)
JOBS.update(gv2_smoke='25723', gv10='25717,25718', gv10u='25736', gv10v='25734')   # GEMV on cayenne (results/gemv_after_burst.md); job lists: comma-separated
JOBS.update({'qgs': '25762', 'qgabA': '25766', 'qgabB': '25766', 'qgo': '25766', 'qgy': '25766', 'qgk': '25766', 'qgt': '25766'})   # GEMV schedule tests (results/schedule_gemv.md)
JOBS.update(qrs='25987', qrk='25994', qrt='25994')   # GEMV reuse sweep (plans/gemv_reuse_sweep.md); 25985: first try, reuse rows slowed by 64-bit divisions in the producer
def job(kind): return os.environ.get(f'JOB_{kind.upper()}', JOBS[kind])


def _trace(path, jb):
    if os.path.exists(path): return path
    alt = os.path.join(os.environ.get('LM_TRACES', ''), jb, os.path.basename(path))
    return alt if os.path.exists(alt) else path


def files(kind, jb):
    """The jsonl files of set <kind> and job <jb> in LM_DATA (jb can be a comma-separated list of jobs). Warns on stderr when there is none."""
    if ',' in str(jb): return [f for j in str(jb).split(',') for f in files(kind, j.strip())]
    fs = [f for d in DIRS for f in sorted(glob.glob(f'{d}/{kind}_{jb}_r*.jsonl'))]
    if not fs:
        print(f'warning: no {kind}_{jb}_r*.jsonl in LM_DATA={":".join(DIRS)} (set JOB_{kind.upper()}=<job id>)', file=sys.stderr)
    return fs


def load(kind, jb=None):
    """The rows of set <kind>, job <jb> (default: job(kind), i.e. JOB_<KIND> or JOBS). A comma-separated list loads each job."""
    jb = str(jb or job(kind))
    if ',' in jb: return [r for j in jb.split(',') for r in load(kind, j.strip())]
    rows = []
    for f in files(kind, jb):
        rk = int(f.rsplit('_r', 1)[1].split('.')[0])
        cf = f[:-6] + '.cfg'
        cfg = [l.split() for l in open(cf if os.path.exists(cf) else f'{ROOT}/cfg/{kind}_r{rk}.txt')]
        for l in open(f):
            r = json.loads(l)
            if not r['reset_ok']: continue
            r['gpu'] = r.get('gpu_id', r['bus'][5:7]); r['rank'] = rk   # gpu_id: MI300X rows (host:uuid; every node has one GPU on the same bus)
            r['cfg'] = dict(t.split('=', 1) for t in cfg[r['idx']])
            r['tr'] = np.fromfile(_trace(r['trace'], jb), dtype=np.float32).reshape(9, 2, r['nbin'])
            r['t'] = (np.arange(r['nbin']) + 0.5) * r['bin_us'] * 1e-3
            r['ph_end_ms'] = r['ph_start_ms'][1:] + [r['total_ms']]
            rows.append(r)
    return rows


# ---- trace windows
def heavy(r): return [i for i, k in enumerate(r['ph_kind']) if k == 1]
def wmed(r, a, b, q=0, d=8):
    """Median of trace (series d, quantity q) over the 0.1 ms bins in [a, b) ms; bins with no sample are skipped."""
    x = r['tr'][d, q]; m = (r['t'] >= a) & (r['t'] < b) & (x > 0)
    return float(np.median(x[m])) if m.any() else np.nan
def smooth(x, k):
    x = np.where(x > 0, x, np.nan); c = np.convolve(np.nan_to_num(x), np.ones(k), 'same'); n = np.convolve(~np.isnan(x), np.ones(k), 'same')
    return np.where(n > 0, c / np.maximum(n, 1), np.nan)
def flag4(r, a, b, last=False):
    """First (or last) NVML sample time in [a, b) ms with clocks-event reason 0x4 (SW power cap)."""
    t = np.array(r['nv_t_ms']); s = np.array(r['nv_rsn']); m = (t >= a) & (t < b) & ((s & 4) > 0)
    return float((t[m].max() if last else t[m].min())) if m.any() else np.nan


def burst_event(r, i=None):
    """One burst: first-ms clock, fast plateau (2-10 ms), late clock (last 10 ms or quarter), t_on, 0x4 times, TFLOPS.
    t_on = first t >= 10 ms where the 1 ms-smoothed clock stays > 1 % below the plateau for >= 2 ms."""
    i = heavy(r)[0] if i is None else i; a, b = r['ph_start_ms'][i], r['ph_end_ms'][i]; bms = r['bin_us'] * 1e-3
    plat = wmed(r, a + 2, a + 10); clk = smooth(r['tr'][8, 0], max(1, int(round(1 / bms)))); k = int(round(2 / bms)); ton = np.nan
    for j in np.where((r['t'] >= a + 10) & (r['t'] < b))[0]:
        seg = clk[j:j + k]
        if len(seg) == k and np.all(seg < 0.99 * plat) and r['t'][j + k - 1] < b: ton = r['t'][j] - a; break
    return dict(first=wmed(r, a, a + 1), plat=plat, late=wmed(r, b - min(10, (b - a) / 4), b), ton=ton,
                f4on=flag4(r, a, b + 1000) - a, f4off=flag4(r, a, b + 1000, last=True) - b,
                tf=r['ph_batches'][i] * r.get('fl_b', FL_B) / ((b - a) * 1e-3) * 1e-12, a=a, b=b)   # fl_b: FLOP per batch of the MI300X kernel


# ---- aggregation
def bygpu(rows, fn):
    """{gpu: median over that GPU's rows of fn(row)}; rows where fn returns None are skipped."""
    g = collections.defaultdict(list)
    for r in rows:
        v = fn(r)
        if v is not None: g[r['gpu']].append(v)
    return {k: float(np.nanmedian(v)) for k, v in g.items()}
def stats(per):
    v = [x for x in (per.values() if isinstance(per, dict) else per) if x == x]
    return (float(np.median(v)), min(v), max(v)) if v else (np.nan,) * 3
def F(per, f='%.0f'):
    """'median [min, max]' over GPUs."""
    m = stats(per); return 'n/a' if m[0] != m[0] else f'{f % m[0]} [{f % m[1]}, {f % m[2]}]'
def ratio(num, den): return {g: v / den[g] for g, v in num.items() if g in den}
def sel(rows, **kw): return [r for r in rows if all(r['cfg'].get(k) == str(v) for k, v in kw.items())]
def table(hdr, body):
    print('| ' + ' | '.join(hdr) + ' |\n|' + '---|' * len(hdr))
    for row in body: print('| ' + ' | '.join(str(x) for x in row) + ' |')
def h2(s): print(f'\n## {s}\n')
