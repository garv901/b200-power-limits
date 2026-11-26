#!/usr/bin/env python3
"""Thin CLI over `lor mcp call mk.mk-sandbox` for the Lor B200 VM runs (2026-11-26).
  mk.py exec SBX 'cmd' [block_ms]     run, wait up to block_ms (<=45000), print stdout/stderr/status
  mk.py bg SBX 'cmd'                  start in background (output to /work/logs/<key>.log), print process id
  mk.py status SBX PID
  mk.py put SBX LOCAL REMOTE          upload a file by base64 chunks (gpu backend has no file transfer)
  mk.py get SBX REMOTE LOCAL          download by base64 chunks
"""
import base64, json, subprocess, sys, time, uuid


def call(req):
    out = subprocess.run(['lor', 'mcp', 'call', 'mk.mk-sandbox', json.dumps({'request': req})],
                         capture_output=True, text=True)
    try:
        return json.loads(out.stdout)
    except Exception:
        print(out.stdout[-3000:], out.stderr[-3000:], file=sys.stderr)
        raise


def key(tag):
    return f'{tag}-{uuid.uuid4().hex[:12]}'


def exec_(sbx, cmd, block=45000, timeout=None):
    req = {'operation': 'exec', 'sandbox_id': sbx, 'idempotency_key': key('x'), 'command': cmd, 'block_until_ms': block}
    if timeout:
        req['timeout_seconds'] = timeout
    return call(req)


def show(r):
    for k in ('stdout', 'stderr'):
        v = r.get(k) or (r.get('result') or {}).get(k)
        if v:
            sys.stdout.write(v if v.endswith('\n') else v + '\n')
    rest = {k: v for k, v in r.items() if k not in ('stdout', 'stderr')}
    print('#', json.dumps(rest)[:600])


if __name__ == '__main__':
    op, sbx = sys.argv[1], sys.argv[2]
    if op == 'exec':
        show(exec_(sbx, sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 45000))
    elif op == 'bg':
        k = key('bg')
        r = exec_(sbx, f'mkdir -p /work/logs && ( {sys.argv[3]} ) > /work/logs/{k}.log 2>&1', 0, timeout=6 * 3600)
        print(json.dumps(r)[:800]); print('log', f'/work/logs/{k}.log')
    elif op == 'status':
        show(call({'operation': 'process.status', 'sandbox_id': sbx, 'process_id': sys.argv[3]}))
    elif op == 'put':
        data = base64.b64encode(open(sys.argv[3], 'rb').read()).decode()
        remote = sys.argv[4]
        n = 300_000
        r = exec_(sbx, f'mkdir -p $(dirname {remote}) && rm -f {remote}.b64')
        for i in range(0, len(data), n):
            r = exec_(sbx, f"printf '%s' '{data[i:i + n]}' >> {remote}.b64")
            assert (r.get('exit_code', r.get('result', {}).get('exit_code', 0)) in (0, None)), r
        show(exec_(sbx, f'base64 -d {remote}.b64 > {remote} && rm {remote}.b64 && ls -la {remote} && md5sum {remote}'))
        import hashlib; print('local md5', hashlib.md5(open(sys.argv[3], 'rb').read()).hexdigest())
    elif op == 'get':
        remote, local = sys.argv[3], sys.argv[4]
        size = int(exec_(sbx, f'stat -c %s {remote}')['stdout'].strip())
        n = 180_000
        buf = b''
        for off in range(0, size, n):
            r = exec_(sbx, f'dd if={remote} bs=1 skip={off} count={n} status=none 2>/dev/null | base64 -w0' if False else
                      f'tail -c +{off + 1} {remote} | head -c {n} | base64 -w0')
            buf += base64.b64decode(r['stdout'])
        open(local, 'wb').write(buf); print('got', len(buf), 'of', size)
