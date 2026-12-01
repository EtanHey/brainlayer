import csv, sys
with open(sys.argv[1], newline='') as fh:
    rows = list(csv.DictReader(fh))
c = [float(x) for x in sys.argv[2].split(',')]  # tab centres px at rest
t0, t1 = float(sys.argv[3]), float(sys.argv[4])
def tabs(x):
    if x <= c[0]: return 0.0
    for i in range(len(c) - 1):
        if x <= c[i + 1]: return i + (x - c[i]) / (c[i + 1] - c[i])
    return float(len(c) - 1)
worst = (0, None); prev = None; jumps = []; cross = []
for r in rows:
    t = float(r['t']); page = -float(r['page'])
    if not (t0 <= t <= t1) or not r['sel_x_px']: continue
    s = tabs(float(r['sel_x_px']))
    e = abs(page - s)
    if e > worst[0]: worst = (e, t, page, s)
    if prev:
        if abs(s - prev[1]) > 0.2: jumps.append((round(t, 3), round(prev[1], 2), round(s, 2), round(page, 3)))
        for h in (0.5, 1.5):
            if (prev[2] - h) * (page - h) < 0: cross.append((round(t, 3), h))
    prev = (t, s, page)
if worst[1] is None:
    print('worst |page - selection|: no frame with a measured selection in the window')
else:
    gap, at, page_at, selection_at = worst
    print(f'worst |page - selection| = {gap:.3f} tabs at t={at:.3f} (page {page_at:.3f}, selection {selection_at:.3f})')
print('selection steps > 0.2 tab in one frame:', jumps)
print('page halfway crossings:', cross)
