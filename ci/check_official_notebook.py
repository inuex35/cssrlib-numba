"""Assert the executed official RtkAndPppExample notebook is healthy.

Usage: python ci/check_official_notebook.py <executed.ipynb>

The current notebook reports the status and number of fixed integer
combinations, followed by the position error. Integer combinations are
not the old SD ambiguity count: the unchanged C++ frontend was measured
at 28/28 (RTK) and 12/22 (PPP-RTK). Keep the position-error limits and
require at least these baseline counts. The legacy format retains its
original ambiguity-count limits.
"""
import json
import re
import sys

LIMITS = [
    ('Part 1 (RTK)', 0.05, 20, 28, 28),
    ('Part 2 (PPP-RTK)', 0.15, 15, 12, 22),
]

with open(sys.argv[1]) as stream:
    nb = json.load(stream)
texts = []
for cell in nb['cells']:
    if cell['cell_type'] != 'code':
        continue
    for out in cell.get('outputs', []):
        if out.get('output_type') == 'error':
            sys.exit('FAIL: cell raised %s: %s'
                     % (out.get('ename'), out.get('evalue')))
        if out.get('output_type') == 'stream':
            texts.append(''.join(out.get('text', [])))
        elif out.get('output_type') in ('execute_result', 'display_data'):
            texts.append(''.join(out.get('data', {}).get('text/plain', [])))
blob = '\n'.join(texts)

# The status and final position error must be adjacent, so an earlier
# successful fix cannot accidentally be paired with a later float result.
number = r'[0-9]+(?:\.[0-9]+)?'
current = re.findall(
    r'^[ \t]*(full|partial|float)[ \t]*\|[ \t]*(\d+)/(\d+)'
    r'[ \t]+integer combinations fixed[ \t]*\n[\s]*'
    r'Position error[ \t]+2D=[ \t]*(' + number + r')[ \t]*m[ \t]+'
    r'3D=[ \t]*(' + number + r')[ \t]*m[ \t]*$', blob, re.MULTILINE)
legacy = re.findall(
    r'(?:FIXED|MAP)\s+2D=\s*(' + number + r')\s+3D=\s*(' + number + r')\s*m\s*'
    r'\((\d+)\s+(?:grouped\s+)?(?:SD|DD)\s+ambiguities\)', blob)

ok = True
if current or 'Position error' in blob:
    if len(current) != len(LIMITS):
        sys.exit('FAIL: expected %d integer-fix result pairs, found %d'
                 % (len(LIMITS), len(current)))
    for (label, limit, _, min_fixed, min_total), (status, n, total, _, d3) in zip(LIMITS, current):
        n, total, d3 = int(n), int(total), float(d3)
        valid_status = ((status == 'full' and n == total) or
                        (status == 'partial' and 0 < n < total))
        passed = (valid_status and n >= min_fixed and total >= min_total
                  and d3 < limit and (label != LIMITS[0][0] or status == 'full'))
        ok &= passed
        print('%s: %s %d/%d fixed (min %d/%d), 3D=%.3f m (limit %.3f) ... %s'
              % (label, status, n, total, min_fixed, min_total, d3, limit,
                 'OK' if passed else 'FAIL'))
else:
    if len(legacy) != len(LIMITS):
        sys.exit('FAIL: expected %d FIXED/MAP result lines, found %d'
                 % (len(LIMITS), len(legacy)))
    for (label, limit, min_amb, _, _), (_, d3, n) in zip(LIMITS, legacy):
        n, d3 = int(n), float(d3)
        passed = d3 < limit and n >= min_amb
        ok &= passed
        print('%s: FIX 3D=%.3f m (limit %.3f), %d SD ambiguities (min %d) ... %s'
              % (label, d3, limit, n, min_amb, 'OK' if passed else 'FAIL'))
if not ok:
    sys.exit('FAIL: official notebook metrics out of bounds')
print('PASS')
