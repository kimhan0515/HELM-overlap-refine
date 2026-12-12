"""Bounded calibration refinement of model-selected placements.

Only calibration observations are accepted here. Freeze the returned decision
before evaluating on held-out inputs. The guard retains the incumbent unless
a candidate beats it by the declared margin in both order-balanced passes.
"""
from collections import defaultdict
import math
import statistics


def shortlist(decision,*,limit=3,incumbents=()):
    if type(limit) is not int or limit<1:raise ValueError('Positive shortlist size required')
    rows={row['name']:row for row in decision['alternatives']}
    if set(incumbents)-set(rows):raise ValueError('An incumbent is outside the memory-feasible family')
    ranked=sorted(rows.values(),key=lambda row:(row['scores']['throughput']['seconds'],row['name']))
    names=list(dict.fromkeys([row['name'] for row in ranked[:limit]]+list(incumbents)))
    return [rows[name] for name in names]


def choose_calibrated(candidates,observations,*,incumbent,margin=.02):
    """Choose using four or more trials, two passes, and a fixed safety margin.

    This is an empirical guard, not a statistical guarantee. Raw observations
    and all rejection reasons are returned; no held-out result is consulted.
    """
    rows={row['name']:row for row in candidates}
    if len(rows)!=len(candidates) or incumbent not in rows:raise ValueError('Invalid candidate set/incumbent')
    if not math.isfinite(margin) or not 0<=margin<1:raise ValueError('Invalid refinement margin')
    groups=defaultdict(list);seen=set();shapes=set()
    for record in observations:
        key=(record['name'],record['pass_index'],record['trial'])
        if record['name'] not in rows or key in seen:raise ValueError('Unknown/duplicate calibration trial')
        if record['pass_index'] not in (0,1) or not math.isfinite(record['seconds']) or record['seconds']<=0:
            raise ValueError('Invalid calibration observation')
        seen.add(key);groups[record['name']].append(record)
        shapes.add((record['requests'],record['steps']))
    if len(shapes)!=1:raise ValueError('Calibration shapes must match')
    medians={};pass_medians={}
    for name in rows:
        by_pass={p:[r['seconds'] for r in groups[name] if r['pass_index']==p] for p in (0,1)}
        if any(len(v)<2 for v in by_pass.values()):raise ValueError('Two trials in each calibration pass required')
        medians[name]=statistics.median(r['seconds'] for r in groups[name])
        pass_medians[name]={p:statistics.median(v) for p,v in by_pass.items()}
    reports=[];eligible=[]
    for name in rows:
        gains={p:pass_medians[incumbent][p]/pass_medians[name][p]-1 for p in (0,1)}
        accepted=name==incumbent or min(gains.values())>=margin
        reports.append(dict(name=name,median_seconds=medians[name],pass_seconds=pass_medians[name],
            gains_over_incumbent=gains,eligible=accepted,
            reason='incumbent' if name==incumbent else 'both passes exceed margin' if accepted else 'margin not met in both passes'))
        if accepted:eligible.append((min(gains.values()),-medians[name],name))
    winner=max(eligible)[2]
    return dict(selected=rows[winner],incumbent=incumbent,margin=margin,
        calibration=reports,observations=observations,workload=dict(zip(('requests','steps'),next(iter(shapes)))),
        rule='Maximize worst-pass gain; retain incumbent unless both calibration passes exceed margin',
        limitations='Finite shortlist and empirical guard; held-out validation remains required')
