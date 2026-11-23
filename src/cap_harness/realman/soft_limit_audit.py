"""Independent controller-coordinate bounds audit; no motion or pose clipping."""
from __future__ import annotations
import math

from .sim2real import outside_limits, urdf_to_controller_deg

# Floating point conversion noise only. This is not a tracking-error allowance.
NUMERICAL_TOLERANCE_DEG = 1e-6


def audit_records(records, mapping, bounds, *, sequence_axis="time_s"):
    if sequence_axis not in ("time_s","waypoint_index"):
        raise ValueError("unknown record sequence axis")
    counts={side:0 for side in ('left','right')}
    extrema={side:[[math.inf,-math.inf] for _ in range(7)] for side in counts}
    previous=-math.inf
    violations={}
    samples=0
    max_excess=0.0
    for record in records:
        stamp=record[sequence_axis]
        if type(stamp) not in (int,float) or not math.isfinite(stamp) or stamp < 0 or stamp < previous:
            raise ValueError('records must have finite monotone nonnegative times')
        previous=stamp
        side=record['arm']
        if side not in counts:raise ValueError('unknown arm in evidence')
        q=urdf_to_controller_deg(record['q_urdf_rad'],mapping['arms'][side])
        # Validate every supplied limit even when no violation is found.
        outside_limits(q,bounds[side])
        counts[side]+=1;samples+=1
        for i,(value,(lo,hi)) in enumerate(zip(q,bounds[side])):
            extrema[side][i][0]=min(extrema[side][i][0],value)
            extrema[side][i][1]=max(extrema[side][i][1],value)
            excess=max(lo-value,value-hi,0.)
            max_excess=max(max_excess,excess)
            if excess <= NUMERICAL_TOLERANCE_DEG:continue
            key=(side,i,record['stage'])
            summary=violations.setdefault(key,{'arm':side,'joint_index':i,'stage':record['stage'],
                'first_'+sequence_axis:stamp,'last_'+sequence_axis:stamp,'records':0,'maximum_excess_deg':0.,
                'limits_deg':[lo,hi],'observed_range_deg':[value,value]})
            summary['records']+=1;summary['last_'+sequence_axis]=stamp
            summary['maximum_excess_deg']=max(summary['maximum_excess_deg'],excess)
            summary['observed_range_deg'][0]=min(summary['observed_range_deg'][0],value)
            summary['observed_range_deg'][1]=max(summary['observed_range_deg'][1],value)
    for side in counts:
        if not counts[side]:extrema[side]=None
    return {'passed':samples>0 and not violations,'sequence_axis':sequence_axis,'records_checked':samples,'records_by_arm':counts,
            'controller_ranges_deg':extrema,'violations':list(violations.values()),
            'maximum_excess_deg':max_excess,'numerical_tolerance_deg':NUMERICAL_TOLERANCE_DEG,
            'winding_preserved':True,'continuous_time_or_hardware_limits_qualified':False}
