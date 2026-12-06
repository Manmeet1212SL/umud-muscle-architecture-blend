# SPDX-License-Identifier: Apache-2.0
"""Supported-depth PA change ("N55"), the step that turned candidate3 into the 0.25538 base.

depth_fit, weighted_median and measure_head are copied verbatim from n55_replay.py by Auric Lee, an adaptation of
prvsiyan's public notebook "trying some stuff with ultrasound geometry", version 12 (scriptVersionId 366298975),
both Apache-2.0 (THIRD_PARTY_NOTICES.md). The original read saved measurements; `records` builds the same
records from our raw-image maps instead.

Heads: "test" is watehell's public pair; ens_f0..ens_f4 are prvsiyan's public 5-fold ResNet-34 models, one fold each
(Kaggle dataset prvsiyan/umud-r34-5fold-unet-weights, CC-BY-NC 4.0). Each head is measured with the watehell
geometry, as in the notebook's run cell (mt centre_minus_half, fl extend_centre).
"""
import numpy as np
import pandas as pd

from . import geometry as geo

COLS = ['pa_deg', 'fl_mm', 'mt_mm']
TAGS = ['test'] + [f'ens_f{k}' for k in range(5)]


def depth_fit(segments, at=.9, bounded=True):
    """Fit PA versus relative depth with visible-length weights; abstain on weak support."""
    s=np.asarray(segments,dtype=float).reshape(-1,4)
    if len(s)<5 or np.ptp(s[:,0])<.2:return None
    if bounded:at=float(np.clip(at,s[:,0].min(),s[:,0].max()))
    return float(np.polyval(np.polyfit(s[:,0],s[:,1],1,w=np.sqrt(s[:,2])),at))

def weighted_median(values,weights):
    order=np.argsort(values);cumulative=np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative,cumulative[-1]/2)])

def measure_head(records, bounded=True):
    """Same general rule for every record; image IDs are used only to label the output."""
    values=[];segments=[]
    for row in records:
        s=np.asarray(row['segments'],dtype=float).reshape(-1,4);segments.append(s)
        pa=15.;fl=70.;mt=float(row['mt_mm'])
        if len(s):
            fitted=depth_fit(s,bounded=bounded)
            pa=fitted if fitted is not None else weighted_median(s[:,1],s[:,2])
            good=np.isfinite(s[:,3]) & (s[:,3]>10) & (s[:,3]<300)
            fl=weighted_median(s[good,3],s[good,2]) if good.any() else mt/np.sin(np.radians(max(pa,3)))
            fl*=.9
        values.append({'image_id':row['image_id'],'run':row['run'],'pa_deg':pa,'fl_mm':fl,
                       'mt_mm':mt,'pa_tex':np.nan if row['pa_tex'] is None else row['pa_tex']})
    frame=pd.DataFrame(values)
    for _,idx in frame.groupby('run').groups.items():
        s=np.concatenate([segments[i] for i in idx])
        fitted=depth_fit(s,bounded=bounded) if len(s) else None
        if fitted is not None:frame.loc[idx,'pa_deg']=fitted
    texture=frame.groupby('run').pa_tex.transform('median')
    frame['pa_deg']=np.where(texture.notna(),.5*frame.pa_deg+.5*texture,frame.pa_deg)
    fl_sin=frame.mt_mm/np.sin(np.radians(frame.pa_deg.clip(5,45)))
    frame['fl_mm']=.75*frame.fl_mm+.25*fl_sin
    for c,(lo,hi) in {'pa_deg':(5,45),'fl_mm':(30,200),'mt_mm':(10,50)}.items():frame[c]=frame[c].clip(lo,hi)
    return frame[['image_id']+COLS]


def records(b, maps):
    """One N55 record per image of Batch b from one head's maps: run, MT, texture PA and fascicle segments."""
    out = []
    for i, p in enumerate(b.files):
        m = geo.measure(*maps[i], *b.mm(i, maps, *b.px(i)), geo.MODES["watehell"])
        tex = geo.texture_angle(b.gray[i], *b.px(i), m["apo"])[1] if m.get("apo") is not None else np.nan
        out.append(dict(image_id=p.name, run=int(b.run[i]), mt_mm=float(m["mt_mm"]),
                        pa_tex=float(tex) if np.isfinite(tex) else None, segments=np.asarray(m["segs"]).tolist()))
    return out


def delta(heads):
    """PA and FL change from bounding the depth fit: 0.5 x the "test" head + 0.5 x the mean of the fold heads."""
    d = []
    for recs in heads:
        a, u = measure_head(recs, True), measure_head(recs, False)
        d.append((a[COLS] - u[COLS]).values)
    out = pd.DataFrame(0.5 * d[0] + 0.5 * np.mean(d[1:], axis=0), columns=COLS)
    out.insert(0, "image_id", [r["image_id"] for r in heads[0]])
    return out[["image_id", "pa_deg", "fl_mm"]]
