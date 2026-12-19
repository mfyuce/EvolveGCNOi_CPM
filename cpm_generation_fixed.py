"""
cpm_generation_fixed.py
=======================
Regenerates the synthetic CPM table of the PIMRC 2025 dataset
(Mendeley Data 10.17632/n975twtvx9) with the unit error of versions 1-2 fixed.

The error (cpm_generation.ipynb, cell 9): BurST-ADMA gives x/y as longitude/latitude
in degrees, but the generator treated them as metres:
  * the detected position got noise N(0, 1) in DEGREES (about 111 km), and
  * the sensor range query `KDTree.query_ball_point(pos, 50)` used 50 DEGREES,
    so every vehicle "saw" its whole traffic cluster instead of 30-80 m around it.

Fix: positions are projected to a local east/north frame in metres (equirectangular
around the median position, error < 1 m over the few-km scene), the range query and
the position noise (sigma 1 m) are applied in metres, and the noisy position is
converted back to degrees, so the output keeps the columns and units of version 1.
Everything else (sensors, ranges, weather, labels, columns, row order per step)
follows cell 9 of the notebook. A fixed seed makes the run reproducible.

Options (each gives a separate file; the default reproduces the published parameters):
  --ranges 100,80,200   longer, more realistic sensor ranges (LiDAR, camera, radar, m)
  --hz 10               interpolate the 1 Hz trace to 10 Hz before generating CPMs;
                        timestep becomes fractional (t + k/10); no new information

Input : burst_adma_with_clusters_in_time.csv (BurST-ADMA with cluster ids)
Output: <out>/<name> (default burst_adma_with_cpm_multi_sensors999_cls_all.csv)
"""
import argparse
import math
import os

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

SENSOR_TYPES = ["LiDAR", "Camera", "Radar"]
SENSOR_RANGES = {"LiDAR": 50, "Camera": 40, "Radar": 80}  # metres
VISIBILITY = {"clear": 100, "foggy": 30, "rainy": 50, "snowy": 40}  # metres
POS_SIGMA_M = 1.0
R_EARTH = 6371008.8  # mean Earth radius, m

COLUMNS = ['timestep', 'cpm_id', 'vehicle_id', 'detected_vehicle_id', 'object_type',
           'detected_object_type', 'cls_detected', 'label_detected', 'x_detected', 'y_detected',
           'speed_detected', 'heading_detected', 'acceleration_detected', 'is_self', 'sensor_id',
           'sensor_type', 'sensor_range', 'weather_conditions', 'visibility_range',
           'detection_confidence']


def extract_object_type(vid):
    for prefix, kind in (('bike', 'bicycle'), ('bus', 'bus'), ('moto', 'motorcycle'),
                         ('ped', 'pedestrian'), ('pt_bus_', 'bus'), ('pt_tram_', 'bus'),
                         ('truck', 'truck'), ('veh', 'vehicle')):
        if vid.startswith(prefix):
            return kind
    return 'unknown'


class LocalFrame:
    """Equirectangular projection around (lon0, lat0); metres east/north."""

    def __init__(self, lon0, lat0):
        self.lon0, self.lat0 = lon0, lat0
        self.kx = math.radians(1.0) * R_EARTH * math.cos(math.radians(lat0))
        self.ky = math.radians(1.0) * R_EARTH

    def to_m(self, lon, lat):
        return (lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky

    def to_deg(self, e, n):
        return self.lon0 + e / self.kx, self.lat0 + n / self.ky


def interpolate(vehicles, hz):
    """Upsample the 1 Hz BurST-ADMA trace to `hz` by linear interpolation per vehicle
    (heading on the circle). A vehicle is interpolated only between two consecutive
    seconds in which it is present; cluster and label are those of the earlier second.
    The interpolated samples add no new information: they only densify the trace."""
    out = [vehicles.assign(timestep=vehicles['timestep'].astype(float))]
    v = vehicles.sort_values(['id', 'timestep'])
    nxt = v.groupby('id').shift(-1)
    ok = (nxt['timestep'] - v['timestep']) == 1
    a, b = v[ok], nxt[ok]
    for k in range(1, hz):
        f = k / hz
        dh = ((b['heading'] - a['heading'] + 180.0) % 360.0) - 180.0
        out.append(pd.DataFrame({
            'id': a['id'], 'timestep': (a['timestep'] + f).round(3),
            'x': a['x'] + f * (b['x'] - a['x']), 'y': a['y'] + f * (b['y'] - a['y']),
            'speed': a['speed'] + f * (b['speed'] - a['speed']),
            'heading': (a['heading'] + f * dh) % 360.0,
            'acceleration': a['acceleration'] + f * (b['acceleration'] - a['acceleration']),
            'label': a['label'], 'cls': a['cls']}))
    return pd.concat(out, ignore_index=True).sort_values(['timestep', 'cls'], kind='stable')


def generate(vehicles, seed=42, sensor_ranges=None):
    sensor_ranges = dict(sensor_ranges or SENSOR_RANGES)
    rng = np.random.default_rng(seed)
    frame = LocalFrame(float(vehicles['x'].median()), float(vehicles['y'].median()))
    e, n = frame.to_m(vehicles['x'].to_numpy(float), vehicles['y'].to_numpy(float))
    vehicles = vehicles.assign(e=e, n=n)
    timestamps = vehicles['timestep'].unique()
    weather = rng.choice(list(VISIBILITY), size=len(timestamps))
    classes = vehicles['cls'].unique()
    rows = []
    for k, t in enumerate(timestamps):
        cur_w = weather[k]
        vis = VISIBILITY[cur_w]
        snap_t = vehicles[vehicles['timestep'] == t]
        for c in classes:
            snap = snap_t[snap_t['cls'] == c]
            if snap.empty:
                continue
            pos_m = snap[['e', 'n']].to_numpy(float)
            vids = snap['id'].to_numpy()
            vel = snap['speed'].to_numpy(float)
            head = snap['heading'].to_numpy(float)
            acc = snap['acceleration'].to_numpy(float)
            lab = snap['label'].to_numpy()
            deg = snap[['x', 'y']].to_numpy(float)
            tree = KDTree(pos_m)
            for i, vid in enumerate(vids):
                otype = extract_object_type(vid)
                a_i = 0.0 if math.isnan(acc[i]) else acc[i]
                rows.append((t, f"CPM_{vid}_{t}", vid, None, otype, None, c, lab[i],
                             deg[i, 0], deg[i, 1], vel[i], head[i], a_i, 1, None, None, None,
                             cur_w, vis, None))
                for sensor in SENSOR_TYPES:
                    rng_m = min(sensor_ranges[sensor], vis)
                    for j in tree.query_ball_point(pos_m[i], rng_m):
                        if j == i:
                            continue
                        ne, nn = pos_m[j] + rng.normal(0.0, POS_SIGMA_M, 2)
                        lon, lat = frame.to_deg(ne, nn)
                        a_j = 0.0 if math.isnan(acc[j]) else acc[j]
                        rows.append((t, f"CPM_{vid}_{t}", vid, vids[j], otype,
                                     extract_object_type(vids[j]), c, lab[j], lon, lat,
                                     vel[j] + rng.normal(0, 0.5), head[j] + rng.normal(0, 1),
                                     a_j + rng.normal(0, 1), 0, f"Sensor_{vid}_{sensor}", sensor,
                                     rng_m, cur_w, vis, rng.uniform(0.6, 1.0)))
    return pd.DataFrame(rows, columns=COLUMNS), frame


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--src', default='data/burst_adma_with_clusters_in_time.csv')
    ap.add_argument('--out', default='data/v3')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--ranges', default='50,40,80',
                    help='LiDAR,Camera,Radar range in metres (default: the published 50,40,80)')
    ap.add_argument('--hz', type=int, default=1, help='>1: interpolate the 1 Hz trace to this rate')
    ap.add_argument('--name', default='burst_adma_with_cpm_multi_sensors999_cls_all.csv')
    a = ap.parse_args()
    src = pd.read_csv(a.src)
    veh = src[['id', 'timestep', 'x', 'y', 'speed', 'heading', 'acceleration', 'label', 'cls']]
    if a.hz > 1:
        veh = interpolate(veh, a.hz)
    ranges = dict(zip(SENSOR_TYPES, (float(r) for r in a.ranges.split(','))))
    df, frame = generate(veh, a.seed, ranges)
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, a.name)
    df.to_csv(fn, index=False)
    print(f"origin lon {frame.lon0:.6f} lat {frame.lat0:.6f}; rows {len(df)}, "
          f"detections {(df['is_self'] == 0).sum()} -> {fn}")


if __name__ == '__main__':
    main()
