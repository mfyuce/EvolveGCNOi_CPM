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

Input : burst_adma_with_clusters_in_time.csv (BurST-ADMA with cluster ids)
Output: <out>/burst_adma_with_cpm_multi_sensors999_cls_all.csv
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


def generate(vehicles, seed=42):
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
                    rng_m = min(SENSOR_RANGES[sensor], vis)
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
    a = ap.parse_args()
    src = pd.read_csv(a.src)
    veh = src[['id', 'timestep', 'x', 'y', 'speed', 'heading', 'acceleration', 'label', 'cls']]
    df, frame = generate(veh, a.seed)
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, 'burst_adma_with_cpm_multi_sensors999_cls_all.csv')
    df.to_csv(fn, index=False)
    print(f"origin lon {frame.lon0:.6f} lat {frame.lat0:.6f}; rows {len(df)}, "
          f"detections {(df['is_self'] == 0).sum()} -> {fn}")


if __name__ == '__main__':
    main()
