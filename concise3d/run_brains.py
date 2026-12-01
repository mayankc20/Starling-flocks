"""Closed-loop test of brain.py: N drones, each with its own MindFlockBrain, a simulated camera (noisy bearing and
range, as in model.py) and the same vehicle (yaw, pitch, speed, rate limits). This is the loop you replace by
Isaac Sim or Gazebo: the simulator gives each drone its own velocity/attitude and its camera detections, the brain
returns commands.

    python run_brains.py --seed 1 --T 1200        # 120 s, obstacle after 30 s
"""
import argparse, json
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from brain import MindFlockBrain, unit

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--N", type=int, default=30)
ap.add_argument("--T", type=int, default=1200)
ap.add_argument("--launch", type=int, default=300)
a = ap.parse_args()

BL, dt = 0.3, 0.1                                   # metres per body length, step (s)
rng = np.random.default_rng(a.seed)
N, G = a.N, 3
d_safe = 5.0
# start: random ball, >= 1.3 d_safe apart, cruise 5 BL/s along +x with scatter (as model.py)
gap = 1.3 * d_safe; radius = gap * (N / 0.4) ** (1 / 3) / 1.6
X = np.empty((0, 3))
while len(X) < N:
    c = unit(rng.standard_normal(3)) * radius * rng.random() ** (1 / 3)
    if not len(X) or np.linalg.norm(X - c, axis=1).min() >= gap:
        X = np.vstack([X, c])
V = 0.5 * unit(np.array([1.0, 0, 0]) + 0.2 * rng.standard_normal((N, 3)))          # BL/step
speed = np.linalg.norm(V, axis=1); yaw = np.arctan2(V[:, 1], V[:, 0]); pitch = np.arcsin(V[:, 2] / speed)
kind = rng.permutation(np.arange(N) % G)
brains = [MindFlockBrain(int(kind[i]), seed=a.seed * 1000 + i) for i in range(N)]
obs_c = obs_v = None; rho = 9.0


def vmf(m, kappa):
    u = rng.random(); wz = 1 + np.log(u + (1 - u) * np.exp(-2 * kappa)) / kappa
    phi = 2 * np.pi * rng.random()
    e1 = unit(np.cross(m, [1.0, 0, 0] if abs(m[0]) < 0.9 else [0, 1.0, 0])); e2 = np.cross(m, e1)
    return wz * m + np.sqrt(max(1 - wz * wz, 0)) * (np.cos(phi) * e1 + np.sin(phi) * e2)


def camera(i):
    dets = []
    for j in range(N):
        if j == i:
            continue
        rel = X[j] - X[i]; r = np.linalg.norm(rel)
        pos = vmf(rel / r, 3000.0) * r * (1 + 0.02 * rng.standard_normal())
        dets.append(dict(id=j, rel_pos=pos * BL, kind=int(kind[j]), radius=0.0))
    if obs_c is not None:
        rel = obs_c - X[i]; r = np.linalg.norm(rel)
        pos = vmf(rel / r, 3000.0) * r * (1 + 0.02 * rng.standard_normal())
        dets.append(dict(id="obstacle", rel_pos=pos * BL, kind=None, radius=rho * BL))
    return dets


min_pair, min_obs, max_gap, ngroups = 1e9, 1e9, 0.0, []
for t in range(a.T):
    if t == a.launch:
        h = unit(V.mean(0)); obs_c = X.mean(0) + 60 * h; obs_v = -0.3 * h
    cmds = [brains[i].step(V[i] * BL / dt, yaw[i], pitch[i], camera(i)) for i in range(N)]
    if obs_c is not None:
        obs_c = obs_c + obs_v
    pmax = np.deg2rad(60)
    for i, c in enumerate(cmds):                       # vehicle: same kinematics as model.py
        yaw[i] = (yaw[i] + c["yaw_rate"] * dt + np.pi) % (2 * np.pi) - np.pi
        pitch[i] = np.clip(pitch[i] + c["pitch_rate"] * dt, -pmax, pmax)
        speed[i] = np.clip(speed[i] + c["accel"] * dt ** 2 / BL, 0.2, 1.0)
    V = speed[:, None] * np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)], -1)
    X = X + V
    Dm = cdist(X, X); np.fill_diagonal(Dm, np.inf)
    min_pair = min(min_pair, Dm.min())
    if obs_c is not None:
        min_obs = min(min_obs, (np.linalg.norm(X - obs_c, axis=1) - rho).min())
    A = coo_matrix(Dm < 17.0); lab = connected_components(A, directed=False)[1]
    cnt = np.bincount(lab); big = [k for k in range(len(cnt)) if cnt[k] >= 2]; ngroups.append(len(big))
    if len(big) > 1:
        max_gap = max(max_gap, max(cdist(X[lab == k], X[(lab != k) & np.isin(lab, big)]).min() for k in big))
print(json.dumps(dict(seed=a.seed, min_pair=round(float(min_pair), 2), min_obs=round(float(min_obs), 2),
                      max_group_gap=round(float(max_gap), 1), groups_end=ngroups[-1],
                      fallbacks=sum(b.fallbacks for b in brains))), flush=True)
