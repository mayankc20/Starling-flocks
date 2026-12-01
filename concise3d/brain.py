"""MIND-FLOCK onboard brain: the decision of ONE robot, for use in Isaac Sim, Gazebo or on a real drone.

Same model as model.py (framework section v3): one persistent wave function psi(u, s) over heading x speed,
    i dpsi/dt = H_free psi - i Gamma (psi - J) - i W psi,
fed once per frame by what the camera sees (source J: own course + partners, phase pi for other kinds; absorption W:
inside/outside safety test for every nearby object, and moves the vehicle cannot start at once), read out by one Born
measurement of commuting operators (heading, speed, yaw rate, pitch rate, acceleration), no collapse.

Interface (SI units at the boundary, world frame ENU, z up):

    brain = MindFlockBrain(kind=0, seed=1)                      # one per drone
    cmd = brain.step(own_vel, yaw, pitch, detections)          # call every dt = 0.1 s
      own_vel     (3,) own velocity, m/s (IMU / odometry)
      yaw, pitch  own attitude of the velocity vector, rad
      detections  list of dicts, one per object the camera sees:
                    id      stable track id (int/str)  -- needed for velocity by frame differencing
                    rel_pos (3,) position relative to this drone, m (bearing x range from apparent size)
                    kind    int kind of another robot, or None for an obstacle
                    radius  m (0 for a robot; obstacle radius from its apparent size)
    returns dict: yaw_rate, pitch_rate (rad/s), accel (m/s^2), v_target (3,) m/s, fallback (bool)

Use yaw_rate / pitch_rate / accel for an attitude-rate controller, or v_target for a velocity setpoint (PX4 offboard).
Internally lengths are in body lengths (BL = body_length_m) and speeds in BL per step, exactly as in model.py.
Differences from model.py: (1) a newly seen robot is first assumed to move with this drone (model.py uses the true
velocity at its very first step); (2) no shortcut skipping of far objects (it never changes the result).
Needs numpy and scipy only.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, diags

DEFAULTS = dict(
    body_length_m=0.3, dt=0.1,
    G=3, R=60.0, n=6, w=0.5, delta=0.3, lam=50.0,
    s_min=0.2, s0=0.5, s_max=1.0, n_speed=17, sig_s=0.06, c0=2.0,          # speeds in BL/step (2, 5, 10 BL/s)
    a_max=0.1, r_max_deg_s=180.0, q_max_deg_s=90.0, pitch_max_deg=60.0, tau_c=3.0,
    m_frames=5, beta=0.2,
    d_safe=5.0, buffer=1.0, lag=3, k_near=8,
    gamma_mem=2.5, D_spread=0.05,
    n_dir=2000, n_dir_mask=500,
)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def sphere_grid(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    a = np.pi * (1 + np.sqrt(5)) * i
    return np.c_[r * np.cos(a), r * np.sin(a), z], float(np.sqrt(4 * np.pi / n))


_GRIDS = {}


def _grids(n_dir, n_dir_mask):
    key = (n_dir, n_dir_mask)
    if key not in _GRIDS:
        D, spacing = sphere_grid(n_dir)
        Dc, _ = sphere_grid(n_dir_mask)
        cmap = cKDTree(Dc).query(D)[1]
        nb = cKDTree(D).query(D, 7)[1][:, 1:]
        A = coo_matrix((np.ones(n_dir * 6), (np.repeat(np.arange(n_dir), 6), nb.ravel())), shape=(n_dir, n_dir)).tocsr()
        A = ((A + A.T) > 0).astype(np.float32)
        Ld = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsr().astype(np.float32)
        _GRIDS[key] = (D, spacing, Dc, cmap, Ld)
    return _GRIDS[key]


class MindFlockBrain:
    def __init__(self, kind, params=None, seed=None):
        self.p = p = dict(DEFAULTS, **(params or {}))
        self.kind = kind
        self.rng = np.random.default_rng(seed)
        self.D, self.spacing, self.Dc, self.cmap, self.Ld = _grids(p["n_dir"], p["n_dir_mask"])
        self.sg = np.linspace(p["s_min"], p["s_max"], p["n_speed"])
        self.omega = p["delta"] / ((p["G"] - 1) * (1 - p["delta"]))        # weight of another kind
        self.psi = None
        self.tracks = {}       # id -> dict(hist=[(rel_pos, own_V)], v=tracked velocity)
        self.fallbacks = 0

    # ---------------------------------------------------------------- helpers
    def _cue(self, d, sigma):
        p = self.p
        bd = np.exp(0.5 * p["lam"] * (self.D @ d - 1))
        bs = np.exp(-(self.sg - sigma) ** 2 / (2 * p["sig_s"] ** 2))
        return np.outer(bd, bs)

    def _H(self, x):
        xs = np.pad(x, ((0, 0), (1, 1)), mode="edge")
        return self.p["D_spread"] * (self.Ld @ x + 2 * x - xs[:, :-2] - xs[:, 2:])

    # ---------------------------------------------------------------- one decision
    def step(self, own_vel, yaw, pitch, detections):
        p, rng = self.p, self.rng
        BL, dt = p["body_length_m"], p["dt"]
        V = np.asarray(own_vel, float) * dt / BL                 # BL/step
        sp = max(np.linalg.norm(V), 1e-9)
        U = V / sp

        # 1. measure: relative position (BL), velocity by frame differencing + IMU, tracked
        objs = []
        seen = set()
        for det in detections:
            tid = det["id"]; seen.add(tid)
            P = np.asarray(det["rel_pos"], float) / BL
            tr = self.tracks.setdefault(tid, dict(hist=[], v=None))
            tr["hist"] = (tr["hist"] + [(P, V.copy())])[-(p["m_frames"] + 1):]
            m = len(tr["hist"]) - 1
            if m:
                vown = np.mean([h[1] for h in tr["hist"][1:]], axis=0)
                vraw = vown + (P - tr["hist"][0][0]) / m
                tr["v"] = vraw if tr["v"] is None else (1 - p["beta"]) * tr["v"] + p["beta"] * vraw
            elif tr["v"] is None:
                tr["v"] = V.copy() if det.get("kind") is not None else np.zeros(3)   # first frame
            objs.append(dict(P=P, v=tr["v"], r=np.linalg.norm(P), kind=det.get("kind"),
                             rho=float(det.get("radius", 0.0)) / BL))
        for tid in list(self.tracks):
            if tid not in seen:
                del self.tracks[tid]
        robots = [o for o in objs if o["kind"] is not None]
        obstacles = [o for o in objs if o["kind"] is None]

        # 2. partners: n drawn without replacement among visible robots, weight 1 same kind, omega other kind
        vis = [o for o in robots if o["r"] <= p["R"]]
        if vis:
            wts = np.array([1.0 if o["kind"] == self.kind else self.omega for o in vis])
            keys = -rng.standard_exponential(len(vis)) / wts
            part = [vis[k] for k in np.argsort(-keys)[:p["n"]]]
        else:
            part = []

        # 3. source J: own course at cruise speed + partners' headings and bearings (phase pi for other kinds)
        A = np.sqrt(p["c0"] ** 2 + len(part))
        J = p["c0"] * self._cue(U, p["s0"])
        for o in part:
            shat = np.clip(np.linalg.norm(o["v"]), p["s_min"], p["s_max"])
            sign = 1.0 if o["kind"] == self.kind else -1.0
            J = J + np.sqrt(p["w"]) * self._cue(unit(o["v"]), shat) \
                  + sign * np.sqrt(1 - p["w"]) * self._cue(unit(o["P"]), shat)
        J = J / A

        # 4. absorption: inside/outside test for the k nearest robots and every obstacle, + moves out of reach
        near = sorted(robots, key=lambda o: o["r"])[:p["k_near"]] + obstacles
        C = self.sg[None, :, None] * self.Dc[:, None, :]                     # candidate velocities (Dc, S, 3)
        unsafe_count = np.zeros(C.shape[:2]); closing_sum = np.zeros(C.shape[:2])
        L = p["lag"]
        for o in near:
            H = int(round(L + (o["rho"] + p["d_safe"]) / p["s0"]))              # look-ahead T_j in steps
            Pj = o["P"] + L * (o["v"] - V)                                     # where it will be after T_c
            Hj = max(H - L, 1)
            Dj = p["d_safe"] + p["buffer"] + o["rho"]
            r = np.linalg.norm(Pj)
            bh = Pj / max(r, 1e-9)
            w = C - o["v"]
            closing = w @ bh
            wn = np.linalg.norm(w, axis=-1)
            if r < Dj:
                unsafe = closing > 0
            else:
                cosa = np.sqrt(max(1 - (Dj / r) ** 2, 0.0))
                unsafe = (closing > wn * cosa) & (wn * Hj > r - Dj)
            unsafe_count += unsafe
            closing_sum += unsafe * np.maximum(closing, 0)
        turn = np.arccos(np.clip(self.Dc @ U, -1, 1))
        reach = np.deg2rad(p["r_max_deg_s"]) * p["tau_c"] * dt
        bad = (turn > reach) | (np.abs(self.Dc[:, 2]) > np.sin(np.deg2rad(p["pitch_max_deg"])))
        unsafe_count += bad[:, None]
        logm = -(50.0 * unsafe_count + 0.01 * closing_sum)
        logm = logm[self.cmap]                                                 # coarse -> fine headings
        M = np.exp(logm)

        # 5. evolve psi: spread, drive toward J, absorb
        if self.psi is None:
            self.psi = J.astype(complex)
        psi = self.psi
        h1 = self._H(psi)
        psi = psi - 1j * h1 - 0.5 * self._H(h1)
        decay = np.exp(-p["gamma_mem"] * dt)
        psi = decay * psi + (1 - decay) * J
        psi = psi * M
        self.psi = psi

        # 6. Born measurement (no collapse); fallback if every move is absorbed
        prob = (np.abs(psi) ** 2).ravel()
        fallback = prob.sum() < 1e-12 * max((J ** 2).sum(), 1e-300)
        if fallback:
            self.fallbacks += 1
            pick = int(logm.ravel().argmax())
        else:
            cdf = np.cumsum(prob)
            pick = min(int((cdf < rng.random() * cdf[-1]).sum()), len(prob) - 1)
        di, si = divmod(pick, len(self.sg))
        u = unit(self.D[di] + self.spacing * (rng.random(3) - 0.5))
        ds = self.sg[1] - self.sg[0]
        s = float(np.clip(self.sg[si] + ds * (rng.random() - 0.5), p["s_min"], p["s_max"]))

        # 7. command operators: yaw rate, pitch rate, acceleration (clipped to the vehicle limits)
        pmax = np.deg2rad(p["pitch_max_deg"])
        yaw_t = np.arctan2(u[1], u[0])
        pitch_t = np.clip(np.arcsin(np.clip(u[2], -1, 1)), -pmax, pmax)
        Tc = p["tau_c"] * dt
        dyaw = (yaw_t - yaw + np.pi) % (2 * np.pi) - np.pi
        rmax, qmax = np.deg2rad(p["r_max_deg_s"]), np.deg2rad(p["q_max_deg_s"])
        yaw_rate = float(np.clip(dyaw / Tc, -rmax, rmax))
        pitch_rate = float(np.clip((pitch_t - pitch) / Tc, -qmax, qmax))
        a_step = float(np.clip((s - sp) / p["tau_c"], -p["a_max"], p["a_max"]))  # BL/step per step
        return dict(yaw_rate=yaw_rate, pitch_rate=pitch_rate, accel=a_step * BL / dt ** 2,
                    v_target=u * s * BL / dt, fallback=bool(fallback))
