import os
import sys
import csv
import json
import time
import math
import signal
import argparse
import threading
from datetime import datetime
from itertools import combinations

import numpy as np
try:
    import psutil
except ImportError:
    psutil = None
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from ortools.sat.python import cp_model


# -------------------------------------------------------------------------
# 0. Háttérben futó CPU- és RAM-monitor 
# -------------------------------------------------------------------------
class ResourceMonitor:
    """A futás alatt periodikusan rögzíti a CPU- és RAM-kihasználtságot."""
    def __init__(self, interval=1.0):
        self.interval = interval
        self.timestamps = []
        self.cpu_percent = []
        self.process_ram_mb = []
        self.system_ram_percent = []
        self._stop_event = threading.Event()
        self._thread = None
        self._process = psutil.Process(os.getpid()) if psutil is not None else None
        self._start_time = None

    def _sample_loop(self):
        if psutil is None:
            return
        psutil.cpu_percent(interval=None)
        while not self._stop_event.is_set():
            elapsed = time.perf_counter() - self._start_time
            cpu = psutil.cpu_percent(interval=None)
            ram_mb = self._process.memory_info().rss / (1024 * 1024)
            sys_ram_pct = psutil.virtual_memory().percent

            self.timestamps.append(round(elapsed, 2))
            self.cpu_percent.append(cpu)
            self.process_ram_mb.append(round(ram_mb, 2))
            self.system_ram_percent.append(sys_ram_pct)

            self._stop_event.wait(self.interval)

    def start(self):
        self._start_time = time.perf_counter()
        self._stop_event.clear()
        if psutil is not None:
            self._thread = threading.Thread(target=self._sample_loop, daemon=True)
            self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def current_ram_mb(self):
        if self._process is None:
            return 0.0
        return self._process.memory_info().rss / (1024 * 1024)

    def summary(self):
        if not self.timestamps or psutil is None:
            return {}
        return {
            "duration_sec": round(self.timestamps[-1], 2),
            "cpu_avg_percent": round(float(np.mean(self.cpu_percent)), 2),
            "cpu_max_percent": round(float(np.max(self.cpu_percent)), 2),
            "process_ram_avg_mb": round(float(np.mean(self.process_ram_mb)), 2),
            "process_ram_peak_mb": round(float(np.max(self.process_ram_mb)), 2),
            "system_ram_peak_percent": round(float(np.max(self.system_ram_percent)), 2),
            "cpu_logical_cores": psutil.cpu_count(logical=True),
            "total_system_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        }

    def save_plot(self, save_path):
        if not self.timestamps:
            return
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

        ax1.plot(self.timestamps, self.cpu_percent, color="#d62728", linewidth=1.6, label="Rendszer CPU (%)")
        ax1.fill_between(self.timestamps, self.cpu_percent, color="#d62728", alpha=0.15)
        ax1.set_ylabel("CPU kihasználtság (%)", fontweight="bold")
        ax1.set_ylim(0, 105)
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(loc="upper right")
        ax1.set_title(
            f"Erőforrás-kihasználtság "
            f"(Átlag CPU: {np.mean(self.cpu_percent):.1f}%, Csúcs RAM: {np.max(self.process_ram_mb):.1f} MB)",
            fontsize=12, fontweight="bold"
        )

        ax2.plot(self.timestamps, self.process_ram_mb, color="#1f77b4", linewidth=1.8, label="Python / CP-SAT RAM (MB)")
        ax2.fill_between(self.timestamps, self.process_ram_mb, color="#1f77b4", alpha=0.15)
        ax2.set_xlabel("Eltelt idő (másodperc)", fontweight="bold")
        ax2.set_ylabel("Folyamat RAM (MB)", color="#1f77b4", fontweight="bold")
        ax2.tick_params(axis="y", labelcolor="#1f77b4")
        ax2.grid(True, linestyle="--", alpha=0.5)

        ax2_right = ax2.twinx()
        ax2_right.plot(
            self.timestamps, self.system_ram_percent,
            color="#2ca02c", linestyle="--", linewidth=1.3, label="Teljes gép RAM (%)"
        )
        ax2_right.set_ylabel("Teljes gép RAM (%)", color="#2ca02c", fontweight="bold")
        ax2_right.set_ylim(0, 105)
        ax2_right.tick_params(axis="y", labelcolor="#2ca02c")

        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_right.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

        plt.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)


class SolutionTracker(cp_model.CpSolverSolutionCallback):
    """Valós időben rögzíti a CP-SAT legjobb megoldását, felső korlátját és részmátrixát."""
    def __init__(self, x_vars, m, n, initial_ub, stop_event, start_time,
                 on_improve_cb=None, save_throttle_sec=15.0):
        super().__init__()
        self._x = x_vars
        self._m = m
        self._n = n
        self._initial_ub = initial_ub
        self._stop_event = stop_event
        self._start_time = start_time
        self._on_improve_cb = on_improve_cb
        self._save_throttle_sec = save_throttle_sec
        self._last_save_time = start_time
        self._lock = threading.Lock()

        self.best_obj = None
        self.best_bound = initial_ub
        self.best_matrix = None
        self.solution_count = 0

    def on_solution_callback(self):
        obj = int(round(self.objective_value))
        raw_bnd = self.best_objective_bound
        bnd = self._initial_ub
        if math.isfinite(raw_bnd):
            cand_bnd = int(math.floor(raw_bnd + 1e-6))
            if cand_bnd >= obj:
                bnd = min(self._initial_ub, cand_bnd)
        bnd = max(bnd, obj)

        mat = [[int(self.value(self._x[i][j])) for j in range(self._n)] for i in range(self._m)]
        improved = False

        with self._lock:
            self.solution_count += 1
            if self.best_obj is None or obj > self.best_obj:
                self.best_obj = obj
                self.best_matrix = mat
                improved = True
            if bnd < self.best_bound:
                self.best_bound = bnd

        if self._stop_event.is_set():
            self.stop_search()
            return

        now = time.perf_counter()
        if improved and self._on_improve_cb is not None and (now - self._last_save_time) >= self._save_throttle_sec:
            self._last_save_time = now
            try:
                self._on_improve_cb(obj, self.best_bound, mat, now - self._start_time)
            except Exception:
                pass

    def snapshot(self):
        with self._lock:
            return self.best_obj, self.best_bound, self.best_matrix


# -------------------------------------------------------------------------
# 1. Alapvető korlátok, Extra matematikai tételek és Warm Start segédfüggvények
# -------------------------------------------------------------------------
def theoretical_upper_bound(m, n, s, t, max_row_w=None):
    """Theorem 1.5 (Admissible row weight distribution) és Čulik-tétel (Theorem 1.8)."""
    if m <= 0 or n <= 0:
        return 0
    if m < s or n < t:
        return m * n

    max_pairs = (s - 1) * math.comb(n, t)
    if max_row_w is None and m >= max_pairs:
        return (t - 1) * m + max_pairs

    limit_r = n if max_row_w is None else min(n, max_row_w)
    best = 0
    for r_base in range(t - 1, limit_r + 1):
        c_base = math.comb(r_base, t)
        if m * c_base > max_pairs:
            break
        c_next = math.comb(r_base + 1, t) if r_base + 1 <= limit_r else float("inf")
        diff = c_next - c_base
        k = min(m, (max_pairs - m * c_base) // diff) if (diff > 0 and r_base < limit_r) else 0
        best = max(best, m * r_base + k)
    return best


def projective_plane_bounds(m, n, s=2, t=2):
    """Extra matematikai ismeretek (Andrew Kay – Theorem 1.9 & Theorem 1.10)."""
    if s != 2 or t != 2:
        return 0, None, False

    exact_table = {
        (1, 1): 1, (1, 2): 2,
        (2, 2): 3, (2, 3): 4, (2, 4): 5, (2, 5): 6,
        (3, 3): 6, (3, 4): 7, (3, 5): 8, (3, 6): 9,
        (4, 4): 9, (4, 5): 10, (4, 6): 12,
        (5, 5): 12, (5, 6): 14, (5, 7): 15,
        (6, 6): 16, (6, 7): 18,
    }
    starred_exact = {(0, 0), (1, 1), (2, 2), (3, 3)}

    best_lb = 0
    extra_ub = None
    is_exact = False

    for k in (2, 3, 4, 5, 7, 8, 9, 11, 13):
        np_size = k * k + k + 1
        if m <= np_size and n <= np_size:
            c = np_size - m
            d = np_size - n
            c_min, d_max = min(c, d), max(c, d)

            x_val = None
            if c_min == 0:
                x_val = 0
            elif c_min == 1:
                x_val = min(d_max, k + 1)
            elif c_min == 2 and d_max >= 1:
                x_val = min(d_max + 1, 2 * k + 2)
            elif c_min == 3 and d_max >= 3:
                x_val = min(d_max + 3, 3 * k + 3)
            elif c_min == 4 and d_max >= 6:
                x_val = min(d_max + 6, 4 * k + 4)
            elif c_min == 7 and d_max == 7 and (k & (k - 1) == 0):
                x_val = 21
            elif (c_min, d_max) in exact_table:
                x_val = exact_table[(c_min, d_max)]

            if x_val is not None:
                val = (np_size - c - d) * (k + 1) + x_val
                if val > best_lb:
                    best_lb = val
                if (c_min, d_max) in starred_exact:
                    is_exact = True
                    best_lb = max(best_lb, val)

    if m == n:
        for k_nonexist in (6, 10):
            np_size = k_nonexist * k_nonexist + k_nonexist + 1
            if m == np_size:
                extra_ub = np_size * (k_nonexist + 1) - 1

    return best_lb, extra_ub, is_exact


def is_instant_analytical(m, n, s, t, use_extra_math=False):
    """Igaz, ha a cella CP-SAT keresés nélkül, 0 ms alatt megoldható."""
    if m < s or n < t:
        return True
    if m >= (s - 1) * math.comb(n, t) or n >= (t - 1) * math.comb(m, s):
        return True
    if use_extra_math:
        _, _, is_exact = projective_plane_bounds(m, n, s, t)
        if is_exact:
            return True
    return False


def canonicalize_weightlex(mat):
    """Row-weightlex kanonikus alakba rendezés (sorok: súly+lex, oszlopok: lex)."""
    mat = [list(row) for row in mat]
    for _ in range(15):
        prev = [row[:] for row in mat]
        mat.sort(key=lambda r: (sum(r), r), reverse=True)
        cols = list(zip(*mat))
        cols.sort(reverse=True)
        mat = [list(r) for r in zip(*cols)]
        if mat == prev:
            break
    return mat


def greedy_add_row(prev_mat, s=2, t=2, reverse_tie=False):
    """Mohó sor-beszúrás kétféle oszlop-sorrenddel a jobb alsó korlátért."""
    m_prev = len(prev_mat)
    n = len(prev_mat[0])
    new_row = [0] * n
    chosen_cols = []

    col_weights = [sum(prev_mat[i][j] for i in range(m_prev)) for j in range(n)]
    col_order = sorted(range(n), key=lambda j: (col_weights[j], -j if reverse_tie else j))

    for j in col_order:
        can_add = True
        if len(chosen_cols) >= t - 1 and m_prev >= s - 1:
            for other_cols in combinations(chosen_cols, t - 1):
                test_cols = other_cols + (j,)
                full_rows = 0
                for i in range(m_prev):
                    if all(prev_mat[i][c] == 1 for c in test_cols):
                        full_rows += 1
                        if full_rows >= s - 1:
                            can_add = False
                            break
                if not can_add:
                    break
        if can_add:
            new_row[j] = 1
            chosen_cols.append(j)

    extended = [row[:] for row in prev_mat] + [new_row]
    return canonicalize_weightlex(extended)


def build_culik_matrix(m, n, s, t):
    """Konstruktív mátrix előállítása a Čulik-tétel esetére."""
    mat = []
    for cols in combinations(range(n), t):
        row = [0] * n
        for c in cols:
            row[c] = 1
        for _ in range(s - 1):
            if len(mat) < m:
                mat.append(row[:])
    rem_row = [1] * (t - 1) + [0] * (n - (t - 1))
    while len(mat) < m:
        mat.append(rem_row[:])
    return canonicalize_weightlex(mat)


def build_warm_start_matrix(m, n, s, t, mat_cache):
    """
    Négyirányú Warm Start generálás:
      - Kisebb szomszédokból (m-1, n) és (m, n-1) mohó bővítéssel
      - Nagyobb szomszédokból (m+1, n) és (m, n+1) a legkönnyebb sor/oszlop törlésével
    """
    best_mat = None
    best_weight = -1

    # 1. (m-1, n) bővítése új sorral
    if (m - 1, n) in mat_cache and mat_cache[(m - 1, n)] is not None:
        for rev in (False, True):
            cand = greedy_add_row(mat_cache[(m - 1, n)], s, t, reverse_tie=rev)
            w = sum(sum(r) for r in cand)
            if w > best_weight:
                best_weight = w
                best_mat = cand

    # 2. (m, n-1) bővítése új oszloppal
    if (m, n - 1) in mat_cache and mat_cache[(m, n - 1)] is not None:
        trans_prev = [list(r) for r in zip(*mat_cache[(m, n - 1)])]
        for rev in (False, True):
            cand_trans = greedy_add_row(trans_prev, t, s, reverse_tie=rev)
            cand = canonicalize_weightlex([list(r) for r in zip(*cand_trans)])
            w = sum(sum(r) for r in cand)
            if w > best_weight:
                best_weight = w
                best_mat = cand

    # 3. (m+1, n) szűkítése a legkönnyebb sor elhagyásával (garantáltan érvényes!)
    if (m + 1, n) in mat_cache and mat_cache[(m + 1, n)] is not None:
        big = mat_cache[(m + 1, n)]
        if len(big) == m + 1 and len(big[0]) == n:
            min_i = min(range(m + 1), key=lambda i: sum(big[i]))
            cand = canonicalize_weightlex([big[i][:] for i in range(m + 1) if i != min_i])
            w = sum(sum(r) for r in cand)
            if w > best_weight:
                best_weight = w
                best_mat = cand

    # 4. (m, n+1) szűkítése a legkönnyebb oszlop elhagyásával (garantáltan érvényes!)
    if (m, n + 1) in mat_cache and mat_cache[(m, n + 1)] is not None:
        big = mat_cache[(m, n + 1)]
        if len(big) == m and len(big[0]) == n + 1:
            min_j = min(range(n + 1), key=lambda j: sum(big[i][j] for i in range(m)))
            cand = canonicalize_weightlex([[big[i][j] for j in range(n + 1) if j != min_j] for i in range(m)])
            w = sum(sum(r) for r in cand)
            if w > best_weight:
                best_weight = w
                best_mat = cand

    return best_mat, best_weight


def add_lex_leq_binary(model, a, b, prefix, condition=None):
    """Segédfüggvény: a <=_lex b az (1 < 0) rendezés szerint (a >= b numerikusan)."""
    length = len(a)
    eq = [model.new_bool_var(f"{prefix}_eq_{k}") for k in range(length + 1)]
    model.add(eq[0] == 1)

    for k in range(length):
        enf = [condition, eq[k]] if condition is not None else [eq[k]]
        model.add(a[k] >= b[k]).only_enforce_if(enf)
        model.add(eq[k + 1] <= eq[k])
        model.add(a[k] == b[k]).only_enforce_if(eq[k + 1])

        enf_neq = [condition, eq[k], eq[k + 1].Not()] if condition is not None else [eq[k], eq[k + 1].Not()]
        model.add(a[k] != b[k]).only_enforce_if(enf_neq)


def make_entry(z, lb, ub, time_sec, status, attempts=1, last_ttl=None, next_ttl=None):
    return {
        "z": int(z),
        "lb": int(lb),
        "ub": int(ub) if ub is not None else None,
        "time_sec": float(time_sec),
        "status": str(status),
        "attempts": int(attempts),
        "last_ttl": float(last_ttl) if last_ttl is not None else None,
        "next_ttl": float(next_ttl) if next_ttl is not None else None,
    }


def cache_ub(z_cache, key):
    """Visszaadja a cache-ben lévő bizonyított felső korlátot."""
    entry = z_cache.get(key)
    if entry is None:
        return None
    if entry.get("ub") is not None:
        return entry["ub"]
    if entry["status"].startswith("OPTIMAL"):
        return entry["z"]
    return None


def cache_lb(z_cache, key):
    """Visszaadja a cache-ben lévő érvényes alsó korlátot."""
    entry = z_cache.get(key)
    if entry is None:
        return None
    lb_val = entry.get("lb")
    if lb_val is not None and lb_val >= 0:
        return lb_val
    return entry["z"] if entry["z"] >= 0 else None


def ttl_for_attempt(attempts, initial_ttl, ttl_factor, max_ttl):
    """Egységes TTL-lépcső a befejezett körök (attempts) száma alapján."""
    if initial_ttl is None:
        return None
    val = round(initial_ttl * (ttl_factor ** max(0, int(attempts))), 2)
    if max_ttl is not None and max_ttl > 0:
        val = min(val, float(max_ttl))
    return val


# -------------------------------------------------------------------------
# 2. Egyetlen (m, n) pár megoldása: Kétirányú cache + [lb, ub] & mátrix mentés
# -------------------------------------------------------------------------
def solve_zarankiewicz_single(
    m, n, s=2, t=2,
    time_limit=None,
    z_cache=None,
    mat_cache=None,
    workers=None,
    use_cache=True,
    use_extra_math=False,
    resume_state=None,
    on_improve_cb=None
):
    """
    Visszaadja: (entry_dict, best_matrix_or_None, was_interrupted, run_elapsed_sec)
    """
    start_time = time.perf_counter()
    prev_time = float(resume_state["time_sec"]) if (resume_state and resume_state.get("time_sec")) else 0.0
    prev_attempts = int(resume_state["attempts"]) if (resume_state and resume_state.get("attempts")) else 0
    attempt_num = prev_attempts + 1

    if workers is None:
        workers = os.cpu_count() or 8

    active_z_cache = z_cache if (use_cache and z_cache is not None) else {}
    active_mat_cache = mat_cache if (use_cache and mat_cache is not None) else {}

    # Triviális esetek
    if m < s or n < t:
        val = m * n
        dt = time.perf_counter() - start_time
        mat = [[1] * n for _ in range(m)]
        return make_entry(val, val, val, prev_time + dt, "OPTIMAL (TRIVIAL)", attempt_num, time_limit), mat, False, dt

    # Szimmetria kihasználása csak cache-elt módban (ha a transzponált már OPTIMAL)
    if use_cache and s == t and (n, m) in active_z_cache and active_z_cache[(n, m)]["status"].startswith("OPTIMAL"):
        val = active_z_cache[(n, m)]["z"]
        mat = None
        if (n, m) in active_mat_cache and active_mat_cache[(n, m)] is not None:
            mat = canonicalize_weightlex([list(r) for r in zip(*active_mat_cache[(n, m)])])
        return make_entry(val, val, val, 0.0, "OPTIMAL (SYMMETRY)", attempt_num, time_limit), mat, False, 0.0

    # Čulik-tétel
    if m >= (s - 1) * math.comb(n, t):
        val = (t - 1) * m + (s - 1) * math.comb(n, t)
        dt = time.perf_counter() - start_time
        mat = build_culik_matrix(m, n, s, t) if use_cache else None
        return make_entry(val, val, val, prev_time + dt, "OPTIMAL (CULIK)", attempt_num, time_limit), mat, False, dt
    if n >= (t - 1) * math.comb(m, s):
        val = (s - 1) * n + (t - 1) * math.comb(m, s)
        dt = time.perf_counter() - start_time
        mat = None
        if use_cache:
            trans_mat = build_culik_matrix(n, m, t, s)
            mat = canonicalize_weightlex([list(r) for r in zip(*trans_mat)])
        return make_entry(val, val, val, prev_time + dt, "OPTIMAL (CULIK)", attempt_num, time_limit), mat, False, dt

    ub = min(theoretical_upper_bound(m, n, s, t), theoretical_upper_bound(n, m, t, s))
    lb = 0

    # Extra matematikai ismeretek (véges projektív síkok: Theorem 1.9 & 1.10)
    if use_extra_math:
        proj_lb, proj_ub, is_proj_exact = projective_plane_bounds(m, n, s, t)
        if is_proj_exact:
            dt = time.perf_counter() - start_time
            return (
                make_entry(proj_lb, proj_lb, proj_lb, prev_time + dt, "OPTIMAL (PROJECTIVE)", attempt_num, time_limit),
                None, False, dt
            )
        if proj_lb > lb:
            lb = proj_lb
        if proj_ub is not None:
            ub = min(ub, proj_ub)

    # Korábban elmentett SAJÁT cella [lb, ub] korlátai és részmátrixa
    hint_matrix = None
    hint_weight = -1

    if resume_state is not None:
        if resume_state.get("lb") is not None and resume_state["lb"] > lb:
            lb = int(resume_state["lb"])
        if resume_state.get("ub") is not None and resume_state["ub"] < ub:
            ub = int(resume_state["ub"])
        prev_mat = resume_state.get("matrix")
        if prev_mat is not None and len(prev_mat) == m and len(prev_mat[0]) == n:
            hint_matrix = canonicalize_weightlex(prev_mat)
            hint_weight = sum(sum(r) for r in hint_matrix)
            if hint_weight > lb:
                lb = hint_weight

    # Kétirányú cache-korlátok (kisebb ÉS nagyobb kész cellákból!)
    if use_cache:
        # 1. Kisebb cellákból (Proposition 2.1)
        for c in range(s, m):
            z_cn_ub = cache_ub(active_z_cache, (c, n))
            if z_cn_ub is not None:
                ub = min(ub, z_cn_ub + (m - c) * (z_cn_ub // c))
                ub = min(ub, (m * z_cn_ub) // c)

        for d in range(t, n):
            z_md_ub = cache_ub(active_z_cache, (m, d))
            if z_md_ub is not None:
                ub = min(ub, z_md_ub + (n - d) * (z_md_ub // d))
                ub = min(ub, (n * z_md_ub) // d)

        for c in range(s, m):
            for d in range(t, n):
                z_cd_ub = cache_ub(active_z_cache, (c, d))
                if z_cd_ub is not None:
                    ub = min(ub, (m * n * z_cd_ub) // (c * d))

        prev_m1_lb = cache_lb(active_z_cache, (m - 1, n))
        if prev_m1_lb is not None:
            lb = max(lb, prev_m1_lb + t - 1)
        prev_n1_lb = cache_lb(active_z_cache, (m, n - 1))
        if prev_n1_lb is not None:
            lb = max(lb, prev_n1_lb + s - 1)
        if m >= s + 1 and n >= t + 1:
            prev_diag_lb = cache_lb(active_z_cache, (m - 1, n - 1))
            if prev_diag_lb is not None:
                lb = max(lb, prev_diag_lb + s + t - 1)

        # 2. Nagyobb cellákból visszafelé (a már kész szélek / Čulik-tartomány felől!)
        for (cm, cn) in active_z_cache.keys():
            if cm == m and cn > n:
                c_lb = cache_lb(active_z_cache, (cm, cn))
                if c_lb is not None:
                    lb = max(lb, (n * c_lb + cn - 1) // cn)
                c_ub = cache_ub(active_z_cache, (cm, cn))
                if c_ub is not None and m >= s - 1:
                    ub = min(ub, c_ub - (cn - n) * (s - 1))
            elif cn == n and cm > m:
                c_lb = cache_lb(active_z_cache, (cm, cn))
                if c_lb is not None:
                    lb = max(lb, (m * c_lb + cm - 1) // cm)
                c_ub = cache_ub(active_z_cache, (cm, cn))
                if c_ub is not None and n >= t - 1:
                    ub = min(ub, c_ub - (cm - m) * (t - 1))
            elif cm == m + 1 and cn == n + 1 and m >= s and n >= t:
                c_ub = cache_ub(active_z_cache, (cm, cn))
                if c_ub is not None:
                    ub = min(ub, c_ub - (s + t - 1))

        # 3. Négyirányú Warm Start mátrix
        ws_mat, ws_weight = build_warm_start_matrix(m, n, s, t, active_mat_cache)
        if ws_mat is not None and ws_weight > hint_weight:
            hint_matrix = ws_mat
            hint_weight = ws_weight
            if hint_weight > lb:
                lb = hint_weight

    # Első sorsúlyok (r) szűrése (Theorem 1.13)
    min_r1 = max(t if s >= 2 else 0, math.ceil(lb / m))
    if use_cache:
        z_m1_ub = cache_ub(active_z_cache, (m - 1, n))
        if z_m1_ub is not None:
            min_r1 = max(min_r1, lb - z_m1_ub)

    valid_r_info = {}
    for r in range(min_r1, n + 1):
        b_r = min(ub, r * m)
        z_mi = min((m - 1) * (t - 1), r * (m - 1)) if s == 2 else theoretical_upper_bound(m - 1, r, s - 1, t)

        z_mo_cached = cache_ub(active_z_cache, (m - 1, n - r)) if use_cache else None
        z_mo = z_mo_cached if z_mo_cached is not None else theoretical_upper_bound(m - 1, n - r, s, t)

        b_r = min(b_r, r + z_mi + z_mo)

        rem_pairs = (s - 1) * math.comb(n, t) - math.comb(r, t)
        if rem_pairs < 0:
            continue
        b_r = min(b_r, r + theoretical_upper_bound(m - 1, n, s, t, max_row_w=r))

        if b_r >= lb:
            valid_r_info[r] = (b_r, z_mo)

    if valid_r_info:
        ub = min(ub, max(info[0] for info in valid_r_info.values()))

    # Konzisztencia-védelem sérült vagy eltérő (s, t) checkpoint ellen
    if lb > ub:
        raise ValueError(
            f"Inkonzisztens korlátok ({m}, {n}; s={s}, t={t}): lb={lb} > ub={ub}. "
            f"Valószínűleg hibás vagy eltérő (s, t) checkpoint került betöltésre!"
        )

    # Ha a korlátok összeértek, CP-SAT keresés nélkül kész!
    if lb == ub:
        dt = time.perf_counter() - start_time
        final_val = ub
        final_mat = hint_matrix if (hint_matrix is not None and hint_weight == final_val) else None
        return (
            make_entry(final_val, final_val, final_val, prev_time + dt, "OPTIMAL (BOUNDS)", attempt_num, time_limit),
            final_mat, False, dt
        )

    # CP-SAT modell felépítése
    model = cp_model.CpModel()
    x = [[model.new_bool_var(f"x_{i}_{j}") for j in range(n)] for i in range(m)]

    if hint_matrix is not None:
        for i in range(m):
            for j in range(n):
                model.add_hint(x[i][j], hint_matrix[i][j])

    row_weights = [sum(x[i][j] for j in range(n)) for i in range(m)]
    col_weights = [sum(x[i][j] for i in range(m)) for j in range(n)]
    total_ones = sum(row_weights)

    model.add(total_ones >= lb)
    model.add(total_ones <= ub)

    for j in range(n - 1):
        model.add(x[0][j] >= x[0][j + 1])

    if valid_r_info:
        allowed_r = list(valid_r_info.keys())
        model.add_linear_expression_in_domain(row_weights[0], cp_model.Domain.FromValues(allowed_r))
        for r, (b_r, z_mo) in valid_r_info.items():
            is_r = model.new_bool_var(f"r0_is_{r}")
            model.add(row_weights[0] == r).only_enforce_if(is_r)
            model.add(row_weights[0] != r).only_enforce_if(is_r.Not())
            if b_r < ub:
                model.add(total_ones <= b_r).only_enforce_if(is_r)
            if r < n:
                model.add(sum(x[i][j] for i in range(1, m) for j in range(r, n)) <= z_mo).only_enforce_if(is_r)

    min_row_w = 0
    min_col_w = 0
    if use_cache:
        z_m1_ub = cache_ub(active_z_cache, (m - 1, n))
        if z_m1_ub is not None:
            min_row_w = max(0, lb - z_m1_ub)
            for i in range(m):
                model.add(total_ones - row_weights[i] <= z_m1_ub)

        z_n1_ub = cache_ub(active_z_cache, (m, n - 1))
        if z_n1_ub is not None:
            min_col_w = max(0, lb - z_n1_ub)
            for j in range(n):
                model.add(total_ones - col_weights[j] <= z_n1_ub)

        for c in range(1, m):
            z_cn_ub = cache_ub(active_z_cache, (c, n))
            if z_cn_ub is not None:
                model.add(sum(row_weights[i] for i in range(c)) <= z_cn_ub)

    max_r_allowed = max(valid_r_info.keys()) if valid_r_info else n
    comb_row_vars = []
    for i in range(m):
        c_var = model.new_int_var(0, math.comb(max_r_allowed, t), f"comb_r_{i}")
        tuples = [(w, math.comb(w, t)) for w in range(min_row_w, max_r_allowed + 1)]
        model.add_allowed_assignments([row_weights[i], c_var], tuples)
        comb_row_vars.append(c_var)
    model.add(sum(comb_row_vars) <= (s - 1) * math.comb(n, t))

    max_c_allowed = max_r_allowed if (m == n and s == t) else m
    comb_col_vars = []
    for j in range(n):
        if m == n and s == t:
            model.add(col_weights[j] <= row_weights[0])
        c_var = model.new_int_var(0, math.comb(max_c_allowed, s), f"comb_c_{j}")
        tuples = [(w, math.comb(w, s)) for w in range(min_col_w, max_c_allowed + 1)]
        model.add_allowed_assignments([col_weights[j], c_var], tuples)
        comb_col_vars.append(c_var)
    model.add(sum(comb_col_vars) <= (t - 1) * math.comb(m, s))

    for rows in combinations(range(m), s):
        for cols in combinations(range(n), t):
            model.add(sum(x[i][j] for i in rows for j in cols) <= s * t - 1)

    for i in range(m - 1):
        model.add(row_weights[i] >= row_weights[i + 1])
        same_w = model.new_bool_var(f"same_w_{i}")
        model.add(row_weights[i] == row_weights[i + 1]).only_enforce_if(same_w)
        model.add(row_weights[i] != row_weights[i + 1]).only_enforce_if(same_w.Not())
        add_lex_leq_binary(model, x[i], x[i + 1], f"row_{i}", condition=same_w)

    for j in range(n - 1):
        add_lex_leq_binary(
            model,
            [x[i][j] for i in range(m)],
            [x[i][j + 1] for i in range(m)],
            f"col_{j}"
        )

    flat_vars = [x[i][j] for i in range(m) for j in range(n)]
    model.add_decision_strategy(flat_vars, cp_model.CHOOSE_FIRST, cp_model.SELECT_MAX_VALUE)

    model.maximize(total_ones)

    solver = cp_model.CpSolver()
    if time_limit is not None and time_limit > 0:
        solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = workers

    stop_event = threading.Event()
    tracker = SolutionTracker(
        x, m, n, initial_ub=ub,
        stop_event=stop_event,
        start_time=start_time,
        on_improve_cb=on_improve_cb,
        save_throttle_sec=15.0,
    )
    solve_result = {"status": None, "error": None}

    def _run_solve():
        try:
            solve_result["status"] = solver.solve(model, tracker)
        except Exception as exc:
            solve_result["error"] = exc

    solve_thread = threading.Thread(target=_run_solve, daemon=True)
    solve_thread.start()

    was_interrupted = False
    try:
        while solve_thread.is_alive():
            solve_thread.join(timeout=0.2)
    except KeyboardInterrupt:
        was_interrupted = True
        stop_event.set()
        print(
            f"\n[MEGSZAKÍTVA] Leállítási jelzés a ({m}, {n}) cellánál — "
            f"CP-SAT tiszta leállítása és [lb, ub] mentése...",
            flush=True
        )
        for obj in (solver, tracker):
            for fn_name in ("stop_search", "StopSearch"):
                fn = getattr(obj, fn_name, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
        solve_thread.join(timeout=10.0)

    run_elapsed = time.perf_counter() - start_time
    elapsed_total = prev_time + run_elapsed
    status = solve_result["status"]

    cb_obj, cb_bnd, cb_mat = tracker.snapshot()
    best_lb = lb
    best_ub = min(ub, cb_bnd) if (cb_bnd is not None and cb_bnd >= lb) else ub
    best_mat = hint_matrix

    if cb_obj is not None and cb_obj >= best_lb:
        best_lb = cb_obj
        if cb_mat is not None:
            best_mat = cb_mat

    if not solve_thread.is_alive() and solve_result["error"] is None and status is not None:
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            val = int(round(solver.objective_value))
            if val >= best_lb:
                best_lb = val
                best_mat = [[int(solver.value(x[i][j])) for j in range(n)] for i in range(m)]

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE, cp_model.UNKNOWN):
            try:
                raw_bound = solver.best_objective_bound
                if math.isfinite(raw_bound):
                    cand_ub = int(math.floor(raw_bound + 1e-6))
                    if cand_ub >= best_lb:
                        best_ub = min(best_ub, cand_ub)
            except Exception:
                pass

    if best_ub < best_lb:
        best_ub = best_lb

    if status == cp_model.OPTIMAL or best_lb == best_ub:
        return (
            make_entry(best_lb, best_lb, best_lb, elapsed_total, "OPTIMAL", attempt_num, time_limit, None),
            best_mat, was_interrupted, run_elapsed
        )

    if was_interrupted:
        return (
            make_entry(best_lb, best_lb, best_ub, elapsed_total, "INTERRUPTED", prev_attempts, time_limit, time_limit),
            best_mat, True, run_elapsed
        )

    return (
        make_entry(best_lb, best_lb, best_ub, elapsed_total, "DEFERRED (TTL)", attempt_num, time_limit, None),
        best_mat, False, run_elapsed
    )


# -------------------------------------------------------------------------
# 3. Atomikus mentés (Checkpointing), Visszatöltés (--resume) és Megjelenítés
# -------------------------------------------------------------------------
def load_checkpoint(resume_path, expected_s=None, expected_t=None):
    """
    Visszatölti a korábbi eredményeket és a mentett futási paramétereket (parameters).
    Visszaadja: (loaded_results, loaded_matrices, saved_params, json_path, parent_dir)
    """
    if os.path.isdir(resume_path):
        json_path = os.path.join(resume_path, "results_full.json")
        parent_dir = os.path.abspath(resume_path)
    else:
        json_path = resume_path
        parent_dir = os.path.dirname(os.path.abspath(resume_path))

    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"Nem található a checkpoint fájl: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    saved_params = data.get("parameters", {})
    saved_s = saved_params.get("s")
    saved_t = saved_params.get("t")
    if expected_s is not None and saved_s is not None and saved_s != expected_s:
        raise ValueError(
            f"Paraméter-eltérés --resume közben! A mentett fájl s={saved_s} értékkel készült, "
            f"de a parancsban explicit '-s {expected_s}' szerepel."
        )
    if expected_t is not None and saved_t is not None and saved_t != expected_t:
        raise ValueError(
            f"Paraméter-eltérés --resume közben! A mentett fájl t={saved_t} értékkel készült, "
            f"de a parancsban explicit '-t {expected_t}' szerepel."
        )

    raw_entries = data.get("results") or data.get("z_cache") or {}
    loaded_results = {}
    for key_str, entry in raw_entries.items():
        m_str, n_str = key_str.split(",")
        z_val = int(entry["z"])
        st = str(entry["status"])
        lb_val = int(entry["lb"]) if entry.get("lb") is not None else max(0, z_val)
        if entry.get("ub") is not None:
            ub_val = int(entry["ub"])
        elif st.startswith("OPTIMAL"):
            ub_val = z_val
        else:
            ub_val = None
        loaded_results[(int(m_str), int(n_str))] = make_entry(
            z_val, lb_val, ub_val,
            float(entry["time_sec"]), st,
            attempts=int(entry.get("attempts", 1)),
            last_ttl=entry.get("last_ttl"),
            next_ttl=entry.get("next_ttl"),
        )

    raw_mats = data.get("best_matrices") or data.get("optimal_matrices") or {}
    loaded_matrices = {}
    for key_str, mat in raw_mats.items():
        m_str, n_str = key_str.split(",")
        loaded_matrices[(int(m_str), int(n_str))] = mat

    return loaded_results, loaded_matrices, saved_params, json_path, parent_dir


def atomic_write_json(path, payload):
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def atomic_write_csv(path, header, rows):
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    os.replace(tmp_path, path)


def build_matrices(m_list, n_list, results_dict):
    z_matrix = np.zeros((len(m_list), len(n_list)), dtype=int)
    ub_matrix = np.full((len(m_list), len(n_list)), -1, dtype=int)
    t_matrix = np.zeros((len(m_list), len(n_list)), dtype=float)
    status_matrix = [["" for _ in n_list] for _ in m_list]

    for i, m in enumerate(m_list):
        for j, n in enumerate(n_list):
            if (m, n) in results_dict:
                entry = results_dict[(m, n)]
                z_matrix[i, j] = entry["z"]
                ub_matrix[i, j] = entry["ub"] if entry["ub"] is not None else -1
                t_matrix[i, j] = entry["time_sec"]
                status_matrix[i][j] = entry["status"]
            else:
                z_matrix[i, j] = -1
                ub_matrix[i, j] = -1
                t_matrix[i, j] = 0.0
                status_matrix[i][j] = "SKIPPED"

    return z_matrix, ub_matrix, t_matrix, status_matrix


def save_results_locally(
    output_dir, m_list, n_list, s, t, initial_ttl, ttl_factor, max_ttl, workers,
    use_cache, use_extra_math, order_mode,
    results_dict, mat_cache, pending_queue, monitor, include_series=True
):
    os.makedirs(output_dir, exist_ok=True)
    z_matrix, ub_matrix, t_matrix, status_matrix = build_matrices(m_list, n_list, results_dict)

    z_rows = [
        [m] + [int(z_matrix[i, j]) if status_matrix[i][j] != "SKIPPED" else "" for j in range(len(n_list))]
        for i, m in enumerate(m_list)
    ]
    atomic_write_csv(os.path.join(output_dir, "z_matrix.csv"), ["m \ n"] + n_list, z_rows)

    b_rows = []
    for i, m in enumerate(m_list):
        row = [m]
        for j in range(len(n_list)):
            st = status_matrix[i][j]
            if st == "SKIPPED":
                row.append("")
            elif st.startswith("OPTIMAL") or ub_matrix[i, j] == z_matrix[i, j]:
                row.append(str(int(z_matrix[i, j])))
            else:
                ub_txt = str(int(ub_matrix[i, j])) if ub_matrix[i, j] >= 0 else "?"
                row.append(f"{int(z_matrix[i, j])}..{ub_txt}")
        b_rows.append(row)
    atomic_write_csv(os.path.join(output_dir, "bounds_matrix.csv"), ["m \ n"] + n_list, b_rows)

    t_rows = [
        [m] + [round(float(t_matrix[i, j]), 5) if status_matrix[i][j] != "SKIPPED" else "" for j in range(len(n_list))]
        for i, m in enumerate(m_list)
    ]
    atomic_write_csv(os.path.join(output_dir, "time_matrix.csv"), ["m \ n"] + n_list, t_rows)

    serialized_queue = []
    for item in pending_queue:
        qm, qn = item["m"], item["n"]
        cur = results_dict.get((qm, qn))
        serialized_queue.append({
            "m": qm,
            "n": qn,
            "next_ttl": item["next_ttl"],
            "lb": cur["lb"] if cur else None,
            "ub": cur["ub"] if cur else None,
            "attempts": cur["attempts"] if cur else 0,
        })

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "parameters": {
            "m_min": int(m_list[0]),
            "m_max": int(m_list[-1]),
            "n_min": int(n_list[0]),
            "n_max": int(n_list[-1]),
            "m_values": m_list,
            "n_values": n_list,
            "s": int(s),
            "t": int(t),
            "initial_ttl_sec": initial_ttl,
            "ttl_factor": float(ttl_factor),
            "max_ttl_sec": max_ttl,
            "workers": int(workers),
            "use_cache": bool(use_cache),
            "use_extra_math": bool(use_extra_math),
            "order": str(order_mode),
        },
        "resource_summary": monitor.summary(),
        "retry_queue": serialized_queue,
        "results": {
            f"{k[0]},{k[1]}": {
                "z": int(v["z"]),
                "lb": int(v["lb"]),
                "ub": int(v["ub"]) if v["ub"] is not None else None,
                "time_sec": round(float(v["time_sec"]), 6),
                "status": v["status"],
                "attempts": int(v["attempts"]),
                "last_ttl": v["last_ttl"],
                "next_ttl": v["next_ttl"],
            }
            for k, v in sorted(results_dict.items())
        },
        "best_matrices": {
            f"{k[0]},{k[1]}": mat
            for k, mat in sorted(mat_cache.items()) if mat is not None
        },
    }
    if include_series:
        payload["resource_series"] = {
            "timestamps_sec": monitor.timestamps,
            "cpu_percent": monitor.cpu_percent,
            "process_ram_mb": monitor.process_ram_mb,
            "system_ram_percent": monitor.system_ram_percent,
        }

    atomic_write_json(os.path.join(output_dir, "results_full.json"), payload)
    return z_matrix, ub_matrix, t_matrix, status_matrix


def save_heatmap_png(save_path, m_list, n_list, s, t, title_tag, z_matrix, ub_matrix, t_matrix, status_matrix):
    fig, ax = plt.subplots(figsize=(max(9, len(n_list) * 0.9), max(7, len(m_list) * 0.68)))
    t_plot = np.clip(t_matrix, 1e-4, None)
    im = ax.imshow(
        t_plot,
        cmap="RdYlGn_r",
        norm=LogNorm(vmin=1e-4, vmax=max(10.0, float(np.max(t_plot)))),
        aspect="auto"
    )

    ax.set_xticks(np.arange(len(n_list)))
    ax.set_yticks(np.arange(len(m_list)))
    ax.set_xticklabels(n_list, fontsize=10, fontweight="bold")
    ax.set_yticklabels(m_list, fontsize=10, fontweight="bold")
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Oszlopok száma (n)", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("Sorok száma (m)", fontsize=12, fontweight="bold", labelpad=10)

    for i in range(len(m_list)):
        for j in range(len(n_list)):
            st = status_matrix[i][j]
            if st == "SKIPPED":
                ax.text(j, i, "-", ha="center", va="center", color="gray", fontsize=9)
                continue
            z_val = z_matrix[i, j]
            ub_val = ub_matrix[i, j]
            t_val = t_matrix[i, j]

            time_str = f"{t_val*1000:.0f}ms" if t_val < 1.0 else f"{t_val:.1f}s"
            if st.startswith("OPTIMAL"):
                val_str = f"{z_val}"
                if "PROJECTIVE" in st:
                    time_str += " (P)"
            else:
                ub_str = str(ub_val) if ub_val >= 0 else "?"
                val_str = f"{z_val}..{ub_str}"
                tag = "INT" if ("INTERRUPTED" in st or "IN_PROGRESS" in st) else "TTL"
                time_str += f" ({tag})"

            text_color = "white" if t_val > 3.0 else "black"
            ax.text(
                j, i, f"{val_str}\n({time_str})",
                ha="center", va="center", color=text_color,
                fontsize=7.5, fontweight="bold"
            )

    cbar = fig.colorbar(im, ax=ax, pad=0.03)
    cbar.set_label("Összesített futásidő (másodperc, log skála)", fontsize=11)
    plt.title(f"Zarankiewicz z(m, n; {s}, {t}) {title_tag}", fontsize=12, fontweight="bold", pad=25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def print_colored_table(m_list, n_list, s, t, title_tag, z_matrix, ub_matrix, t_matrix, status_matrix, pending_queue):
    def color_cell(text, t_sec, status):
        if status == "SKIPPED":
            return f"\033[47;30m{text}\033[0m"
        if not status.startswith("OPTIMAL"):
            return f"\033[45;97m{text}\033[0m"
        if t_sec < 0.05:
            return f"\033[42;30m{text}\033[0m"
        elif t_sec < 1.0:
            return f"\033[46;30m{text}\033[0m"
        elif t_sec < 10.0:
            return f"\033[43;30m{text}\033[0m"
        else:
            return f"\033[41;97m{text}\033[0m"

    print(f"\n=== ZARANKIEWICZ z(m, n; {s}, {t}) {title_tag} ===")
    header = "  m \\ n |" + "".join(f"{n:^8}" for n in n_list)
    print(header)
    print("-" * len(header))

    unfinished = []
    for i, m in enumerate(m_list):
        row_str = f" {m:>5}  |"
        for j, n in enumerate(n_list):
            st = status_matrix[i][j]
            if st == "SKIPPED":
                cell_txt = "-".center(8)
            elif st.startswith("OPTIMAL"):
                cell_txt = f"{z_matrix[i, j]}".center(8)
            else:
                ub_s = str(ub_matrix[i, j]) if ub_matrix[i, j] >= 0 else "?"
                cell_txt = f"{z_matrix[i, j]}..{ub_s}".center(8)
                unfinished.append((m, n, z_matrix[i, j], ub_matrix[i, j], t_matrix[i, j], st))
            row_str += color_cell(cell_txt, t_matrix[i, j], st)
        print(row_str)

    if unfinished:
        print("\nNem végleges (mentett [lb..ub]) cellák:")
        for m, n, lb_v, ub_v, t_v, st in unfinished:
            print(f"  ({m:>2}, {n:>2}): lb={lb_v}, ub={ub_v} | összidő={t_v:.1f}s | {st}")

    if pending_queue:
        preview = ", ".join(f"({it['m']},{it['n']})@{it['next_ttl']}s" for it in pending_queue[:10])
        more = f" ... (+{len(pending_queue) - 10} további)" if len(pending_queue) > 10 else ""
        print(f"\nVárólista ({len(pending_queue)} elem): {preview}{more}")


# -------------------------------------------------------------------------
# 4. Paraméterek feloldása (CLI felülírás + checkpoint öröklés) és Fő ciklus
# -------------------------------------------------------------------------
ORDER_CHOICES = ["edge-neighbors", "wavefront", "row-major", "col-major", "diagonal"]


def resolve_effective_config(args):
    """
    Ha --resume meg van adva, betölti a mentett paramétereket alapértelmezésként,
    és csak azokat írja felül, amelyeket a felhasználó a mostani parancssorban
    ténylegesen megadott (flag_provided).
    """
    loaded_res = {}
    loaded_mats = {}
    saved_params = {}
    loaded_from = None
    resumed_dir = None

    if args.resume:
        loaded_res, loaded_mats, saved_params, loaded_from, resumed_dir = load_checkpoint(
            args.resume,
            expected_s=args.s if args.s is not None else None,
            expected_t=args.t if args.t is not None else None,
        )

    # Alapértelmezett értékek (ha nincs checkpoint vagy egy régebbi JSON-ban hiányzik a kulcs)
    saved_m_vals = saved_params.get("m_values")
    saved_n_vals = saved_params.get("n_values")

    def_m_min = saved_params.get("m_min", saved_m_vals[0] if saved_m_vals else 4)
    def_m_max = saved_params.get("m_max", saved_m_vals[-1] if saved_m_vals else 16)
    def_n_min = saved_params.get("n_min", saved_n_vals[0] if saved_n_vals else 4)
    def_n_max = saved_params.get("n_max", saved_n_vals[-1] if saved_n_vals else 16)
    def_s = saved_params.get("s", 2)
    def_t = saved_params.get("t", 2)
    def_order = saved_params.get("order", "edge-neighbors")
    if def_order not in ORDER_CHOICES:
        def_order = "edge-neighbors"

    # initial_ttl_sec lehet None a JSON-ban (= végtelen TTL, azaz 0.0)
    if "initial_ttl_sec" in saved_params:
        saved_init_ttl = saved_params["initial_ttl_sec"]
        def_init_ttl = 0.0 if saved_init_ttl is None else float(saved_init_ttl)
    else:
        def_init_ttl = 5.0

    def_ttl_factor = float(saved_params.get("ttl_factor", 4.0))
    def_max_ttl = saved_params.get("max_ttl_sec", None)
    def_use_cache = bool(saved_params.get("use_cache", True))
    def_use_extra_math = bool(saved_params.get("use_extra_math", False))
    def_workers = int(saved_params.get("workers", os.cpu_count() or 8))

    # Tényleges (effective) értékek: parancssori kapcsoló > mentett checkpoint > gyári alapérték
    m_min = args.m_min if args.m_min is not None else int(def_m_min)
    m_max = args.m_max if args.m_max is not None else int(def_m_max)
    n_min = args.n_min if args.n_min is not None else int(def_n_min)
    n_max = args.n_max if args.n_max is not None else int(def_n_max)
    s = args.s if args.s is not None else int(def_s)
    t = args.t if args.t is not None else int(def_t)
    order_mode = args.order if args.order is not None else def_order

    raw_init_ttl = args.initial_ttl if args.initial_ttl is not None else def_init_ttl
    initial_ttl = float(raw_init_ttl) if (raw_init_ttl is not None and float(raw_init_ttl) > 0) else None
    ttl_factor = max(1.1, float(args.ttl_factor if args.ttl_factor is not None else def_ttl_factor))

    raw_max_ttl = args.max_ttl if args.max_ttl is not None else def_max_ttl
    max_ttl = float(raw_max_ttl) if (raw_max_ttl is not None and float(raw_max_ttl) > 0) else None

    if args.cache_mode == "off":
        use_cache = False
    elif args.cache_mode == "on":
        use_cache = True
    else:
        use_cache = def_use_cache

    if args.extra_math_mode == "on":
        use_extra_math = True
    elif args.extra_math_mode == "off":
        use_extra_math = False
    else:
        use_extra_math = def_use_extra_math

    workers = args.workers if args.workers is not None else def_workers

    if m_min > m_max or n_min > n_max:
        raise ValueError(f"Érvénytelen tartomány: m={m_min}..{m_max}, n={n_min}..{n_max}")

    cfg = {
        "m_min": m_min,
        "m_max": m_max,
        "n_min": n_min,
        "n_max": n_max,
        "s": s,
        "t": t,
        "order": order_mode,
        "initial_ttl": initial_ttl,
        "ttl_factor": ttl_factor,
        "max_ttl": max_ttl,
        "use_cache": use_cache,
        "use_extra_math": use_extra_math,
        "workers": workers,
        "loaded_res": loaded_res,
        "loaded_mats": loaded_mats,
        "loaded_from": loaded_from,
        "resumed_dir": resumed_dir,
    }
    return cfg


def run_zarankiewicz_cli(args):
    cfg = resolve_effective_config(args)

    m_list = list(range(cfg["m_min"], cfg["m_max"] + 1))
    n_list = list(range(cfg["n_min"], cfg["n_max"] + 1))
    max_m, max_n = max(m_list), max(n_list)
    s, t = cfg["s"], cfg["t"]
    use_cache = cfg["use_cache"]
    use_extra_math = cfg["use_extra_math"]
    order_mode = cfg["order"]
    initial_ttl = cfg["initial_ttl"]
    ttl_factor = cfg["ttl_factor"]
    max_ttl = cfg["max_ttl"]
    workers = cfg["workers"]

    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    cache_tag = "cacheON" if use_cache else "cacheOFF"
    math_tag = "mathON" if use_extra_math else "mathOFF"
    ttl_tag = "ttlNone" if initial_ttl is None else (
        f"waveTTL{int(initial_ttl)}-{int(max_ttl)}s" if max_ttl else f"waveTTL{int(initial_ttl)}s"
    )
    title_tag = f"[{cache_tag} | {math_tag} | {ttl_tag} | {order_mode}] – {run_timestamp}"

    results_dict = {}
    z_cache = {}
    mat_cache = {}
    resumed_dir = cfg["resumed_dir"]

    if args.resume:
        loaded_res = cfg["loaded_res"]
        loaded_mats = cfg["loaded_mats"]
        results_dict.update(loaded_res)
        mat_cache.update(loaded_mats)
        if use_cache:
            z_cache.update(loaded_res)
        n_opt = sum(1 for e in loaded_res.values() if e["status"].startswith("OPTIMAL"))
        n_part = len(loaded_res) - n_opt
        print(
            f"[RESUME] Betöltve {len(loaded_res)} cella ({n_opt} OPTIMAL, {n_part} függőben [lb..ub], "
            f"{len(loaded_mats)} mátrix) innen: {cfg['loaded_from']}",
            flush=True
        )

    if args.resume and args.in_place and resumed_dir:
        output_dir = resumed_dir
    else:
        output_dir = os.path.join(
            args.save_dir,
            f"{run_timestamp}_{cache_tag}_{math_tag}_{ttl_tag}_{order_mode}_s{s}_t{t}_m{m_list[0]}-{m_list[-1]}_n{n_list[0]}-{n_list[-1]}"
        )
    os.makedirs(output_dir, exist_ok=True)

    if use_cache:
        target_pairs = [
            (m, n)
            for m in range(1, max_m + 1)
            for n in range(1, max_n + 1)
            if not (s == t and m > n)
        ]
    else:
        target_pairs = [(m, n) for m in m_list for n in n_list]

    def store_cell(m, n, entry, best_mat):
        results_dict[(m, n)] = entry
        if best_mat is not None:
            mat_cache[(m, n)] = best_mat
            if use_cache and s == t and m != n:
                mat_cache[(n, m)] = canonicalize_weightlex([list(r) for r in zip(*best_mat)])
        if use_cache:
            z_cache[(m, n)] = entry
            if s == t and m != n:
                sym_st = (
                    "OPTIMAL (SYMMETRY)"
                    if entry["status"].startswith("OPTIMAL")
                    else f"{entry['status']} (SYMMETRY)"
                )
                sym_entry = make_entry(
                    entry["z"], entry["lb"], entry["ub"], 0.0, sym_st,
                    attempts=entry["attempts"], last_ttl=entry["last_ttl"], next_ttl=entry["next_ttl"]
                )
                z_cache[(n, m)] = sym_entry
                results_dict[(n, m)] = sym_entry

    def is_opt(cm, cn):
        e = z_cache.get((cm, cn))
        return e is not None and e["status"].startswith("OPTIMAL")

    def count_opt_neighbors(m, n):
        has_top = (m == 1) or is_opt(m - 1, n)
        has_left = (n == 1) or is_opt(m, n - 1)
        has_bottom = (m < max_m) and is_opt(m + 1, n)
        has_right = (n < max_n) and is_opt(m, n + 1)
        pred_opt = int(has_top) + int(has_left)
        total_adj = pred_opt + int(has_bottom) + int(has_right)
        diag_opt = int((m == 1 or n == 1) or is_opt(m - 1, n - 1))
        return total_adj, pred_opt, diag_opt

    # 1. LÉPÉS: 0 ms-os szél-előtöltés (triviális, Čulik és egzakt projektív cellák)
    if use_cache and order_mode in ("edge-neighbors", "wavefront", "diagonal"):
        t0_pre = time.perf_counter()
        pre_solved = 0
        for m, n in target_pairs:
            if (m, n) in results_dict and results_dict[(m, n)]["status"].startswith("OPTIMAL"):
                if s == t and m != n and (n, m) not in results_dict:
                    prev = results_dict[(m, n)]
                    sym = make_entry(prev["z"], prev["lb"], prev["ub"], 0.0, "OPTIMAL (SYMMETRY)")
                    results_dict[(n, m)] = sym
                    z_cache[(n, m)] = sym
                continue
            if is_instant_analytical(m, n, s, t, use_extra_math=use_extra_math):
                entry, best_mat, _, _ = solve_zarankiewicz_single(
                    m, n, s=s, t=t, time_limit=None,
                    z_cache=z_cache, mat_cache=mat_cache, workers=workers,
                    use_cache=True, use_extra_math=use_extra_math
                )
                store_cell(m, n, entry, best_mat)
                pre_solved += 1
        if pre_solved > 0:
            print(
                f"[ELŐTÖLTÉS] {pre_solved} triviális / Čulik / projektív szélcella azonnal lezárva "
                f"({time.perf_counter() - t0_pre:.2f}s).",
                flush=True
            )

    # 2. LÉPÉS: Várólista felépítése a fennmaradó nem-OPTIMAL cellákból
    pending_queue = []
    for m, n in target_pairs:
        if (m, n) in results_dict:
            prev = results_dict[(m, n)]
            st = prev["status"]
            if st.startswith("OPTIMAL"):
                if use_cache and s == t and m != n and (n, m) not in results_dict:
                    sym = make_entry(prev["z"], prev["lb"], prev["ub"], 0.0, "OPTIMAL (SYMMETRY)")
                    results_dict[(n, m)] = sym
                    z_cache[(n, m)] = sym
                continue

            if "MAX_TTL" in st:
                prev_last = prev.get("last_ttl") or 0.0
                if not args.retry_max_ttl and (max_ttl is not None and prev_last >= max_ttl - 1e-6):
                    continue

            assigned_ttl = ttl_for_attempt(prev["attempts"], initial_ttl, ttl_factor, max_ttl)
            pending_queue.append({"m": m, "n": n, "next_ttl": assigned_ttl})
        else:
            pending_queue.append({"m": m, "n": n, "next_ttl": initial_ttl})

    def queue_sort_key(item):
        m, n = item["m"], item["n"]
        ttl_key = item["next_ttl"] if item["next_ttl"] is not None else float("inf")

        if order_mode == "row-major":
            return (ttl_key, m, n)

        if order_mode == "col-major":
            return (ttl_key, n, m)

        if order_mode == "diagonal":
            return (ttl_key, m + n, m, n)

        if order_mode == "wavefront":
            base = (m + n, -abs(m - n), m, n) if use_cache else (m, n)
            return (ttl_key,) + base

        # edge-neighbors mód (alapértelmezett):
        if not use_cache:
            return (ttl_key, min(m, n), -abs(m - n), m + n, m, n)

        total_adj, pred_opt, diag_opt = count_opt_neighbors(m, n)
        return (
            ttl_key,         # 1. Egységes TTL-hullám
            -total_adj,      # 2. Legtöbb ismert OPTIMAL szomszéd (4-es környezet) előre
            min(m, n),       # 3. Külső rétegek / keskeny szélek előre
            -abs(m - n),     # 4. Nagyobb |m - n| eltérés (könnyebb téglalapok) előre
            -pred_opt,       # 5. Kisebb szomszédok (m-1, n) & (m, n-1) előnyben
            -diag_opt,       # 6. Átlós (m-1, n-1) szomszéd bónusz
            m + n,           # 7. Kisebb összméret előre
            m, n,
        )

    def sort_queue():
        pending_queue.sort(key=queue_sort_key)

    sort_queue()

    ttl_desc = (
        "Nincs (végtelen)"
        if initial_ttl is None
        else f"egységes lépcsők: kezdő={initial_ttl}s, szorzó={ttl_factor}x, max={f'{max_ttl}s' if max_ttl else 'végtelen'}"
    )
    print(
        f"=== INDÍTÁS [{run_timestamp}] ===\n"
        f"  Paraméterek:     s={s}, t={t}, m={cfg['m_min']}..{cfg['m_max']}, n={cfg['n_min']}..{cfg['n_max']}\n"
        f"  Bejárási mód:    {order_mode} (use_cache={use_cache}, use_extra_math={use_extra_math})\n"
        f"  TTL ütemezés:    {ttl_desc}\n"
        f"  Várólista méret: {len(pending_queue)} / {len(target_pairs)} cella\n"
        f"  CPU szálak:      {workers} (rendszer logikai magok: {os.cpu_count()})\n"
        f"  Mentési mappa:   {os.path.abspath(output_dir)}\n",
        flush=True
    )

    def handle_sigterm(signum, frame):
        raise KeyboardInterrupt("SIGTERM fogadva")

    signal.signal(signal.SIGTERM, handle_sigterm)

    monitor = ResourceMonitor(interval=args.monitor_interval)
    monitor.start()
    save_lock = threading.Lock()
    step_counter = 0

    try:
        while pending_queue:
            item = pending_queue.pop(0)
            m, n = item["m"], item["n"]
            current_ttl = item["next_ttl"]
            step_counter += 1

            adj_cnt, _, _ = count_opt_neighbors(m, n) if use_cache else (0, 0, 0)

            prev_entry = results_dict.get((m, n))
            resume_state = None
            if prev_entry is not None:
                resume_state = {
                    "lb": prev_entry["lb"],
                    "ub": prev_entry["ub"],
                    "time_sec": prev_entry["time_sec"],
                    "attempts": prev_entry["attempts"],
                    "matrix": mat_cache.get((m, n)),
                }

            prev_t_cell = resume_state["time_sec"] if resume_state else 0.0
            prev_att_cell = resume_state["attempts"] if resume_state else 0

            def _make_live_cb(cur_m, cur_n, base_t, base_att, cur_ttl):
                def _cb(cur_lb, cur_ub, cur_mat, dt):
                    with save_lock:
                        live_entry = make_entry(
                            cur_lb, cur_lb, cur_ub, base_t + dt, "IN_PROGRESS",
                            attempts=base_att, last_ttl=cur_ttl, next_ttl=cur_ttl
                        )
                        results_dict[(cur_m, cur_n)] = live_entry
                        if cur_mat is not None:
                            mat_cache[(cur_m, cur_n)] = cur_mat
                        temp_q = [{"m": cur_m, "n": cur_n, "next_ttl": cur_ttl}] + pending_queue
                        save_results_locally(
                            output_dir, m_list, n_list, s, t, initial_ttl, ttl_factor, max_ttl, workers,
                            use_cache, use_extra_math, order_mode,
                            results_dict, mat_cache, temp_q, monitor, include_series=False
                        )
                return _cb

            entry, best_mat, was_interrupted, run_elapsed = solve_zarankiewicz_single(
                m, n, s=s, t=t,
                time_limit=current_ttl,
                z_cache=z_cache if use_cache else None,
                mat_cache=mat_cache if use_cache else None,
                workers=workers,
                use_cache=use_cache,
                use_extra_math=use_extra_math,
                resume_state=resume_state,
                on_improve_cb=_make_live_cb(m, n, prev_t_cell, prev_att_cell, current_ttl),
            )

            requeued_ttl = None
            solved_optimal = entry["status"].startswith("OPTIMAL")
            if not solved_optimal:
                if was_interrupted:
                    entry["next_ttl"] = current_ttl
                    pending_queue.insert(0, {"m": m, "n": n, "next_ttl": current_ttl})
                elif current_ttl is not None and max_ttl is not None and current_ttl >= max_ttl - 1e-6:
                    entry["status"] = "FEASIBLE (MAX_TTL)"
                    entry["next_ttl"] = None
                elif current_ttl is not None:
                    requeued_ttl = ttl_for_attempt(entry["attempts"], initial_ttl, ttl_factor, max_ttl)
                    entry["status"] = "DEFERRED (TTL)"
                    entry["next_ttl"] = requeued_ttl
                    pending_queue.append({"m": m, "n": n, "next_ttl": requeued_ttl})

            with save_lock:
                store_cell(m, n, entry, best_mat)

            if not was_interrupted and (
                requeued_ttl is not None or (use_cache and order_mode == "edge-neighbors" and solved_optimal)
            ):
                sort_queue()

            if was_interrupted or run_elapsed >= 0.05 or requeued_ttl is not None or (m >= cfg["m_min"] and n >= cfg["n_min"]):
                now_str = datetime.now().strftime("%H:%M:%S")
                ram_mb = monitor.current_ram_mb()
                ttl_info = f"TTL={current_ttl:.1f}s" if current_ttl is not None else "TTL=inf"
                nb_info = f"sz:{adj_cnt}" if use_cache else "noC"
                if solved_optimal:
                    val_disp = f"z={entry['z']:>3}       "
                    extra_disp = entry["status"]
                else:
                    ub_s = str(entry["ub"]) if entry["ub"] is not None else "?"
                    val_disp = f"[{entry['lb']:>3}..{ub_s:<3}] "
                    if requeued_ttl is not None:
                        extra_disp = f"DEFERRED -> next_ttl={requeued_ttl:.1f}s (sor:{len(pending_queue)})"
                    else:
                        extra_disp = entry["status"]
                print(
                    f"[{now_str}] #{step_counter:>3} ({m:>2},{n:>2}) [{ttl_info:<10} {nb_info}] -> "
                    f"{val_disp} | {run_elapsed:>6.2f}s (össz:{entry['time_sec']:>6.1f}s) | "
                    f"{extra_disp} | RAM: {ram_mb:>6.1f} MB",
                    flush=True
                )

            if was_interrupted:
                break

            if run_elapsed >= 0.2 or requeued_ttl is not None or step_counter % 10 == 0 or not pending_queue:
                with save_lock:
                    save_results_locally(
                        output_dir, m_list, n_list, s, t, initial_ttl, ttl_factor, max_ttl, workers,
                        use_cache, use_extra_math, order_mode,
                        results_dict, mat_cache, pending_queue, monitor, include_series=False
                    )

    except KeyboardInterrupt:
        print("\n[MEGSZAKÍTVA] Leállítási jelzés észlelve. Részeredmények mentése folyamatban...", flush=True)
    finally:
        monitor.stop()

    z_matrix, ub_matrix, t_matrix, status_matrix = save_results_locally(
        output_dir, m_list, n_list, s, t, initial_ttl, ttl_factor, max_ttl, workers,
        use_cache, use_extra_math, order_mode,
        results_dict, mat_cache, pending_queue, monitor, include_series=True
    )

    if not args.no_color_table:
        print_colored_table(m_list, n_list, s, t, title_tag, z_matrix, ub_matrix, t_matrix, status_matrix, pending_queue)

    res_stats = monitor.summary()
    print(f"\nÖsszesített számítási idő (kért rácson): {float(np.sum(t_matrix)):.3f} s")
    if res_stats:
        print("=== ERŐFORRÁS-KIHASZNÁLTSÁG ===")
        print(f"  Valós futásidő (ebben a körben): {res_stats['duration_sec']} s")
        print(
            f"  CPU (átlag / csúcs):             {res_stats['cpu_avg_percent']}% / {res_stats['cpu_max_percent']}% "
            f"({res_stats['cpu_logical_cores']} logikai mag)"
        )
        print(f"  Folyamat RAM (átl / csúcs):      {res_stats['process_ram_avg_mb']} MB / {res_stats['process_ram_peak_mb']} MB")
        print(
            f"  Rendszer RAM csúcs:              {res_stats['system_ram_peak_percent']}% "
            f"(összesen {res_stats['total_system_ram_gb']} GB)"
        )

    if not args.no_plots:
        heatmap_path = os.path.join(output_dir, "heatmap_z.png")
        resource_plot_path = os.path.join(output_dir, "resource_usage.png")
        save_heatmap_png(heatmap_path, m_list, n_list, s, t, title_tag, z_matrix, ub_matrix, t_matrix, status_matrix)
        monitor.save_plot(resource_plot_path)
        print(f"\nGrafikonok elmentve:\n  - {heatmap_path}\n  - {resource_plot_path}")

    print(f"\nMinden adat elmentve ide:\n  {os.path.abspath(output_dir)}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Zarankiewicz z(m, n; s, t) végleges CLI megoldó paraméterezhető bejárási sorrenddel "
            "és automatikus checkpoint-örökléssel (--resume)."
        )
    )
    parser.add_argument("--m-min", type=int, default=None, help="Kezdő sorok száma (alap: 4, vagy --resume értéke)")
    parser.add_argument("--m-max", type=int, default=None, help="Maximális sorok száma (alap: 16, vagy --resume értéke)")
    parser.add_argument("--n-min", type=int, default=None, help="Kezdő oszlopok száma (alap: 4, vagy --resume értéke)")
    parser.add_argument("--n-max", type=int, default=None, help="Maximális oszlopok száma (alap: 16, vagy --resume értéke)")
    parser.add_argument("-s", type=int, default=None, help="Tiltott részmátrix sorainak száma (alap: 2, vagy --resume értéke)")
    parser.add_argument("-t", type=int, default=None, help="Tiltott részmátrix oszlopainak száma (alap: 2, vagy --resume értéke)")
    parser.add_argument(
        "--order", choices=ORDER_CHOICES, default=None,
        help=(
            "Bejárási sorrend (alap: edge-neighbors, vagy --resume értéke): "
            "edge-neighbors (szélek + legtöbb kész szomszéd előre), "
            "wavefront (átlós, |m-n| szerint), "
            "row-major (sorfolytonos), "
            "col-major (oszlopfolytonos), "
            "diagonal (egyszerű átlós m+n szerint)"
        )
    )
    parser.add_argument(
        "--initial-ttl", type=float, default=None,
        help="Kezdő TTL másodpercben cellánként (alap: 5.0, vagy --resume értéke; 0 = végtelen)"
    )
    parser.add_argument(
        "--ttl-factor", type=float, default=None,
        help="Egységes TTL-lépcső szorzó körönként (alap: 4.0, vagy --resume értéke)"
    )
    parser.add_argument(
        "--max-ttl", type=float, default=None,
        help="Maximális TTL egy cellára másodpercben (alap: nincs felső korlát, vagy --resume értéke)"
    )

    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--cache", dest="cache_mode", action="store_const", const="on", default=None,
        help="Cache explicit bekapcsolása (felülírja a checkpoint beállítását)"
    )
    cache_group.add_argument(
        "--no-cache", dest="cache_mode", action="store_const", const="off",
        help="Cache kikapcsolása (felülírja a checkpoint beállítását)"
    )

    math_group = parser.add_mutually_exclusive_group()
    math_group.add_argument(
        "--extra-math", dest="extra_math_mode", action="store_const", const="on", default=None,
        help="Extra matematikai tételek (véges projektív síkok) bekapcsolása"
    )
    math_group.add_argument(
        "--no-extra-math", dest="extra_math_mode", action="store_const", const="off",
        help="Extra matematikai tételek kikapcsolása (felülírja a checkpoint beállítását)"
    )

    parser.add_argument(
        "--workers", type=int, default=None,
        help="CP-SAT CPU szálak száma (alap: összes logikai mag, vagy --resume értéke)"
    )
    parser.add_argument("--save-dir", type=str, default="zarankiewicz_eredmenyek", help="Mentési alapmappa")
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Korábbi mentési mappa vagy results_full.json útvonala (automatikusan örökli az eredeti paramétereket)"
    )
    parser.add_argument(
        "--in-place", action="store_true",
        help="--resume esetén ugyanabba a mappába ment tovább új mappa létrehozása helyett"
    )
    parser.add_argument(
        "--retry-max-ttl", action="store_true",
        help="--resume esetén újrapróbálja a korábban --max-ttl plafonig eljutott cellákat is"
    )
    parser.add_argument("--monitor-interval", type=float, default=1.0, help="CPU/RAM mintavételi idő mp-ben (alap: 1.0)")
    parser.add_argument("--no-plots", action="store_true", help="PNG grafikonok generálásának kikapcsolása")
    parser.add_argument("--no-color-table", action="store_true", help="ANSI színes tábla kikapcsolása (logoláshoz)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_zarankiewicz_cli(parse_args())
