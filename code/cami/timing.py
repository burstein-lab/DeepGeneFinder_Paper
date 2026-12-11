"""Wall-clock timing of one caller process, for the CAMI runtime table (code/cami/run_callers.py).

timed(cmd) runs one tool process under `/usr/bin/time -v` and returns wall_s (spawn to reaped, incl. model load and
output write), the GNU time fields, tree_rss_peak_mb (summed RSS of the process tree), gpu_pid_in_tree (the tool's own
processes used CUDA: the table's GPU column), gpu_foreign_pids and other_cpu_cores_* (load not from the tool).
Before each run wait_idle() waits for no CUDA process and CPU busy < IDLE_CPU; with DGF_IDLE_STRICT=0 it gives up
after DGF_IDLE_MAX_WAIT s and the run is flagged not idle. Self-test: python code/cami/timing.py
"""
import json
import os
import shlex
import statistics
import subprocess
import threading
import time

IDLE_CPU = 0.05      # fraction of all logical CPUs (32 here -> 1.6 busy cores) allowed for 'idle'
IDLE_MAX_WAIT = 1800
OTHER_CPU_FLAG = 1.0  # mean busy cores of OTHER processes during a run at/above which the run is flagged not idle


def cpu_busy(dt=3.0):
    def rd():
        v = list(map(int, open("/proc/stat").readline().split()[1:]))
        idle = v[3] + v[4]
        return sum(v), idle
    t0, i0 = rd()
    time.sleep(dt)
    t1, i1 = rd()
    return 1.0 - (i1 - i0) / max(1, t1 - t0)


GPU_POLL_MS = 100  # gpu_stream(): nvidia-smi --query-compute-apps loop period


def gpu_apps():
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    out = []
    for line in r.stdout.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 2 and p[0].isdigit():
            out.append((int(p[0]), float(p[1]) if p[1].replace(".", "").isdigit() else 0.0))
    return out


def machine():
    """Static machine state recorded with every run (power profile governs GPU runtime on this laptop)."""
    def sh(c):
        try:
            return subprocess.run(c, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return None
    prof = None
    try:
        prof = open("/sys/firmware/acpi/platform_profile").read().strip()
    except OSError:
        pass
    cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), None)
    # the laptop GPU reports power.limit as [N/A] in --query-gpu; the -q POWER page has the enforced limit
    pw = sh(["nvidia-smi", "-q", "-d", "POWER"]) or ""
    lim = next((ln.split(":", 1)[1].strip() for ln in pw.splitlines() if "Current Power Limit" in ln
                and "N/A" not in ln), None)
    return dict(platform_profile=prof, cpu=cpu, logical_cpus=os.cpu_count(),
                mem_total_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
                gpu=sh(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
                gpu_power_limit=lim)


def wait_idle(warm_files=(), max_wait=None):
    """Pre-read the input files (warm page cache, same for every tool), then wait until the machine is idle."""
    for f in warm_files:
        with open(f, "rb") as fh:
            while fh.read(1 << 24):
                pass
    if max_wait is None:
        max_wait = float(os.environ.get("DGF_IDLE_MAX_WAIT", IDLE_MAX_WAIT))
    t0 = time.time()
    while True:
        apps = gpu_apps()
        busy = cpu_busy()
        if not apps and busy < IDLE_CPU:
            return dict(cpu_busy_frac=round(busy, 4), gpu_apps=0, loadavg=list(os.getloadavg()),
                        waited_s=round(time.time() - t0, 1))
        if time.time() - t0 > max_wait:
            if os.environ.get("DGF_IDLE_STRICT", "1") == "0":  # long runs on a shared machine: record and go on
                return dict(cpu_busy_frac=round(busy, 4), gpu_apps=len(apps or []), loadavg=list(os.getloadavg()),
                            waited_s=round(time.time() - t0, 1), idle=False)
            raise RuntimeError(f"machine not idle after {max_wait}s: cpu_busy={busy:.3f} gpu_apps={apps}")
        time.sleep(5)


def _sys_cpu():
    v = list(map(int, open("/proc/stat").readline().split()[1:]))
    return sum(v), v[3] + v[4]  # (total jiffies, idle + iowait jiffies)


def _tree(pid):
    import psutil
    try:
        p = psutil.Process(pid)
        return [p] + p.children(recursive=True)
    except psutil.Error:
        return []


def timed(cmd, cwd=None, env=None, stdin_yes=False, log=None, timeout=None):
    """Run cmd (list) once under /usr/bin/time -v; -> dict of measurements (see module docstring)."""
    import psutil
    import tempfile
    tf = tempfile.NamedTemporaryFile(prefix="gnutime_", suffix=".txt", delete=False)
    tf.close()
    full = ["/usr/bin/time", "-v", "-o", tf.name] + list(cmd)
    st = dict(rss=0.0, gpu=False, gmem=0.0, gpu_pids=set(), foreign=set(), other=[], gmem_tree=0.0, stop=False)
    lf = open(log, "w") if log else subprocess.DEVNULL
    t0 = time.perf_counter()
    pr = subprocess.Popen(full, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT if log else subprocess.DEVNULL,
                          stdin=subprocess.PIPE if stdin_yes else subprocess.DEVNULL)

    # `yes |` for tools that ask a one-time question
    def feed():
        try:
            while pr.poll() is None:
                pr.stdin.write(b"y\n" * 64)
                pr.stdin.flush()
                time.sleep(1)
        except (BrokenPipeError, OSError):
            pass

    ncpu = os.cpu_count() or 1

    def mon():
        k = 0
        last = None  # (time, system total jiffies, system idle jiffies, {pid: tree cpu seconds})
        while not st["stop"]:
            tree = _tree(pr.pid)
            rss, cpu = 0, {}
            for p in tree:
                try:
                    rss += p.memory_info().rss
                    if k % 20 == 0:
                        ct = p.cpu_times()
                        cpu[p.pid] = ct.user + ct.system
                except psutil.Error:
                    pass
            st["rss"] = max(st["rss"], rss / 2**20)
            if k % 2 == 0:
                apps = gpu_apps() or []
                if apps:
                    st["gpu"] = True
                    st["gmem"] = max(st["gmem"], sum(m for _, m in apps))
                    # tree before AND after the query: a process that created its CUDA context meanwhile is the tool's
                    mine = {p.pid for p in tree} | {p.pid for p in _tree(pr.pid)}
                    st["gmem_tree"] = max(st["gmem_tree"], sum(m for pid, m in apps if pid in mine))
                    st["gpu_pids"].update(pid for pid, _ in apps if pid in mine)
                    st["foreign"].update(pid for pid, _ in apps if pid not in mine)
            if k % 20 == 0:  # ~10 s: CPU load that is not the tool's
                try:
                    tot, idl = _sys_cpu()
                    now = (time.perf_counter(), tot, idl, cpu)
                    if last is not None and now[0] > last[0]:
                        dt = now[0] - last[0]
                        sys_busy = (1.0 - (idl - last[2]) / max(1, tot - last[1])) * ncpu
                        mine = sum(max(0.0, c - last[3].get(pid, 0.0)) for pid, c in cpu.items()) / dt
                        st["other"].append(max(0.0, sys_busy - mine))
                    last = now
                except (OSError, ValueError):
                    pass
            k += 1
            time.sleep(0.5)

    def gpu_stream():
        """Poll CUDA processes every GPU_POLL_MS (mon() misses sub-second runs); the tool's = pr is an ancestor."""
        import psutil
        sp = st.get("gpu_stream")
        if sp is None:
            return
        mine, peak = {}, {}
        for line in sp.stdout:
            f = [x.strip() for x in line.split(",")]
            if len(f) != 2 or not f[0].isdigit():
                continue
            pid, mem = int(f[0]), float(f[1]) if f[1].replace(".", "").isdigit() else 0.0
            if pid not in mine:
                try:
                    mine[pid] = pid == pr.pid or pr.pid in {a.pid for a in psutil.Process(pid).parents()}
                except psutil.Error:
                    mine[pid] = False
            peak[pid] = max(peak.get(pid, 0.0), mem)
            st["gpu"] = True
            st["gmem"] = max(st["gmem"], sum(peak.values()))
            if mine[pid]:
                st["gpu_pids"].add(pid)
                st["gmem_tree"] = max(st["gmem_tree"], sum(m for q, m in peak.items() if mine.get(q)))
            else:
                st["foreign"].add(pid)

    try:  # started here so the shutdown below always sees it
        st["gpu_stream"] = subprocess.Popen(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                             "--format=csv,noheader,nounits", "-lms", str(GPU_POLL_MS)],
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        st["gpu_stream"] = None
    th = threading.Thread(target=mon, daemon=True)
    th.start()
    tg = threading.Thread(target=gpu_stream, daemon=True)
    tg.start()
    if stdin_yes:
        threading.Thread(target=feed, daemon=True).start()
    try:
        rc = pr.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pr.kill()
        pr.wait()
        rc = "timeout"
    wall = time.perf_counter() - t0
    st["stop"] = True
    th.join()
    if st.get("gpu_stream"):
        st["gpu_stream"].terminate()
        st["gpu_stream"].wait()
    tg.join(timeout=5)
    if log:
        lf.close()
    g = {}
    for line in open(tf.name):
        if ":" in line:
            k, v = line.split(":", 1)  # (the 'Elapsed (h:mm:ss ...)' line is not used)
            g[k.strip()] = v.strip()
    os.unlink(tf.name)
    if rc != 0:
        raise RuntimeError(f"command failed (rc={rc}): {shlex.join(cmd)}" + (f"; log {log}" if log else ""))
    return dict(wall_s=round(wall, 3), user_s=float(g.get("User time (seconds)", "nan")),
                sys_s=float(g.get("System time (seconds)", "nan")),
                cpu_percent=float(g.get("Percent of CPU this job got", "nan%").rstrip("%") or "nan"),
                max_rss_mb=round(int(g.get("Maximum resident set size (kbytes)", "0")) / 1024, 1),
                tree_rss_peak_mb=round(st["rss"], 1), gpu_used=bool(st["gpu"]),
                gpu_mem_peak_mb=round(st["gmem"], 1), gpu_pid_in_tree=bool(st["gpu_pids"]),
                gpu_mem_tree_peak_mb=round(st["gmem_tree"], 1), gpu_foreign_pids=sorted(st["foreign"] - st["gpu_pids"]),
                gpu_tree_pids=sorted(st["gpu_pids"]),
                other_cpu_cores_mean=round(statistics.mean(st["other"]), 2) if st["other"] else None,
                other_cpu_cores_max=round(max(st["other"]), 2) if st["other"] else None)


def run_gpu_tool(r):
    """Did the tool itself use the GPU in this timed run? (gpu_pid_in_tree; gpu_used if the field is missing)"""
    return bool(r.get("gpu_pid_in_tree", r.get("gpu_used")))


def run_not_idle(r):
    """-> list of reasons this timed run was not on an idle machine ([] = idle), from the recorded fields only."""
    why = []
    ib = r.get("idle_before") or {}
    if ib.get("idle") is False:
        why.append(f"not idle at start (CPU {ib.get('cpu_busy_frac', 0) * 100:.0f} % busy, "
                   f"{ib.get('gpu_apps', 0)} CUDA process(es); waited {ib.get('waited_s')} s)")
    if r.get("gpu_foreign_pids") or (r.get("gpu_used") and r.get("gpu_pid_in_tree") is False):
        why.append("other CUDA process(es) during the run")
    oc = r.get("other_cpu_cores_mean")
    if oc is not None and oc >= OTHER_CPU_FLAG:
        why.append(f"other CPU load during the run (mean {oc:.1f} busy cores, max {r.get('other_cpu_cores_max')})")
    return why


def summarize(runs):
    """[timed() dicts] -> the run summary stored in the calls metadata (median wall over the reps)."""
    w = [r["wall_s"] for r in runs]
    return dict(seconds=round(statistics.median(w), 2), seconds_reps=w, n_reps=len(runs),
                rss_mb=max(r["max_rss_mb"] for r in runs), tree_rss_peak_mb=max(r["tree_rss_peak_mb"] for r in runs),
                gpu=any(run_gpu_tool(r) for r in runs), gpu_any_process=any(r["gpu_used"] for r in runs),
                gpu_mem_peak_mb=max(r["gpu_mem_peak_mb"] for r in runs),
                not_idle_reps={i + 1: w for i, r in enumerate(runs) if (w := run_not_idle(r))},
                cpu_percent_median=statistics.median(r["cpu_percent"] for r in runs),
                user_s_median=statistics.median(r["user_s"] for r in runs),
                sys_s_median=statistics.median(r["sys_s"] for r in runs))


if __name__ == "__main__":  # quick self-test: python code/cami/timing.py
    print(json.dumps(dict(machine=machine(), idle=wait_idle()), indent=1))
    print(json.dumps(timed(["sleep", "1"]), indent=1))
