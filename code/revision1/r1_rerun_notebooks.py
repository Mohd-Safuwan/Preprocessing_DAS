from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("notebooks", nargs="+", help="two-digit prefixes, in run order")
    ap.add_argument("--kernel", default="python3")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    if os.path.basename(root) != "Results_rev1" or not os.path.isdir(root):
        raise SystemExit("refusing: --root must be an existing Results_rev1 folder")
    os.environ["DAS_BENCH_RESULTS"] = root
    os.environ["DAS_BENCH_HOME"] = EXPERIMENT
    os.environ.pop("DAS_BENCH_SMOKE", None)

    probe = subprocess.run([sys.executable, "-c",
                            "import das_bench as db, os; print(os.path.abspath(db.config.RESULTS_ROOT))"],
                           cwd=EXPERIMENT, capture_output=True, text=True)
    resolved = probe.stdout.strip().splitlines()[-1] if probe.stdout.strip() else probe.stderr
    if os.path.normcase(resolved) != os.path.normcase(root):
        raise SystemExit("das_bench resolves the results root to %r, not %r" % (resolved, root))

    out_dir = os.path.join(root, "notebooks")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(root, "_rerun", "notebook_log.txt")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def log(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S  ") + msg
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    paths = []
    for p in args.notebooks:
        hits = [h for h in sorted(glob.glob(os.path.join(EXPERIMENT, p + "_*.ipynb")))
                if "(" not in os.path.basename(h)]
        if len(hits) != 1:
            raise SystemExit("notebook prefix %s matches %s" % (p, hits))
        paths.append(hits[0])

    log("results root %s; notebooks %s" % (root, " ".join(args.notebooks)))
    t_all = time.perf_counter()
    for path in paths:
        name = os.path.basename(path)
        nb = nbformat.read(path, as_version=4)
        t0 = time.perf_counter()
        log("START %s (%d cells)" % (name, len(nb.cells)))

        def on_cell_executed(cell, cell_index, execute_reply, t0=t0):
            if cell.get("cell_type") != "code":
                return
            text = "".join(o.get("text", "") for o in cell.get("outputs", [])
                           if o.get("output_type") == "stream").strip().splitlines()
            tail = " | ".join(s.strip() for s in text[-2:])[:200]
            log("   cell %d done (%.1f min)%s" % (cell_index, (time.perf_counter() - t0) / 60,
                                                ": " + tail if tail else ""))

        client = NotebookClient(nb, timeout=None, kernel_name=args.kernel,
                                resources={"metadata": {"path": EXPERIMENT}},
                                on_cell_executed=on_cell_executed)
        ok = True
        try:
            client.execute()
        except CellExecutionError as exc:
            ok = False
            lines = [s for s in str(exc).strip().splitlines() if s.strip()]
            log("FAILED %s: %s" % (name, " / ".join(lines[-8:])[:2000]))
        finally:
            out = os.path.join(out_dir, name)
            k = 2
            while os.path.exists(out):
                out = os.path.join(out_dir, "%s__run%d.ipynb" % (name[:-6], k))
                k += 1
            nbformat.write(nb, out)
        if not ok:
            log("stopped; the executed copy with the error is %s" % out)
            sys.exit(1)
        log("DONE %s in %.1f min -> %s" % (name, (time.perf_counter() - t0) / 60,
                                          os.path.relpath(out, root)))
    log("ALL DONE in %.1f min" % ((time.perf_counter() - t_all) / 60))


if __name__ == "__main__":
    main()
