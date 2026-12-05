"""Cross-platform replacement for run_all.sh (works on Windows, macOS, Linux).

Usage:  python run_all.py            # run the whole pipeline
        python run_all.py --from 7   # resume from step number 7 after a failure
Stops at the first failing step and tells you which one.
"""
import subprocess
import sys
import time

STEPS = [
    "generate_multilabel_dataset.py",
    "extract_multilabel_features.py",
    "train_multilabel.py",
    "evaluate_multilabel.py",
    "analyze_multilabel_diagnostics.py",
    "generate_bonus_charts.py",
    "run_phase2_robustness.py",        # writes phase2_cv_oof_predictions.csv, LCO, sweeps
    "run_masking_b10000.py",           # needs phase2_cv_oof_predictions.csv
    "run_stage_restricted_lco.py",
    "run_stage_addback_lco.py",        # no argument = all four held-out combinations
    "run_stage_addback_analysis.py",
    "run_stage_restricted_cv_ci.py",
    "run_intensity_sweep_models.py",   # needs multilabel_models.joblib
    "plot_phase2_robustness.py",
    "generate_readme.py",
]


def main():
    start = 1
    if "--from" in sys.argv:
        start = int(sys.argv[sys.argv.index("--from") + 1])
    t_all = time.time()
    for i, script in enumerate(STEPS, 1):
        if i < start:
            continue
        print(f"\n===== STEP {i}/{len(STEPS)}: {script} =====", flush=True)
        t = time.time()
        rc = subprocess.run([sys.executable, "-u", script]).returncode
        if rc != 0:
            print(f"\nFAILED at step {i} ({script}), exit code {rc}.")
            print(f"Fix the error, then resume with:  python run_all.py --from {i}")
            sys.exit(rc)
        print(f"----- step {i} done in {time.time() - t:.0f}s", flush=True)
    print(f"\nFull pipeline, ablations, figures and README regenerated in {(time.time() - t_all) / 60:.1f} min.")


if __name__ == "__main__":
    main()