"""Task 08：在年度训练/验证折上运行冻结网格，按实验和年度保留可续跑预测。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import time
import warnings

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Lasso, LinearRegression, Ridge
from threadpoolctl import threadpool_limits
import yaml

from .audit_existing_data import ROOT, fingerprint
from .prepare_temporal_folds import apply_parameters, fit_parameters, window_for_year
from .reconcile_csmar_history import write_csv


CONFIG = ROOT / "configs/model_experiments.yaml"
ESTIMATORS = {"OLS": LinearRegression, "Ridge": Ridge, "Lasso": Lasso, "Huber": HuberRegressor,
              "PLS": PLSRegression, "RF": RandomForestRegressor, "GBRT": GradientBoostingRegressor}


def combinations_for(grid):
    # 有序网格决定打分完全相同时的选择。树深、叶节点大小、树数优先简单设置。
    return [dict(zip(grid, values)) for values in product(*grid.values())]


def estimator_for(family, config, parameters, seed):
    options = {**config["fixed"], **parameters}
    if family in {"RF", "GBRT", "Lasso"}:
        options["random_state"] = seed
    return ESTIMATORS[family](**options)


def fit_estimator(model, x, y):
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        model.fit(x, y)
    return time.perf_counter() - start, " | ".join(f"{w.category.__name__}: {w.message}" for w in raised)


def select_candidate(family, config, seed, x, y, vx, vy):
    candidates = combinations_for(config["grid"])
    if family == "PLS":
        candidates = [p for p in candidates if p["n_components"] <= x.shape[1]]
    logs = []
    if family == "GBRT":
        # 同种子、同树深和学习率时，200 棵的前 100 棵等同于独立的 100 棵拟合。
        paired = {}
        for parameters in candidates:
            ident = (parameters["max_depth"], parameters["learning_rate"])
            paired.setdefault(ident, set()).add(parameters["n_estimators"])
        scores = {}
        for (depth, rate), sizes in paired.items():
            core = dict(max_depth=depth, learning_rate=rate)
            model = estimator_for(family, config, dict(**core, n_estimators=max(sizes)), seed)
            duration, notes = fit_estimator(model, x, y)
            for stage, prediction in enumerate(model.staged_predict(vx), start=1):
                if stage in sizes:
                    scores[depth, rate, stage] = (float(np.mean((vy - prediction) ** 2)), duration, notes, stage == max(sizes))
        for parameters in candidates:
            mse, seconds, notes, counted = scores[parameters["max_depth"], parameters["learning_rate"], parameters["n_estimators"]]
            logs.append(dict(params=parameters, validation_mse=mse, seconds=seconds if counted else 0., warning=notes,
                             stage_reuses_fit=not counted))
    else:
        for parameters in candidates:
            model = estimator_for(family, config, parameters, seed)
            seconds, notes = fit_estimator(model, x, y)
            prediction = np.asarray(model.predict(vx)).ravel()
            logs.append(dict(params=parameters, validation_mse=float(np.mean((vy - prediction) ** 2)), seconds=seconds,
                             warning=notes, stage_reuses_fit=False))
    if not logs or not np.isfinite([row["validation_mse"] for row in logs]).all():
        raise ValueError("验证 MSE 无效或网格无可拟合候选")
    winner = min(range(len(logs)), key=lambda k: logs[k]["validation_mse"])
    for j, row in enumerate(logs):
        row["candidate_order"] = j + 1
        row["selected"] = j == winner
    return logs[winner]["params"], logs


def atomic_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def git_version():
    git = ["git", "--no-optional-locks"]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output([*git, "status", "--short"], cwd=ROOT, text=True).strip())
    return f"{commit}{'+dirty' if dirty else ''}"


def load_state(panel_path, prep, config, run_info):
    global FRAME, PREP, CFG, RUN, LIMIT
    LIMIT = threadpool_limits(limits=1)
    FRAME = pd.read_parquet(panel_path)
    PREP, CFG, RUN = prep, config, run_info


def experiment_year(family, feature_set, year, directory, smoke):
    job_id = f"{year}_{family}_{feature_set}"
    done = directory / f"{job_id}.json"
    predictions = directory / f"{job_id}.parquet"
    if done.exists():
        record = json.loads(done.read_text(encoding="utf-8"))
        if record["status"] == "ok" and record["run_info"] == RUN and predictions.exists():
            return record
    start = time.perf_counter()
    result = dict(job=job_id, family=family, feature_set=feature_set, test_year=year, run_info=RUN, status="failed")
    try:
        masks, val_at, test_at = window_for_year(FRAME, year)
        fields = PREP["feature_sets"][feature_set]
        settings = CFG["models"][family]
        seed = CFG["random_seed"]
        do_scale = family in PREP["scaled_models"]
        blocks = {key: FRAME.loc[masks[key]] for key in ("fit_validation", "score_validation", "refit_oos", "test")}
        fitted = PREP["folds"][str(year)]
        if smoke:
            blocks = {k: block.sample(n=min(len(block), 950), random_state=seed) for k, block in blocks.items()}
            fitted = {k: fit_parameters(blocks[k], fields) for k in ("fit_validation", "refit_oos")}
        learn, validate, refit, test = (blocks[k] for k in ("fit_validation", "score_validation", "refit_oos", "test"))
        train_x = apply_parameters(learn, fields, fitted["fit_validation"], do_scale)
        validate_x = apply_parameters(validate, fields, fitted["fit_validation"], do_scale)
        selected, logs = select_candidate(family, settings, seed, train_x, learn.excess_return.to_numpy(),
                                          validate_x, validate.excess_return.to_numpy())
        final = estimator_for(family, settings, selected, seed)
        refit_x = apply_parameters(refit, fields, fitted["refit_oos"], do_scale)
        refit_seconds, note = fit_estimator(final, refit_x, refit.excess_return.to_numpy())
        test_x = apply_parameters(test, fields, fitted["refit_oos"], do_scale)
        values = np.asarray(final.predict(test_x)).ravel()
        if not np.isfinite(values).all():
            raise ValueError("测试预测包含非有限值")
        columns = ["asset", "prediction_month", "label_month", "signal_date", "label_end_date", "label_available", "label_missing_reason", "excess_return"]
        forecast = test[columns].rename(columns={"excess_return": "y_true"}).copy()
        forecast["y_pred"] = values
        forecast["model_id"] = family
        forecast["feature_set"] = feature_set
        forecast["fold_year"] = year
        forecast["train_start"] = refit.label_month.min()
        forecast["train_end"] = refit.label_month.max()
        forecast["validation_window"] = f"{year - 3}-01..{year - 1}-12"
        forecast["selected_params"] = json.dumps(selected, sort_keys=True)
        forecast["random_seed"] = seed
        forecast["data_version"] = PREP["version"]
        forecast["code_version"] = RUN["code_version"]
        part = predictions.with_suffix(".tmp")
        forecast.to_parquet(part, index=False)
        part.replace(predictions)
        result.update(status="ok", selected=selected, logged_candidates=logs, refit_seconds=refit_seconds, refit_warning=note,
                      training_rows=len(learn), validation_rows=len(validate), refit_rows=len(refit), prediction_rows=len(test),
                      available_labels=int(forecast.label_available.sum()), fit_cutoff=str(val_at.date()), oos_cutoff=str(test_at.date()),
                      minimum_label_month=test.label_month.min(), maximum_label_month=test.label_month.max(),
                      validation_scored_end=validate.label_month.max(), chosen_validation_mse=next(r["validation_mse"] for r in logs if r["selected"]))
    except (ValueError, FloatingPointError, MemoryError, RuntimeError) as exc:
        result.update(error_type=type(exc).__name__, error=str(exc))
    result["seconds"] = time.perf_counter() - start
    atomic_json(done, result)
    return result


def publish(results, directory, dest, requests):
    logs, summaries, parts = [], [], []
    for result in sorted(results, key=lambda x: (x["family"], x["feature_set"], x["test_year"])):
        summary = {k: v for k, v in result.items() if k not in {"logged_candidates", "run_info"}}
        summaries.append(summary)
        for candidate in result.get("logged_candidates", []):
            logs.append({"job": result["job"], **candidate})
        if result["status"] == "ok":
            parts.append(directory / f"{result['job']}.parquet")
    write_csv(summaries, dest / "models/fold_runs.csv")
    write_csv(logs, dest / "models/training_log.csv")
    table = pd.DataFrame(summaries)
    experiments = []
    for (family, feature_set), block in table.groupby(["family", "feature_set"], sort=False):
        experiments.append(dict(model_id=family, feature_set=feature_set, folds=len(block), successful_folds=int(block.status.eq("ok").sum()),
                                status="ok" if block.status.eq("ok").all() else "failed", seconds=block.seconds.sum()))
    write_csv(experiments, dest / "models/experiment_manifest.csv")
    if len(parts) != len(requests):
        raise SystemExit("有未成功的正式实验折。详见 fold_runs.csv，未发布完整 OOS 文件。")
    y = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
    keys = ["model_id", "feature_set", "asset", "label_month"]
    if y.duplicated(keys).any() or y.groupby(["model_id", "feature_set"]).size().nunique() != 1:
        raise ValueError("实验预测有重复或股票月份数量不一致")
    y.to_parquet(dest / "predictions/oos_predictions.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    start = time.perf_counter()
    base = ROOT / "outputs"
    dest = base / "task08_smoke" if args.smoke else base
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    prep = json.loads((base / "splits/preprocessing_manifest.json").read_text(encoding="utf-8"))
    inputs = base / "splits/ranked_panel.parquet"
    f1, f2, f3 = [config["feature_sets"][key] for key in ["F1", "F2_extra", "F3_extra"]]
    registered = dict(F1=f1, F2=f1 + f2, F3=f1 + f2 + f3)
    if registered != prep["feature_sets"] or fingerprint(inputs)[2] != prep["ranked_sha256"]:
        raise ValueError("实验特征组或输入指纹与 Task 07 不同")
    run = dict(code_version=git_version(), script_sha256=fingerprint(Path(__file__))[2], config_sha256=fingerprint(CONFIG)[2],
               preprocessing_sha256=fingerprint(base / "splits/preprocessing_manifest.json")[2],
               data_version=prep["version"], panel_sha256=prep["ranked_sha256"], cpu_count=os.cpu_count(),
               sklearn=sklearn_version, pandas=pd.__version__, numpy=np.__version__, smoke=args.smoke,
               openmp_threads_per_worker=1)
    for name in ["models", "predictions"]:
        (dest / name).mkdir(parents=True, exist_ok=True)
    directory = dest / "models/checkpoints"
    directory.mkdir(exist_ok=True)
    years = [2012] if args.smoke else list(map(int, prep["folds"]))
    requests = [(family, feature_set, year) for year in years for family, settings in config["models"].items()
                for feature_set in settings["feature_sets"]]
    atomic_json(dest / "models/run_metadata.json", dict(**run, workers=args.workers, requested_jobs=len(requests)))
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=load_state, initargs=(inputs, prep, config, run)) as executor:
        futures = [executor.submit(experiment_year, *req, directory, args.smoke) for req in requests]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"{len(results)}/{len(requests)} {result['job']} {result['status']} {result['seconds']:.2f}s", flush=True)
    publish(results, directory, dest, requests)
    atomic_json(dest / "models/run_metadata.json", dict(**run, workers=args.workers, requested_jobs=len(requests), wall_seconds=time.perf_counter() - start))


if __name__ == "__main__":
    main()
