#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Du doan diem cuoi ky tu diem giua ky bang hoi quy tuyen tinh 1 bien.

Dataset mac dinh: TRAIN2.xlsx voi hai cot:
    - midterm: diem giua ky, bien dau vao x
    - final: diem cuoi ky, nhan thuc te y

Chay vi du:
    python du_doan_diem_cuoi_ky.py --excel TRAIN2.xlsx --predict 8.0

Thu vien can co:
    pip install pandas openpyxl numpy matplotlib
"""

# Cach cai dat nhanh thu vien (chay 1 lan trong terminal):
#   python -m pip install pandas openpyxl numpy matplotlib

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def ensure_dependencies() -> None:
    """Ensure required third-party packages are available."""
    required = ["pandas", "openpyxl", "numpy", "matplotlib"]
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if not missing:
        return

    cmd = [sys.executable, "-m", "pip", "install", *missing]
    print(f"Dang cai dat thu vien con thieu: {', '.join(missing)}")
    subprocess.check_call(cmd)


@dataclass
class LinearGradeModel:
    """Mo hinh du doan final = w * midterm + b."""

    w: float
    b: float
    clip_min: float = 0.0
    clip_max: float = 10.0

    def predict(self, midterm: Iterable[float] | float, clip: bool = True) -> np.ndarray:
        x = np.asarray(midterm, dtype=float)
        y_hat = self.w * x + self.b
        if clip:
            y_hat = np.clip(y_hat, self.clip_min, self.clip_max)
        return y_hat


def load_dataset(excel_path: str | Path, sheet_name: str | int = 0) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Doc file Excel va tra ve x=midterm, y=final."""
    excel_path = Path(excel_path)
    if not excel_path.exists():
        raise FileNotFoundError(f"Khong tim thay file: {excel_path}")

    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = {"midterm", "final"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            "Dataset can co hai cot 'midterm' va 'final'. "
            f"Dang thieu: {sorted(missing)}. Cac cot hien co: {list(df.columns)}"
        )

    df = df[["midterm", "final"]].copy()
    df["midterm"] = pd.to_numeric(df["midterm"], errors="coerce")
    df["final"] = pd.to_numeric(df["final"], errors="coerce")
    df = df.dropna().reset_index(drop=True)

    if len(df) < 2:
        raise ValueError("Can toi thieu 2 dong du lieu hop le de huan luyen mo hinh.")

    x = df["midterm"].to_numpy(dtype=float)
    y = df["final"].to_numpy(dtype=float)
    return x, y, df


def fit_gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.01,
    epochs: int = 10_000,
    verbose_every: int = 0,
) -> Tuple[LinearGradeModel, Dict[str, list]]:
    """
    Huan luyen w, b bang Gradient Descent tren ham loss MSE:
        L = (1/N) * sum((w*x_i + b - y_i)^2)
    Dao ham:
        dL/dw = (2/N) * sum((y_hat_i - y_i) * x_i)
        dL/db = (2/N) * sum(y_hat_i - y_i)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)

    w = 0.0
    b = 0.0
    history = {"epoch": [], "loss": [], "w": [], "b": []}

    for epoch in range(1, epochs + 1):
        y_hat = w * x + b
        error = y_hat - y
        loss = float(np.mean(error**2))

        grad_w = float((2.0 / n) * np.sum(error * x))
        grad_b = float((2.0 / n) * np.sum(error))

        w -= learning_rate * grad_w
        b -= learning_rate * grad_b

        if verbose_every and (epoch == 1 or epoch % verbose_every == 0 or epoch == epochs):
            history["epoch"].append(epoch)
            history["loss"].append(loss)
            history["w"].append(float(w))
            history["b"].append(float(b))
            print(f"Epoch {epoch:6d} | loss={loss:.10f} | w={w:.6f} | b={b:.6f}")

    return LinearGradeModel(w=float(w), b=float(b)), history


def fit_closed_form(x: np.ndarray, y: np.ndarray) -> LinearGradeModel:
    """Nghiem binh phuong toi thieu dung de doi chieu ket qua Gradient Descent."""
    design = np.column_stack([x, np.ones_like(x)])
    w, b = np.linalg.lstsq(design, y, rcond=None)[0]
    return LinearGradeModel(w=float(w), b=float(b))


def evaluate(model: LinearGradeModel, x: np.ndarray, y: np.ndarray, clip: bool = False) -> Dict[str, float]:
    y_hat = model.predict(x, clip=clip)
    error = y_hat - y
    mse = float(np.mean(error**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(error)))
    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


def save_regression_plot(model: LinearGradeModel, x: np.ndarray, y: np.ndarray, output_path: str | Path) -> None:
    output_path = Path(output_path)
    xs = np.linspace(float(np.min(x)), float(np.max(x)), 200)
    ys = model.predict(xs, clip=False)

    plt.figure(figsize=(8, 5))
    plt.scatter(x, y, s=18, alpha=0.75, label="Du lieu thuc te")
    plt.plot(xs, ys, linewidth=2, label=r"Duong du bao $\hat{y}=wx+b$")
    plt.xlabel("Diem giua ky - midterm")
    plt.ylabel("Diem cuoi ky - final")
    plt.title("Hoi quy tuyen tinh du doan diem cuoi ky")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Du doan diem cuoi ky tu diem giua ky bang hoi quy tuyen tinh.")
    parser.add_argument("--excel", default="TRAIN2.xlsx", help="Duong dan file Excel dataset.")
    parser.add_argument("--sheet", default=0, help="Ten sheet hoac chi so sheet. Mac dinh: 0.")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate cho Gradient Descent.")
    parser.add_argument("--epochs", type=int, default=10000, help="So vong lap huan luyen.")
    parser.add_argument("--verbose-every", type=int, default=1000, help="In log moi K epoch; 0 de tat log.")
    parser.add_argument("--predict", type=float, default=None, help="Diem giua ky can du doan diem cuoi ky.")
    parser.add_argument("--outdir", default="outputs", help="Thu muc luu ket qua.")
    args = parser.parse_args()

    ensure_dependencies()

    sheet_arg: str | int = args.sheet
    if isinstance(sheet_arg, str) and sheet_arg.isdigit():
        sheet_arg = int(sheet_arg)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    x, y, df = load_dataset(args.excel, sheet_name=sheet_arg)
    print(f"Da doc {len(df)} mau du lieu tu {args.excel}.")

    model_gd, history = fit_gradient_descent(
        x, y, learning_rate=args.lr, epochs=args.epochs, verbose_every=args.verbose_every
    )
    metrics_gd = evaluate(model_gd, x, y, clip=False)

    # Nghiem dong de kiem tra ket qua toi uu cua bai toan hoi quy tuyen tinh.
    model_closed = fit_closed_form(x, y)
    metrics_closed = evaluate(model_closed, x, y, clip=False)

    result = {
        "dataset": str(Path(args.excel).resolve()),
        "n_samples": int(len(df)),
        "gradient_descent_model": asdict(model_gd),
        "gradient_descent_metrics": metrics_gd,
        "closed_form_model": asdict(model_closed),
        "closed_form_metrics": metrics_closed,
    }

    model_json = outdir / "linear_grade_model.json"
    model_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_path = outdir / "regression_fit.png"
    save_regression_plot(model_gd, x, y, plot_path)

    print("\nMo hinh Gradient Descent:")
    print(f"  final_hat = {model_gd.w:.6f} * midterm + {model_gd.b:.6f}")
    print("  Metrics:")
    for k, v in metrics_gd.items():
        print(f"    {k.upper():>4}: {v:.10f}")

    print("\nNghiem dong Least Squares de doi chieu:")
    print(f"  final_hat = {model_closed.w:.6f} * midterm + {model_closed.b:.6f}")
    for k, v in metrics_closed.items():
        print(f"    {k.upper():>4}: {v:.10f}")

    if args.predict is not None:
        pred = float(model_gd.predict(args.predict, clip=True))
        pred_raw = float(model_gd.predict(args.predict, clip=False))
        print(f"\nDu doan voi midterm={args.predict:.2f}:")
        print(f"  final_hat_raw  = {pred_raw:.4f}")
        print(f"  final_hat_clip = {pred:.4f}  (gioi han trong [0, 10])")

    print(f"\nDa luu model: {model_json}")
    print(f"Da luu hinh hoi quy: {plot_path}")


if __name__ == "__main__":
    main()
