"""High-level prediction service.

Использует:
- закэшированные joblib-модели (если есть) — быстрый путь без переобучения,
- subprocess только когда явно нужен refresh (новая загрузка цен / пересчёт фич).
"""

import os
import subprocess
import sys
import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

from core.risk.risk_manager import RiskManager

ARTIFACTS_DIR = ROOT / "artifacts"
PREDICTIONS_FILE = ARTIFACTS_DIR / "predictions_latest.csv"

risk_manager = RiskManager()

NAME_MAP = {
    "AAPL": "Apple Inc.",
    "TSLA": "Tesla Inc.",
    "MSFT": "Microsoft Corp.",
    "GLD": "SPDR Gold Trust",
    "^GSPC": "S&P 500",
    "^IXIC": "Nasdaq Composite",
    "^DJI": "Dow Jones Industrial Average",
    "^RUT": "Russell 2000",
}

# Поддерживаемые горизонты прогноза (дней вперёд)
SUPPORTED_HORIZONS = [5, 10, 20]

# Calibrated probabilities are shown within [P_FLOOR, P_CAP]. A PAV block that holds
# only a few calibration days can reach exactly 0 or 1, which overstates the certainty
# of the forecast. Every decision threshold of the risk module (0.55, 0.58, 0.60 and
# 0.65) lies inside these bounds, so no recommendation or position size changes.
P_FLOOR, P_CAP = 0.05, 0.95


def bounded_probability(p: float) -> tuple[float, str, bool]:
    """Probability shown to the user, its label and whether it was bounded."""
    p = float(p)
    if p >= P_CAP:
        return P_CAP, f"≥ {P_CAP:.0%}", True
    if p <= P_FLOOR:
        return P_FLOOR, f"≤ {P_FLOOR:.0%}", True
    return p, f"{p:.1%}", False


def _run(cmd: list[str], extra_env: dict | None = None):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def _refresh_prices_and_features():
    _run([sys.executable, "-m", "jobs.ingest_prices"])
    _run([sys.executable, "-m", "jobs.build_features"])


def _predictions_file(horizon: int) -> Path:
    """Отдельный файл прогнозов на каждый горизонт."""
    return ARTIFACTS_DIR / f"predictions_latest_k{horizon}.csv"


def _run_inference(symbol: str | None = None, horizon: int = 5):
    extra_env = {
        "ACTION": "infer",
        "HORIZON_DAYS": str(horizon),
        "PRED_OUT": str(_predictions_file(horizon)),
    }
    if symbol:
        extra_env["ONLY_SYMBOL"] = symbol
    _run([sys.executable, "-m", "jobs.train_baseline"], extra_env)


def shap_file_for(symbol: str, horizon: int) -> Path | None:
    """SHAP file of the direction model of this horizon; the file without a horizon
    in its name (written by older runs, always the 5-day model now) is used for k = 5 only."""
    for f in (ARTIFACTS_DIR / f"shap_{symbol}_direction_k{horizon}.json",
              ARTIFACTS_DIR / f"shap_{symbol}_direction.json" if horizon == 5 else None):
        if f is not None and f.exists():
            return f
    return None


def get_prediction(symbol: str, horizon: int = 5, refresh: bool = False) -> dict:
    """Возвращает прогноз по символу на заданный горизонт (5, 10 или 20 дней).

    horizon       → горизонт прогноза в торговых днях (по умолчанию 5).
    refresh=True  → обновить цены, пересчитать фичи, заново посчитать инференс.
    refresh=False → попытаться вернуть последнее сохранённое для этого горизонта;
                    если нет строки для символа — запустить инференс на лету.
    """
    symbol = symbol.strip().upper()
    if horizon not in SUPPORTED_HORIZONS:
        raise ValueError(f"Горизонт {horizon} не поддерживается. Доступны: {SUPPORTED_HORIZONS}")

    pred_file = _predictions_file(horizon)

    if refresh:
        _refresh_prices_and_features()
        _run_inference(symbol, horizon)
    elif not pred_file.exists():
        _run_inference(symbol, horizon)

    df = pd.read_csv(pred_file)
    matched = df[df["symbol"] == symbol]
    if matched.empty:
        # Не было прогноза для этого символа на этом горизонте — считаем
        _run_inference(symbol, horizon)
        df = pd.read_csv(pred_file)
        matched = df[df["symbol"] == symbol]
        if matched.empty:
            raise RuntimeError(f"Нет прогноза для {symbol} (горизонт {horizon}) даже после инференса")

    row = matched.iloc[-1].to_dict()

    p_shown, p_label, p_bounded = bounded_probability(row["p_up"])
    pred = {
        "symbol": symbol,
        "name_ru": NAME_MAP.get(symbol, symbol),
        "horizon_days": horizon,
        "asof_date": row["asof_date"],
        "p_up": round(p_shown, 4),                       # used by the risk module
        "p_up_calibrated": round(float(row["p_up"]), 4),  # PAV output before bounding
        "p_up_label": p_label,
        "p_up_bounded": p_bounded,
        "vol_pred": round(float(row["vol_pred"]), 4),
    }
    pred = risk_manager.add_to_prediction(pred)

    # === SHAP ===
    shap_file = shap_file_for(symbol, horizon)
    if shap_file is not None:
        try:
            with open(shap_file, encoding="utf-8") as f:
                data = json.load(f)
            shap_values = data.get("shap_values", [])
            if isinstance(shap_values, list) and len(shap_values) > 0 and isinstance(shap_values[0], list):
                shap_values = shap_values[0]
            pred["shap_values"] = shap_values
            pred["shap_feature_names"] = data.get("feature_names", [])
            pred["shap_base_value"] = data.get("base_value", 0.0)
            top = sorted(zip(pred["shap_feature_names"], shap_values), key=lambda x: abs(x[1]), reverse=True)[:8]
            pred["shap_top_factors_ru"] = [f"{name} ({val:+.4f})" for name, val in top]
        except Exception as e:
            pred["shap_top_factors_ru"] = [f"Ошибка SHAP: {e}"]
    else:
        pred["shap_top_factors_ru"] = ["SHAP пока не посчитан"]

    return pred
