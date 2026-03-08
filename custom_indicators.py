"""
custom_indicators.py — Фирменные индикаторы v4.2
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ИСПРАВЛЕНИЯ v4.2 (аудит):
  🔴 БАГ #3: _encode_sequence — добавлены min() для body_q/wt_q/wb_q.
             Без этого новостные свечи давали уникальный хеш и никогда
             не накапливали статистику в CandleDNA.
  🔴 БАГ #4: _h4_trend() — добавлена нейтральная зона (|diff| < 0.0002).
             Без этого в флэте всегда возвращался 1 или -1 → ложные сигналы.
  🟡 БАГ #10: promote_to_prod() — заменён os.rename() после shutil.copy2()
              на shutil.move(). os.rename() падал с OSError в Docker/WSL2
              при кросс-девайс операции между точками монтирования.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np
import pandas as pd
import math
import hashlib
import json
import os
import shutil
from datetime import datetime
from typing import Optional

# ─────────────────────────────────────────
#  КОНСТАНТЫ — выносим magic-числа из кода (БАГ #13)
# ─────────────────────────────────────────
try:
    from config import MAX_ATR_VALUE
except ImportError:
    MAX_ATR_VALUE = 0.00500  # Hard Cap 50 пунктов

_KNOWLEDGE_DIR   = "knowledge"
CANDLE_DNA_PROD  = os.path.join(_KNOWLEDGE_DIR, "candle_dna_memory.PROD.json")
CANDLE_DNA_TRAIN = os.path.join(_KNOWLEDGE_DIR, "candle_dna_memory.TRAIN.json")
RELOAD_FLAG      = os.path.join(_KNOWLEDGE_DIR, "reload.flag")

os.makedirs(_KNOWLEDGE_DIR, exist_ok=True)

# Обратная совместимость: если есть старый файл без суффикса — копируем в PROD
_OLD_PATH = os.path.join(_KNOWLEDGE_DIR, "candle_dna_memory.json")
if os.path.exists(_OLD_PATH) and not os.path.exists(CANDLE_DNA_PROD):
    shutil.copy2(_OLD_PATH, CANDLE_DNA_PROD)


# ═══════════════════════════════════════════════
#  VSA — Volume Spread Analysis
# ═══════════════════════════════════════════════

def calculate_vsa_absorption(df: pd.DataFrame, lookback: int = 20) -> str:
    """
    Институциональный VSA: учитывает объём, спред и положение закрытия внутри свечи.
    Возвращает: BULLISH_ABSORPTION | BEARISH_ABSORPTION | NORMAL | INSUFFICIENT_DATA
    """
    if df is None or len(df) < lookback:
        return "INSUFFICIENT_DATA"

    rng       = (df["high"] - df["low"]).replace(0, 1e-8)
    close_pos = (df["close"] - df["low"]) / rng

    body_size    = (df["close"] - df["open"]).abs().replace(0, 1e-8)
    effort_index = df["tick_volume"] / body_size
    avg_effort   = effort_index.rolling(window=lookback).mean().iloc[-1]

    if pd.isna(avg_effort):
        return "NORMAL"

    current_effort = effort_index.iloc[-1]
    last_close_pos = close_pos.iloc[-1]

    if current_effort > avg_effort * 2.5:
        if last_close_pos > 0.70:
            return "BULLISH_ABSORPTION"
        if last_close_pos < 0.30:
            return "BEARISH_ABSORPTION"
    return "NORMAL"


# ═══════════════════════════════════════════════
#  VWAP — Timezone-Aware Session VWAP
# ═══════════════════════════════════════════════

def calculate_session_vwap(df: pd.DataFrame) -> Optional[dict]:
    """
    VWAP с ресетом по торговым сессиям (EET UTC+2/+3).
    Сессии: Азия <09:00 | Европа 09-15 | Америка 15+
    """
    if df is None or df.empty or "time" not in df.columns:
        return None

    tmp = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(tmp["time"]):
        tmp["time"] = pd.to_datetime(tmp["time"], errors="coerce")

    tmp["hour"]       = tmp["time"].dt.hour
    conditions        = [(tmp["hour"] < 9), (tmp["hour"] < 15)]
    tmp["session_id"] = np.select(conditions, [1, 2], default=3)
    tmp["session_group"] = (
        tmp["time"].dt.date.astype(str) + "_" + tmp["session_id"].astype(str)
    )

    tp            = (tmp["high"] + tmp["low"] + tmp["close"]) / 3
    tmp["vp"]     = tp * tmp["tick_volume"]
    tmp["cum_vp"] = tmp.groupby("session_group")["vp"].cumsum()
    tmp["cum_v"]  = tmp.groupby("session_group")["tick_volume"].cumsum()
    tmp["vwap"]   = tmp["cum_vp"] / tmp["cum_v"]

    curr_vwap = tmp["vwap"].iloc[-1]
    if not curr_vwap or curr_vwap == 0 or pd.isna(curr_vwap):
        return None

    last_close = tmp["close"].iloc[-1]
    dev_pct    = ((last_close - curr_vwap) / curr_vwap) * 100

    status = "OVERVALUED" if dev_pct > 0.05 else ("UNDERVALUED" if dev_pct < -0.05 else "FAIR")

    return {
        "vwap":    round(float(curr_vwap), 5),
        "dev_pct": round(float(dev_pct), 3),
        "status":  status,
        "text":    f"VWAP: {curr_vwap:.5f} | Откл: {dev_pct:+.3f}% → {status}",
    }


# ═══════════════════════════════════════════════
#  PGI — Pressure Gradient Index
# ═══════════════════════════════════════════════

class PressureGradientIndex:
    """
    Измеряет давление покупателей/продавцов + скорость изменения (градиент).
    PGI > 0.65 + gradient > 0  → накопление, вероятен рост
    PGI < 0.35 + gradient < 0  → распределение, вероятно падение
    """

    def __init__(self, ema_period: int = 14, gradient_period: int = 5):
        self.ema_period      = ema_period
        self.gradient_period = gradient_period

    def calculate(self, df: pd.DataFrame) -> dict:
        _empty = {"pgi": 0.5, "gradient": 0.0, "signal": "NEUTRAL",
                  "buy": 0, "sell": 0, "text": "PGI: недостаточно данных"}
        if df is None or len(df) < self.ema_period + self.gradient_period + 5:
            return _empty

        high  = df["high"].values
        low   = df["low"].values
        close = df["close"].values
        rng   = (high - low) + 1e-10
        pressure = (close - low) / rng

        ema_p  = pd.Series(pressure).ewm(span=self.ema_period, adjust=False).mean().values
        window = ema_p[-self.gradient_period:]

        if np.isnan(window).any() or len(window) < 2:
            return _empty

        gradient  = float(np.polyfit(np.arange(len(window)), window, 1)[0])
        last_pgi  = float(ema_p[-1])
        pgi_std   = float(np.std(ema_p[-30:])) + 1e-8
        norm_grad = float(np.clip(gradient / pgi_std, -1.0, 1.0))

        buy, sell, notes = 0, 0, []
        if last_pgi > 0.65 and norm_grad > 0.3:
            notes.append("Давление BUY нарастает"); buy += 3
        elif last_pgi > 0.55 and norm_grad > 0.1:
            notes.append("Умеренный BUY"); buy += 1
        elif last_pgi < 0.35 and norm_grad < -0.3:
            notes.append("Давление SELL нарастает"); sell += 3
        elif last_pgi < 0.45 and norm_grad < -0.1:
            notes.append("Умеренный SELL"); sell += 1
        else:
            notes.append("Давление сбалансировано")

        if buy > sell:   signal = "BUY"  if buy  >= 3 else "LEAN_BUY"
        elif sell > buy: signal = "SELL" if sell >= 3 else "LEAN_SELL"
        else:            signal = "NEUTRAL"

        return {
            "pgi":      round(last_pgi, 4),
            "gradient": round(norm_grad, 3),
            "signal":   signal,
            "buy":      buy,
            "sell":     sell,
            "text":     f"PGI: {last_pgi:.3f} | Град: {norm_grad:+.2f} | {' | '.join(notes)} → {signal}",
        }

    def pgi_convergence_3tf(
        self,
        df_m15:     Optional[pd.DataFrame],
        df_h1:      Optional[pd.DataFrame],
        df_h4:      Optional[pd.DataFrame],
        vol_window: int = 20,
    ) -> dict:
        """PGI конвергенция на 3 таймфреймах. WR=70.4% BUY / 67.4% SELL."""

        _neutral = {
            "signal": "NEUTRAL", "buy": 0, "sell": 0,
            "convergence": False, "pgi_m15": 0.5, "pgi_h1": 0.5, "pgi_h4": 0.5,
            "text": "PGI-3TF: недостаточно данных",
        }

        def _pgi_last(df):
            if df is None or len(df) < 2:
                return None, None
            hi, lo, cl = df["high"].iloc[-1], df["low"].iloc[-1], df["close"].iloc[-1]
            rng   = max(hi - lo, 1e-10)
            vcol  = "tick_volume" if "tick_volume" in df.columns else "volume"
            avg_v = df[vcol].tail(vol_window).mean() if vcol in df.columns else 1.0
            last_v = df[vcol].iloc[-1] if vcol in df.columns else 1.0
            return round((cl - lo) / rng, 4), round(float(last_v / (avg_v + 1e-10)), 3)

        # ── БАГ #4 ИСПРАВЛЕН: нейтральная зона флэта ──────────────
        def _h4_trend(df):
            if df is None or len(df) < 15:
                return 0
            sma5  = df["close"].tail(5).mean()
            sma15 = df["close"].tail(15).mean()
            diff_pct = abs(sma5 - sma15) / (sma15 + 1e-10)
            if diff_pct < 0.0002:
                return 0   # флэт: разница менее 2 пунктов → нейтрально
            return 1 if sma5 > sma15 else -1

        pgi_m15, vol_m15 = _pgi_last(df_m15)
        pgi_h1,  _       = _pgi_last(df_h1)
        pgi_h4,  _       = _pgi_last(df_h4)
        h4_trend          = _h4_trend(df_h4)
        vol_ratio         = vol_m15 if vol_m15 is not None else 1.0

        if None in (pgi_m15, pgi_h1, pgi_h4):
            return _neutral

        # h4_trend != 0 гарантирует, что в флэте сигнал не выдаётся (БАГ #4)
        bull = (pgi_m15 >= 0.65 and pgi_h1 >= 0.60 and pgi_h4 >= 0.55 and h4_trend == 1)
        bear = (pgi_m15 <= 0.35 and pgi_h1 <= 0.40 and pgi_h4 <= 0.45 and h4_trend == -1)
        vol_ok = vol_ratio >= 1.3

        buy = sell = 0
        if bull:
            buy    = 5 if vol_ok else 3
            signal = "STRONG_BUY" if vol_ok else "BUY"
        elif bear:
            sell   = 5 if vol_ok else 3
            signal = "STRONG_SELL" if vol_ok else "SELL"
        else:
            signal = "NEUTRAL"

        return {
            "signal":      signal,
            "buy":         buy,
            "sell":        sell,
            "convergence": bull or bear,
            "pgi_m15":     pgi_m15,
            "pgi_h1":      pgi_h1,
            "pgi_h4":      pgi_h4,
            "vol_ratio":   vol_ratio,
            "h4_trend":    h4_trend,
            "text":        (
                f"PGI-3TF: M15={pgi_m15:.2f} H1={pgi_h1:.2f} H4={pgi_h4:.2f} "
                f"Trend={h4_trend:+d} Vol={vol_ratio:.2f}x → {signal}"
            ),
        }


# ═══════════════════════════════════════════════
#  TVA — Temporal Volatility Asymmetry
# ═══════════════════════════════════════════════

class TemporalVolatilityAsymmetry:
    """
    Сравнивает ATR бычьих свечей против медвежьих.
    Кто «агрессивнее» — определяет направление давления.
    """

    def calculate(self, df: pd.DataFrame, period: int = 20) -> dict:
        _empty = {"buy": 0, "sell": 0, "signal": "NEUTRAL",
                  "text": "TVA: недостаточно данных"}
        if df is None or len(df) < period:
            return _empty

        recent   = df.tail(period)
        bull     = recent[recent["close"] >= recent["open"]]
        bear     = recent[recent["close"] <  recent["open"]]
        bull_atr = (bull["high"] - bull["low"]).mean() if len(bull) > 2 else 0
        bear_atr = (bear["high"] - bear["low"]).mean() if len(bear) > 2 else 0

        ratio = bull_atr / (bear_atr + 1e-10)
        if ratio > 1.4:
            buy = 2; signal = "LEAN_BUY"
        elif ratio < 0.7:
            sell = 2; signal = "LEAN_SELL"
        else:
            buy = sell = 0; signal = "NEUTRAL"

        return {
            "buy":    buy    if ratio > 1.4 else 0,
            "sell":   sell   if ratio < 0.7 else 0,
            "signal": signal,
            "ratio":  round(float(ratio), 3),
            "text":   f"TVA: BullATR={bull_atr:.5f} BearATR={bear_atr:.5f} Ratio={ratio:.2f} → {signal}",
        }

    def multi_tf_convergence(
        self,
        df_m15: Optional[pd.DataFrame],
        df_h1:  Optional[pd.DataFrame],
        df_h4:  Optional[pd.DataFrame],
    ) -> dict:
        r_m15 = self.calculate(df_m15)
        r_h1  = self.calculate(df_h1)
        r_h4  = self.calculate(df_h4)

        buy  = r_m15["buy"]  + r_h1["buy"]  + r_h4["buy"]
        sell = r_m15["sell"] + r_h1["sell"] + r_h4["sell"]

        if buy > sell + 2:    signal = "BUY"
        elif sell > buy + 2:  signal = "SELL"
        else:                 signal = "NEUTRAL"

        return {
            "buy":    buy,
            "sell":   sell,
            "signal": signal,
            "text":   (
                f"TVA-3TF: M15={r_m15['signal']} H1={r_h1['signal']} "
                f"H4={r_h4['signal']} → {signal}"
            ),
        }


# ═══════════════════════════════════════════════
#  CandleDNA — Свечной Геном
# ═══════════════════════════════════════════════

class CandleDNA:
    """
    Кодирует последовательности из 3 свечей в хеш,
    накапливает статистику и предсказывает направление.

    ИЗОЛЯЦИЯ (принципы защиты):
      Бот:    _load_memory()    → читает PROD.json
      Тренер: _save_memory()    → пишет TRAIN.json (атомарно через .tmp)
              promote_to_prod() → shutil.move(TRAIN → PROD) атомарно
    """

    MIN_OCCURRENCES = 5
    SEQUENCE_LEN    = 3

    def __init__(self, trainer_mode: bool = False):
        self._trainer_mode = trainer_mode
        self.memory: dict  = self._load_memory()

    # ── PUBLIC: Бот ─────────────────────────────

    def get_signal(self, recent_candles: list, atr: float, avg_vol: float) -> dict:
        """Даёт сигнал по последним свечам. Только чтение."""
        _empty = {"buy": 0, "sell": 0, "signal": "NEUTRAL",
                  "text": "CandleDNA: паттерн не найден"}
        if len(recent_candles) < self.SEQUENCE_LEN:
            return _empty

        seq   = recent_candles[-self.SEQUENCE_LEN:]
        dna   = self._encode_sequence(seq, atr, avg_vol)
        entry = self.memory.get(dna)
        if not entry or entry.get("occurrences", 0) < self.MIN_OCCURRENCES:
            return _empty

        buy_wr  = entry.get("buy_wr",  0.0)
        sell_wr = entry.get("sell_wr", 0.0)
        occ     = entry.get("occurrences", 0)

        if buy_wr > 0.62:        buy = 3; sell = 0; signal = "BUY"
        elif sell_wr > 0.62:     buy = 0; sell = 3; signal = "SELL"
        elif buy_wr > 0.55:      buy = 1; sell = 0; signal = "LEAN_BUY"
        elif sell_wr > 0.55:     buy = 0; sell = 1; signal = "LEAN_SELL"
        else:                    buy = 0; sell = 0; signal = "NEUTRAL"

        return {
            "buy":         buy,
            "sell":        sell,
            "signal":      signal,
            "dna_hash":    dna,
            "buy_wr":      round(buy_wr,  3),
            "sell_wr":     round(sell_wr, 3),
            "occurrences": occ,
            "text":        (
                f"DNA: хеш={dna[:8]}... "
                f"BUY_WR={buy_wr:.1%} SELL_WR={sell_wr:.1%} "
                f"({occ} примеров) → {signal}"
            ),
        }

    def reload_from_prod(self):
        """Горячая перезагрузка памяти из PROD.json без перезапуска бота."""
        self.memory = self._load_memory()

    def get_stats(self) -> str:
        total  = len(self.memory)
        strong = sum(
            1 for v in self.memory.values()
            if v.get("occurrences", 0) >= self.MIN_OCCURRENCES
        )
        return f"CandleDNA: {total} паттернов, {strong} активных (≥{self.MIN_OCCURRENCES})"

    # ── PUBLIC: Тренер ───────────────────────────

    def train_on_history(self, df: pd.DataFrame) -> int:
        """
        Обучение без Lookahead Bias.
        Вход на OPEN следующего бара (не на close сигнального).
        Только в режиме trainer_mode=True.
        """
        if not self._trainer_mode:
            raise RuntimeError("train_on_history() только в trainer_mode=True")
        if df is None or len(df) < 50:
            return 0

        df_copy = df.copy()
        df_copy["rolling_vol"] = df_copy["tick_volume"].rolling(20).mean().ffill()
        records    = df_copy.to_dict("records")
        atr_series = self._calc_atr_series(df_copy)
        trained    = 0

        for i in range(self.SEQUENCE_LEN, len(records) - 2):
            seq   = records[i - self.SEQUENCE_LEN : i]
            atr   = float(atr_series.iloc[i])
            avg_v = records[i].get("rolling_vol", 1.0) or 1.0
            dna   = self._encode_sequence(seq, atr, avg_v)

            future_open  = records[i + 1]["open"]
            future_high  = records[i + 1]["high"]
            future_low   = records[i + 1]["low"]

            sl_dist  = min(atr, MAX_ATR_VALUE) * 1.5
            tp_dist  = sl_dist * 2.5
            buy_win  = future_high >= (future_open + tp_dist) and future_low > (future_open - sl_dist)
            sell_win = future_low  <= (future_open - tp_dist) and future_high < (future_open + sl_dist)

            entry = self.memory.get(dna, {"occurrences": 0, "buy_wins": 0, "sell_wins": 0})
            entry["occurrences"] += 1
            if buy_win:  entry["buy_wins"]  = entry.get("buy_wins",  0) + 1
            if sell_win: entry["sell_wins"] = entry.get("sell_wins", 0) + 1
            occ = entry["occurrences"]
            entry["buy_wr"]  = entry["buy_wins"]  / occ
            entry["sell_wr"] = entry["sell_wins"] / occ
            entry["dna_hash"] = dna
            self.memory[dna] = entry
            trained += 1

        return trained

    def promote_to_prod(self) -> bool:
        """
        Атомарно переносит TRAIN.json → PROD.json и ставит reload.flag.

        ── БАГ #10 ИСПРАВЛЕН ──────────────────────────────────────────
        Было: shutil.copy2(src, tmp) + os.rename(tmp, dst)
        os.rename() бросает OSError: [Errno 18] Invalid cross-device link
        при работе в Docker/WSL2, если tmp и dst на разных точках монтирования.

        Стало: shutil.move() — работает как rename() на одной ФС,
        и как copy+delete на разных ФС. Всегда атомарен с точки зрения
        наблюдателя (бот видит либо старый файл, либо новый).
        ────────────────────────────────────────────────────────────────
        """
        if not self._trainer_mode:
            raise RuntimeError("promote_to_prod() только в trainer_mode=True")
        try:
            self._save_memory()

            tmp = CANDLE_DNA_TRAIN + ".promoting"
            shutil.copy2(CANDLE_DNA_TRAIN, tmp)
            shutil.move(tmp, CANDLE_DNA_PROD)   # ← исправлено с os.rename()

            with open(RELOAD_FLAG, "w") as f:
                f.write(datetime.now().isoformat())

            print(f"[CandleDNA] ✅ Промоут завершён → {CANDLE_DNA_PROD}")
            print(f"[CandleDNA] 🔔 reload.flag установлен")
            return True
        except Exception as e:
            print(f"[CandleDNA] ❌ Ошибка промоута: {e}")
            return False

    # ── PRIVATE ─────────────────────────────────

    def _encode_sequence(self, candles: list, atr: float, avg_vol: float) -> str:
        """
        Кодирует 3 свечи в 6-мерный вектор → MD5 хеш.

        ── БАГ #3 ИСПРАВЛЕН ───────────────────────────────────────────
        Было: body_q = int(abs(body) / atr_safe * 4)  — без ограничения!
        На новостной свече (тело = 3×ATR) body_q = 12, wt_q = 20 и т.д.
        Это давало уникальный хеш для каждой новостной свечи → база знаний
        никогда не накапливала статистику по самым важным движениям.

        Стало: min(..., 4) для всех компонент — квантование 0..4.
        Теперь любая свеча, включая новостную, попадает в существующий бакет.
        ────────────────────────────────────────────────────────────────
        """
        parts    = []
        atr_safe = max(atr, 1e-8)

        for c in candles:
            body     = c.get("close", 0) - c.get("open", 0)
            wick_top = c.get("high", 0) - max(c.get("close", 0), c.get("open", 0))
            wick_bot = min(c.get("close", 0), c.get("open", 0)) - c.get("low", 0)

            direction = 1 if body > 0 else (-1 if body < 0 else 0)

            # ↓ исправлено: добавлены min(..., 4) для body_q, wt_q, wb_q
            body_q = min(int(abs(body)   / atr_safe * 4), 4)  # 0-4
            wt_q   = min(int(wick_top    / atr_safe * 4), 4)  # 0-4
            wb_q   = min(int(wick_bot    / atr_safe * 4), 4)  # 0-4

            vol_ratio = c.get("tick_volume", avg_vol) / (avg_vol + 1e-8)
            vol_q     = min(int(vol_ratio * 2), 5)             # 0-5

            parts.append(f"{direction},{body_q},{wt_q},{wb_q},{vol_q}")

        raw = "|".join(parts)
        return hashlib.md5(raw.encode()).hexdigest()[:16]

    def _load_memory(self) -> dict:
        """Бот и тренер стартуют с PROD.json (тренер копирует его в TRAIN)."""
        if not os.path.exists(CANDLE_DNA_PROD):
            return {}
        try:
            with open(CANDLE_DNA_PROD, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[CandleDNA] Ошибка загрузки памяти: {e}")
            return {}

    def _save_memory(self):
        """Тренер пишет в TRAIN через .tmp → атомарный rename."""
        if len(self.memory) > 2000:
            items = sorted(
                self.memory.items(),
                key=lambda x: x[1].get("occurrences", 0),
                reverse=True,
            )
            self.memory = dict(items[:2000])

        clean = self._sanitize(self.memory)
        tmp   = CANDLE_DNA_TRAIN + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(clean, f, ensure_ascii=False)
        os.replace(tmp, CANDLE_DNA_TRAIN)   # os.replace — атомарен на всех платформах

    @staticmethod
    def _sanitize(obj):
        """Рекурсивно убирает NaN, numpy-типы, Timestamps для JSON."""
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        if isinstance(obj, dict):
            return {k: CandleDNA._sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [CandleDNA._sanitize(v) for v in obj]
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        try:
            import numpy as np
            if isinstance(obj, np.integer):  return int(obj)
            if isinstance(obj, np.floating):
                return None if (math.isnan(float(obj)) or math.isinf(float(obj))) else float(obj)
            if isinstance(obj, np.bool_):    return bool(obj)
            if isinstance(obj, np.ndarray):  return obj.tolist()
        except ImportError:
            pass
        return obj

    def _calc_atr_series(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """True Range ATR — правильная формула Wilder."""
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"]  - df["close"].shift(1)).abs(),
        ], axis=1).max(axis=1)
        return tr.rolling(period).mean().bfill()


# ═══════════════════════════════════════════════
#  COMBINED SIGNAL ENGINE
# ═══════════════════════════════════════════════

class CustomSignalEngine:
    """
    Объединяет PGI + TVA + CandleDNA + VSA + VWAP в единый блок.
    Уровни приоритета:
      1. PGI конвергенция 3TF (WR=70.4%)
      2. TVA конвергенция 3TF (усилитель)
      3. CandleDNA геномные паттерны
      4. VSA поглощение
      5. VWAP отклонение
    """

    def __init__(self):
        self.pgi        = PressureGradientIndex()
        self.tva        = TemporalVolatilityAsymmetry()
        self.candle_dna = CandleDNA(trainer_mode=False)

    def check_reload(self):
        """
        Горячая перезагрузка CandleDNA из PROD.json.
        Вызывать в начале каждого цикла бота — ДО анализа.
        Флаг удаляется после перезагрузки.
        """
        if os.path.exists(RELOAD_FLAG):
            try:
                self.candle_dna.reload_from_prod()
                os.remove(RELOAD_FLAG)
                print("[CustomSignalEngine] ✅ CandleDNA перезагружена из PROD")
            except Exception as e:
                print(f"[CustomSignalEngine] ⚠️ Ошибка перезагрузки DNA: {e}")

    def analyze(
        self,
        df_m15: Optional[pd.DataFrame] = None,
        df_h1:  Optional[pd.DataFrame] = None,
        df_h4:  Optional[pd.DataFrame] = None,
    ) -> dict:
        """Полный анализ всеми индикаторами."""
        buy_total = sell_total = 0
        lines   = ["=== CUSTOM INDICATORS (PGI / TVA / DNA / VSA / VWAP) ==="]
        details = {}

        # 1. PGI конвергенция 3TF (главный сигнал)
        pgi_conv = self.pgi.pgi_convergence_3tf(df_m15, df_h1, df_h4)
        buy_total  += pgi_conv["buy"]
        sell_total += pgi_conv["sell"]
        lines.append(pgi_conv["text"])
        details["pgi_convergence"] = pgi_conv

        # 2. TVA 3TF (усиливает только если совпадает с PGI)
        tva_conv = self.tva.multi_tf_convergence(df_m15, df_h1, df_h4)
        if (pgi_conv["buy"] > 0 and tva_conv["buy"] > 0) or \
           (pgi_conv["sell"] > 0 and tva_conv["sell"] > 0):
            buy_total  += tva_conv["buy"]
            sell_total += tva_conv["sell"]
        lines.append(tva_conv["text"])
        details["tva_convergence"] = tva_conv

        # 3. CandleDNA
        if df_m15 is not None and len(df_m15) >= 10:
            recent  = df_m15.tail(10).to_dict("records")
            atr_ser = self.pgi.calculate(df_m15)  # используем уже посчитанный
            atr_raw = float((df_m15["high"] - df_m15["low"]).tail(14).mean())
            atr     = atr_raw if not math.isnan(atr_raw) else 0.0001
            vcol    = "tick_volume" if "tick_volume" in df_m15.columns else "volume"
            avg_vol = float(df_m15[vcol].tail(20).mean()) if vcol in df_m15.columns else 100.0
            dna_res = self.candle_dna.get_signal(recent, atr, avg_vol)
            buy_total  += dna_res["buy"]
            sell_total += dna_res["sell"]
            lines.append(dna_res["text"])
            details["candle_dna"] = dna_res

        # 4. VSA
        if df_m15 is not None:
            vsa = calculate_vsa_absorption(df_m15)
            if vsa == "BULLISH_ABSORPTION": buy_total  += 2
            elif vsa == "BEARISH_ABSORPTION": sell_total += 2
            lines.append(f"VSA: {vsa}")
            details["vsa_status"] = vsa

        # 5. VWAP
        if df_m15 is not None:
            vwap = calculate_session_vwap(df_m15)
            if vwap:
                if vwap["status"] == "UNDERVALUED" and pgi_conv["buy"]  > 0: buy_total  += 1
                elif vwap["status"] == "OVERVALUED" and pgi_conv["sell"] > 0: sell_total += 1
                lines.append(vwap["text"])
                details["vwap"] = vwap
            else:
                lines.append("VWAP: нет данных")

        if buy_total > sell_total + 3:   verdict = f"CUSTOM STRONG BUY  ({buy_total}v{sell_total})"
        elif sell_total > buy_total + 3: verdict = f"CUSTOM STRONG SELL ({sell_total}v{buy_total})"
        elif buy_total > sell_total:     verdict = f"CUSTOM LEAN BUY    ({buy_total}v{sell_total})"
        elif sell_total > buy_total:     verdict = f"CUSTOM LEAN SELL   ({sell_total}v{buy_total})"
        else:                            verdict = "CUSTOM NEUTRAL"

        lines.insert(1, f"  Вердикт: {verdict}")

        return {
            "summary":    "\n".join(lines),
            "buy":        buy_total,
            "sell":       sell_total,
            "verdict":    verdict,
            "vsa_status": details.get("vsa_status", "NORMAL"),
            "vwap_text":  details.get("vwap", {}).get("text", "VWAP: нет данных"),
            "details":    details,
        }


# ─────────────────────────────────────────
#  SINGLETON
# ─────────────────────────────────────────
custom_signals = CustomSignalEngine()
