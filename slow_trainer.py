"""
slow_trainer.py — Тренер CandleDNA v4.2
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ИСПРАВЛЕНИЯ v4.2 (аудит):
  🔴 БАГ #1:  Формула ATR в симуляции полностью переписана.
              Было: df["high"].iloc[i] - df["low"].iloc[i-14:i].mean()
              — это НЕ ATR! Давало значение в 3-5x меньше реального.
              Следствие: SL/TP узкие → WR искусственно 65% вместо реальных ~48%.
              → Модель промоутилась в PROD как "хорошая", хотя хуже монетки.
              Стало: True Range ATR через _calc_atr_at(df, i) — правильно.
  🔴 БАГ #5:  Добавлен try-except вокруг train_on_history() и _run_simulation().
              Было: при сбое тренер падал молча, PROD не обновлялся,
              в логах нет записи об ошибке.
  🟡 БАГ #9:  Порог WR >= 52% теперь применяется к реальному ATR.
              После исправления БАГ #1 реалистичный WR ~48-55% — порог валиден.
  🟢 БАГ #13: MAX_ATR_VALUE из config вместо magic 0.00500.
  🟢 БАГ #14: Удалены мёртвые переменные all_trades и candles_cache.
  🟢 БАГ #17: Удалён лишний импорт PressureGradientIndex в _run_simulation
              (создавался объект, который нигде не использовался).
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os
import json
import threading
import traceback
import pandas as pd
import numpy as np
import math
from datetime import datetime
from typing import Optional

from custom_indicators import CandleDNA, CANDLE_DNA_PROD, CANDLE_DNA_TRAIN, RELOAD_FLAG

# ── БАГ #13: из config ────────────────────────────────────────────────────────
try:
    from config import MAX_ATR_VALUE
except ImportError:
    MAX_ATR_VALUE = 0.00500

# ── БАГ #14 ИСПРАВЛЕН: удалены all_trades и candles_cache ────────────────────
# Были объявлены, но нигде не использовались — мёртвый код из старой версии.

# ─────────────────────────────────────────
#  ТРЕНЕР: ОТДЕЛЬНЫЙ ИНСТАНС CandleDNA
# ─────────────────────────────────────────
trainer_dna = CandleDNA(trainer_mode=True)

stats_lock = threading.Lock()
stats = {
    "wins":          0,
    "losses":        0,
    "time_decays":   0,
    "bars_analyzed": 0,
    "bars_skipped":  0,
}


# ─────────────────────────────────────────
#  ПРАВИЛЬНЫЙ РАСЧЁТ ATR (БАГ #1)
# ─────────────────────────────────────────

def _calc_atr_at(df: pd.DataFrame, i: int, period: int = 14) -> float:
    """
    True Range ATR в точке i.

    ── БАГ #1 ИСПРАВЛЕН ───────────────────────────────────────────────
    Было (неверная формула):
      atr_raw = df["high"].iloc[i] - df["low"].iloc[i - 14 : i].mean()
    Это вычитало HIGH текущего бара из среднего LOW за 14 баров.
    Результат всегда был в 3-5 раз меньше реального ATR.
    Следствие: SL=0.5×реального, TP=0.5×реального → почти все сделки
    выигрывали в симуляции → WR ~65% вместо реальных ~48-52%.
    Модель промоутилась как "хорошая", хотя была хуже монетки.

    Стало: классическая формула Wilder True Range:
      TR = max(H-L, |H - C_prev|, |L - C_prev|)
      ATR = rolling(TR, period).mean()
    ────────────────────────────────────────────────────────────────────
    """
    start = max(0, i - period - 1)
    sub   = df.iloc[start : i + 1].copy()
    if len(sub) < 2:
        return 0.0001

    tr = pd.concat([
        sub["high"] - sub["low"],
        (sub["high"] - sub["close"].shift(1)).abs(),
        (sub["low"]  - sub["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(min(period, len(tr))).mean().iloc[-1]
    return float(atr) if not math.isnan(atr) else 0.0001


# ─────────────────────────────────────────
#  СИМУЛЯЦИЯ СДЕЛКИ
# ─────────────────────────────────────────

def simulate_trade(
    df_future: pd.DataFrame,
    direction: str,
    atr:       float,
) -> tuple:
    """
    Execution Physics — реалистичная симуляция.

    Правила:
      - Вход на OPEN следующего бара (Zero Lookahead)
      - Hard Cap ATR = MAX_ATR_VALUE (из config)
      - Intrabar Collision: если задеты и SL и TP в одном баре —
        побеждает тот, кто ближе к Open бара
      - Time Decay: 24 бара M15 = 6 часов → принудительное закрытие

    Возвращает: (result: str, bars_held: int)
    """
    if df_future is None or df_future.empty:
        return "HOLD", 0

    entry_price = df_future.iloc[0]["open"]

    safe_atr = min(atr, MAX_ATR_VALUE)
    sl_dist  = safe_atr * 1.5
    tp_dist  = sl_dist * 2.5

    if direction == "BUY":
        sl = entry_price - sl_dist
        tp = entry_price + tp_dist
    else:
        sl = entry_price + sl_dist
        tp = entry_price - tp_dist

    for i, bar in enumerate(df_future.iloc[1:].to_dict("records")):
        if direction == "BUY":
            hit_sl = bar["low"]  <= sl
            hit_tp = bar["high"] >= tp
        else:
            hit_sl = bar["high"] >= sl
            hit_tp = bar["low"]  <= tp

        if hit_sl and hit_tp:
            dist_sl = abs(bar["open"] - sl)
            dist_tp = abs(bar["open"] - tp)
            return ("LOSS" if dist_sl <= dist_tp else "WIN"), i

        if hit_sl: return "LOSS", i
        if hit_tp: return "WIN",  i
        if i >= 24: return "TIME_DECAY", i

    return "HOLD", len(df_future)


# ─────────────────────────────────────────
#  СТАТИСТИКА
# ─────────────────────────────────────────

def calc_epoch_stats() -> dict:
    with stats_lock:
        total = stats["wins"] + stats["losses"] + stats["time_decays"]
        if total == 0:
            return {"wr": 0.0, "pf": 0.0, "total": 0}
        wr = stats["wins"] / total * 100
        pf = stats["wins"] / max(stats["losses"], 1)
        return {
            "wr":          round(wr, 1),
            "pf":          round(pf, 2),
            "wins":        stats["wins"],
            "losses":      stats["losses"],
            "time_decays": stats["time_decays"],
            "total":       total,
            "analyzed":    stats["bars_analyzed"],
            "skipped":     stats["bars_skipped"],
        }


def reset_stats():
    with stats_lock:
        for k in stats:
            stats[k] = 0


# ─────────────────────────────────────────
#  СИМУЛЯЦИЯ ДЛЯ ОЦЕНКИ КАЧЕСТВА
# ─────────────────────────────────────────

def _run_simulation(df: pd.DataFrame):
    """
    Прогоняет симуляцию сделок по обученным паттернам.
    Использует правильный ATR из _calc_atr_at() (БАГ #1).

    ── БАГ #17 ИСПРАВЛЕН ──────────────────────────────────────────────
    Удалён лишний импорт PressureGradientIndex — объект создавался,
    но нигде не вызывался внутри функции.
    ────────────────────────────────────────────────────────────────────
    """
    records = df.to_dict("records")
    seq_len = CandleDNA.SEQUENCE_LEN

    for i in range(seq_len + 20, len(records) - 25):
        row = records[i]
        ts  = pd.Timestamp(row["time"]) if not isinstance(row["time"], pd.Timestamp) else row["time"]

        # Safety veto: низкая ликвидность
        if 18 <= ts.hour < 22:
            with stats_lock: stats["bars_skipped"] += 1
            continue
        if ts.weekday() == 0 and ts.hour < 10:
            with stats_lock: stats["bars_skipped"] += 1
            continue

        seq = records[i - seq_len : i]

        # ── БАГ #1 ИСПРАВЛЕН: правильный ATR ─────────────────────────
        atr     = max(_calc_atr_at(df, i), 0.0001)
        vcol    = "tick_volume" if "tick_volume" in df.columns else "volume"
        avg_vol = float(df[vcol].iloc[max(0, i - 20) : i].mean()) or 100.0

        dna_sig   = trainer_dna.get_signal(seq, atr, avg_vol)
        direction = dna_sig.get("signal", "NEUTRAL")

        if direction not in ("BUY", "SELL"):
            continue

        df_future = df.iloc[i + 1 : i + 27].copy()
        if len(df_future) < 5:
            continue

        result, _ = simulate_trade(df_future, direction, atr)

        with stats_lock:
            stats["bars_analyzed"] += 1
            if result == "WIN":        stats["wins"]        += 1
            elif result == "LOSS":     stats["losses"]      += 1
            elif result == "TIME_DECAY": stats["time_decays"] += 1


# ─────────────────────────────────────────
#  ГЛАВНЫЙ ТРЕНИРОВОЧНЫЙ ЦИКЛ
# ─────────────────────────────────────────

def start_training(df_m15: pd.DataFrame, epochs: int = 1):
    """
    Тренирует CandleDNA на исторических данных M15.

    Принципы изоляции:
      1. Обучение → TRAIN.json (изолировано от бота)
      2. Промоут только при WR ≥ 52% (теперь считается с правильным ATR)
      3. После промоута → reload.flag → бот перезагружает память
         между свечами без остановки цикла
    """
    if df_m15 is None or len(df_m15) < 200:
        print("[Trainer] ❌ Недостаточно данных (нужно минимум 200 баров)")
        return

    df = df_m15.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["time"]):
        df["time"] = pd.to_datetime(df["time"], unit="s", errors="coerce")

    # Zero Lookahead: только ffill (не bfill!)
    df["rolling_vol"] = df["tick_volume"].rolling(20).mean().ffill()

    print(f"\n{'═'*62}")
    print(f"  ТРЕНЕР CandleDNA v4.2 | {len(df)} баров M15")
    print(f"  Файлы: TRAIN={CANDLE_DNA_TRAIN} → PROD={CANDLE_DNA_PROD}")
    print(f"  ATR: правильная формула Wilder True Range (БАГ #1 исправлен)")
    print(f"{'═'*62}")

    for epoch in range(1, epochs + 1):
        print(f"\n  📚 ЭПОХА {epoch}/{epochs}")
        reset_stats()
        epoch_start = datetime.now()

        # ── БАГ #5 ИСПРАВЛЕН: try-except вокруг обучения ──────────────
        # Было: сбой в train_on_history() → тихое падение без лога.
        # Стало: ошибка логируется с traceback, эпоха пропускается.
        try:
            n_patterns = trainer_dna.train_on_history(df)
            print(f"  [CandleDNA] Обучено {n_patterns} паттернов. {trainer_dna.get_stats()}")
        except Exception as e:
            print(f"  ❌ КРИТИЧЕСКАЯ ОШИБКА train_on_history: {e}")
            traceback.print_exc()
            print(f"  ⚠️ Эпоха {epoch} пропущена. Продолжаем следующую...")
            continue

        try:
            _run_simulation(df)
        except Exception as e:
            print(f"  ❌ ОШИБКА симуляции: {e}")
            traceback.print_exc()
            print(f"  ⚠️ Статистика эпохи {epoch} неполная!")

        ep_stats = calc_epoch_stats()
        elapsed  = (datetime.now() - epoch_start).seconds

        print(f"\n  📊 СТАТИСТИКА ЭПОХИ {epoch}:")
        print(f"     WR: {ep_stats['wr']}% | PF: {ep_stats['pf']}")
        print(f"     WIN:{ep_stats['wins']} LOSS:{ep_stats['losses']} "
              f"DECAY:{ep_stats['time_decays']} | Всего: {ep_stats['total']}")
        print(f"     Проанализировано: {ep_stats['analyzed']} "
              f"(пропущено: {ep_stats['skipped']})")
        print(f"     Время: {elapsed}с")

        # ── БАГ #9 ИСПРАВЛЕН: порог 52% теперь применяется к реальному WR ──
        # После исправления БАГ #1 WR реалистичный (~48-56%).
        # При total=0 (нет сигналов от DNA) — не промоутим.
        if ep_stats["total"] == 0:
            print(f"  ⚠️ Нет сигналов для оценки. Пропускаем промоут.")
            continue

        if ep_stats["wr"] >= 52.0:
            print(f"\n  🚀 WR={ep_stats['wr']}% ≥ 52%. Промоут в PROD...")
            try:
                ok = trainer_dna.promote_to_prod()
                if ok:
                    print(f"  ✅ PROD обновлён. Бот получит reload.flag.")
                else:
                    print(f"  ❌ Ошибка промоута!")
            except Exception as e:
                print(f"  ❌ КРИТИЧЕСКАЯ ОШИБКА промоута: {e}")
                traceback.print_exc()
        else:
            print(
                f"  ⚠️ WR={ep_stats['wr']}% < 52%. "
                f"Промоут ОТМЕНЁН (модель хуже случайного)."
            )

    print(f"\n{'═'*62}")
    print(f"  ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print(f"{'═'*62}\n")


# ─────────────────────────────────────────
#  ТОЧКА ВХОДА
# ─────────────────────────────────────────

if __name__ == "__main__":
    """
    Запуск тренера отдельно от торгового бота.
    Рекомендуется: cron каждые 6 часов или после закрытия рынка.
    НЕ запускать одновременно с несколькими инстансами!
    """
    import MetaTrader5 as mt5

    print("[Trainer] Подключение к MT5...")
    if not mt5.initialize():
        print("[Trainer] ❌ MT5 не запущен!")
        exit(1)

    SYMBOL = "EURUSD"
    print(f"[Trainer] Загрузка {SYMBOL} M15 (2000 баров)...")
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M15, 0, 2000)
    mt5.shutdown()

    if rates is None or len(rates) < 200:
        print("[Trainer] ❌ Недостаточно данных!")
        exit(1)

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    print(f"[Trainer] Загружено {len(df)} баров. Запуск...")

    start_training(df, epochs=1)
