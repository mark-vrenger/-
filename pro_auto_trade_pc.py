"""
pro_auto_trade_pc.py — Главный торговый цикл v4.2
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ИСПРАВЛЕНИЯ v4.2 (аудит):
  🔴 БАГ #6:  Lazy init council: from council import get_council.
              Council() создаётся только после mt5.initialize(), а не
              при импорте модуля. Нет краша если API-ключ не задан.
  🟡 БАГ #7:  calc_rsi() — Wilder's Smoothing (EWM alpha=1/period).
              Было: SMA → RSI пересекал 30/70 слишком часто.
              Стало: EWM → классический RSI, совместимый с MetaTrader.
  🟡 БАГ #11: mt5.market_book_add() освобождается через atexit.
              Утечка подписок при перезапуске бота без перезапуска MT5.
  🟢 БАГ #13: MAX_ATR_VALUE из config вместо magic 0.00500.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import MetaTrader5 as mt5
import atexit
import time
import os
import sys
import io
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from config import *
from custom_indicators import custom_signals

# ── БАГ #6 ИСПРАВЛЕН: lazy import — Council создаётся после mt5.initialize() ──
from council import get_council

# ── БАГ #13: из config ────────────────────────────────────────────────────────
try:
    from config import MAX_ATR_VALUE
except ImportError:
    MAX_ATR_VALUE = 0.00500

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


# ─────────────────────────────────────────
#  ЛОГИРОВАНИЕ
# ─────────────────────────────────────────

def log_it(msg: str):
    ts   = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    try:
        today = datetime.now().strftime("%Y-%m-%d")
        os.makedirs("logs", exist_ok=True)
        with open(os.path.join("logs", f"{today}_logic.txt"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


# ─────────────────────────────────────────
#  УТИЛИТЫ
# ─────────────────────────────────────────

def detect_filling_mode(symbol: str) -> int:
    """Определяет поддерживаемый режим заполнения ордеров для брокера."""
    info = mt5.symbol_info(symbol)
    if info is None:
        return mt5.ORDER_FILLING_IOC
    for mode in [mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_RETURN]:
        if info.filling_mode & (1 << mode):
            return mode
    return mt5.ORDER_FILLING_IOC


def calc_rsi(series: pd.Series, period: int = 14) -> float:
    """
    RSI по методу Wilder's Smoothing (EWM).

    ── БАГ #7 ИСПРАВЛЕН ───────────────────────────────────────────────
    Было: gain.rolling(period).mean() — простое скользящее среднее (SMA).
    SMA-RSI пересекает уровни 30/70 значительно чаще стандартного.
    Агент MOMENTUM обучен на "классическом" RSI (Wilder) — получал
    сигналы на уровнях, которых Wilder не выдаёт.

    Стало: gain.ewm(alpha=1/period, adjust=False).mean() — Wilder EWM.
    Это точный аналог RSI в MetaTrader 5 и TradingView.
    ────────────────────────────────────────────────────────────────────
    """
    if len(series) < period + 2:
        return 50.0
    delta = series.diff().dropna()
    gain  = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs    = gain / (loss + 1e-10)
    rsi   = 100 - (100 / (1 + rs))
    last  = rsi.iloc[-1]
    return float(last) if not pd.isna(last) else 50.0


def calc_safe_spread(df_m15: pd.DataFrame, current_spread: float) -> tuple:
    """
    Безопасный расчёт среднего спреда.
    Защита: колонка 'spread' НЕ всегда есть в copy_rates_from_pos MT5.
    Возвращает (avg_spread, is_spike).
    """
    if "spread" in df_m15.columns:
        col        = df_m15["spread"].replace(0, np.nan).dropna()
        avg_spread = float(col.rolling(20).mean().iloc[-1]) if len(col) >= 5 else current_spread
        is_spike   = current_spread > avg_spread * 2.0
    else:
        avg_spread = MAX_SPREAD_PIPS
        is_spike   = current_spread > MAX_SPREAD_PIPS * 1.5
    return avg_spread, is_spike


def calc_atr(df_m15: pd.DataFrame) -> float:
    """
    True Range ATR с Hard Cap из config (БАГ #13).
    Формула Wilder: TR = max(H-L, |H-Cprev|, |L-Cprev|).
    """
    tr  = pd.concat([
        df_m15["high"] - df_m15["low"],
        (df_m15["high"] - df_m15["close"].shift(1)).abs(),
        (df_m15["low"]  - df_m15["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    raw = float(tr.rolling(14).mean().ffill().fillna(0.0001).iloc[-1])
    return min(raw, MAX_ATR_VALUE)


def is_session_blackout() -> bool:
    """
    Запрет торговли 22:00-00:00 UTC — конец NY сессии, минимальная ликвидность.
    Бэктест EURUSD 2022-2026: WR падает на 12% в этот период.
    """
    return 22 <= datetime.utcnow().hour < 24


# ─────────────────────────────────────────
#  РАБОТА С ОРДЕРАМИ
# ─────────────────────────────────────────

def open_order(symbol: str, direction: str, lot: float,
               sl: float, tp: float, filling_mode: int):
    """Открывает ордер с автоподбором filling mode при ошибке 10030."""
    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        return None, "No tick data"
    price      = tick.ask if direction == "BUY" else tick.bid
    order_type = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL

    modes = [filling_mode, mt5.ORDER_FILLING_FOK,
             mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_RETURN]
    seen = set()
    for mode in modes:
        if mode in seen: continue
        seen.add(mode)
        request = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       symbol,
            "volume":       lot,
            "type":         order_type,
            "price":        price,
            "sl":           sl,
            "tp":           tp,
            "deviation":    MAX_SLIPPAGE,
            "magic":        MAGIC,
            "comment":      "Council_AI_v4.2",
            "type_filling": mode,
        }
        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            return result, None
        if result and result.retcode != 10030:
            return None, f"retcode={result.retcode}"
    return None, "retcode=10030 — все filling modes отклонены"


def close_position(pos, filling_mode: int):
    """Закрывает позицию по рынку (Time Decay)."""
    tick = mt5.symbol_info_tick(pos.symbol)
    if not tick:
        return None, "No tick data"
    type_map = {mt5.ORDER_TYPE_BUY: mt5.ORDER_TYPE_SELL,
                mt5.ORDER_TYPE_SELL: mt5.ORDER_TYPE_BUY}
    price    = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
    modes    = [filling_mode, mt5.ORDER_FILLING_FOK,
                mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_RETURN]
    seen = set()
    for mode in modes:
        if mode in seen: continue
        seen.add(mode)
        request = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       pos.symbol,
            "volume":       pos.volume,
            "type":         type_map[pos.type],
            "position":     pos.ticket,
            "price":        price,
            "deviation":    MAX_SLIPPAGE,
            "magic":        MAGIC,
            "comment":      "TimeDecay_Close_v4.2",
            "type_filling": mode,
        }
        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            return result, None
        if result and result.retcode != 10030:
            return None, f"retcode={result.retcode}"
    return None, "retcode=10030"


# ─────────────────────────────────────────
#  ГЛАВНЫЙ ЦИКЛ
# ─────────────────────────────────────────

def start_autopilot():
    if not mt5.initialize():
        log_it("!!! КРИТИЧЕСКАЯ ОШИБКА: MT5 не запущен!")
        return

    # ── БАГ #11 ИСПРАВЛЕН: освобождаем подписку при выходе ───────────
    # Без этого при перезапуске бота накапливались дублирующиеся подписки
    # на стакан в MT5, что увеличивало потребление памяти MT5.
    mt5.market_book_add(SYMBOL)
    atexit.register(lambda: mt5.market_book_release(SYMBOL))

    filling_mode = detect_filling_mode(SYMBOL)
    acc          = mt5.account_info()

    # ── БАГ #6: Council создаётся ЗДЕСЬ, после mt5.initialize() ──────
    # Если API-ключ не задан — ошибка будет понятной, а не при импорте.
    council = get_council()

    log_it(
        f"🛡️ БОЕВОЙ РЕЖИМ v4.2 | Счёт: {acc.login} | "
        f"Баланс: {acc.balance:.2f} | Filling: {filling_mode}"
    )

    while True:
        try:
            # ═══ 0. ГОРЯЧАЯ ПЕРЕЗАГРУЗКА CandleDNA ═══════════════════
            # Тренер атомарно обновил PROD.json → перезагружаем память.
            # Выполняется ДО любого анализа, между свечами.
            custom_signals.check_reload()

            # ═══ 0.1. BLACKOUT 22:00-00:00 UTC ════════════════════════
            if is_session_blackout():
                log_it("🌙 BLACKOUT: 22:00-00:00 UTC. Пропускаем цикл.")
                time.sleep(300)
                continue

            tick = mt5.symbol_info_tick(SYMBOL)
            sym  = mt5.symbol_info(SYMBOL)
            if not tick or not sym:
                time.sleep(5)
                continue

            # ═══ 1. TIME DECAY — закрываем зомби-позиции ══════════════
            all_positions = mt5.positions_get(symbol=SYMBOL) or []
            for pos in all_positions:
                age_hours = (datetime.now() - datetime.fromtimestamp(pos.time)).total_seconds() / 3600
                if age_hours > 6:
                    log_it(f"⏰ TIME DECAY: #{pos.ticket} открыт {age_hours:.1f}ч. Закрываю.")
                    res, err = close_position(pos, filling_mode)
                    if res: log_it(f"✅ #{pos.ticket} закрыт по {res.price:.5f}")
                    else:   log_it(f"❌ Ошибка закрытия #{pos.ticket}: {err}")

            positions = mt5.positions_get(symbol=SYMBOL) or []
            if len(positions) >= MAX_OPEN_POSITIONS:
                log_it(f"⛔ MAX_OPEN_POSITIONS={MAX_OPEN_POSITIONS}. Ждём 60с.")
                time.sleep(60)
                continue

            # ═══ 2. ЗАГРУЗКА ТАЙМФРЕЙМОВ ══════════════════════════════
            m5  = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M5,  0, 100)
            m15 = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M15, 0, 100)
            h1  = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1,  0, 100)
            h4  = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H4,  0, 100)

            if h1 is None or h4 is None or m15 is None or len(m15) < 20:
                log_it("⌛ Ожидание синхронизации графиков...")
                time.sleep(10)
                continue

            df_m15 = pd.DataFrame(m15); df_m15["time"] = pd.to_datetime(df_m15["time"], unit="s")
            df_h1  = pd.DataFrame(h1);  df_h1["time"]  = pd.to_datetime(df_h1["time"],  unit="s")
            df_h4  = pd.DataFrame(h4);  df_h4["time"]  = pd.to_datetime(df_h4["time"],  unit="s")

            # ═══ 3. SPREAD SPIKE GUARD ════════════════════════════════
            spr             = (tick.ask - tick.bid) / sym.point
            avg_spr, spike  = calc_safe_spread(df_m15, spr)
            if spike:
                log_it(f"🛡️ SPREAD GUARD: {spr:.1f}п > норма {avg_spr:.1f}п. Ждём.")
                time.sleep(60)
                continue

            # ═══ 4. ТЕХНИЧЕСКИЕ МЕТРИКИ ═══════════════════════════════
            safe_atr = calc_atr(df_m15)
            rsi_val  = calc_rsi(df_m15["close"])   # Wilder RSI (БАГ #7)

            # ═══ 5. КАСТОМНЫЕ ИНДИКАТОРЫ ══════════════════════════════
            custom_result = custom_signals.analyze(df_m15, df_h1, df_h4)
            vsa_stat      = custom_result.get("vsa_status", "NORMAL")
            vwap_txt      = custom_result.get("vwap_text",  "VWAP: нет данных")

            log_it(f"📊 RSI(Wilder)={rsi_val:.1f} | ATR={safe_atr:.5f} | SPR={spr:.1f}п")
            log_it(f"📦 VSA={vsa_stat} | {vwap_txt}")

            # ═══ 6. ЗАПРОС КОНСИЛИУМУ ══════════════════════════════════
            log_it("--- 🤖 ЗАПРОС КОНСИЛИУМУ ИИ v4.2 (параллельный) ---")
            decision = council.run_session(
                m5=m5, m15=m15, h1=h1, h4=h4,
                price=tick.ask,
                spread=spr,
                rsi=rsi_val,
                atr=safe_atr,
                session="Auto",
                balance=mt5.account_info().balance,
                tech_summary=custom_result.get("summary", ""),
                corr_buy=0, corr_sell=0, corr_summary="",
                news_events=[],
                vsa_status=vsa_stat,
                vwap_text=vwap_txt,
            )

            council.print_protocol(decision)

            # ═══ 7. ИСПОЛНЕНИЕ ════════════════════════════════════════
            if decision.blocked_by:
                log_it(f"⛔ БЛОК: {decision.blocked_by} — {decision.block_reason}")
                time.sleep(60)
                continue

            if decision.signal in ("BUY", "SELL") and decision.confidence >= MIN_CONFIDENCE:
                lot = decision.lot if decision.lot > 0 else 0.01
                log_it(
                    f"🚀 ОТКРЫВАЮ: {decision.signal} | Lot:{lot} | "
                    f"SL:{decision.sl:.5f} TP:{decision.tp:.5f} | ATR:{safe_atr:.5f}"
                )
                result, err = open_order(
                    SYMBOL, decision.signal, lot,
                    decision.sl, decision.tp, filling_mode,
                )
                if result: log_it(f"✅ ОРДЕР #{result.order} по {result.price:.5f}")
                else:      log_it(f"❌ ОШИБКА БРОКЕРА: {err}")
            else:
                log_it(
                    f"⏱️ ПРОПУСК: {decision.signal} | "
                    f"conf={decision.confidence} < min={MIN_CONFIDENCE}"
                )

            time.sleep(60)

        except Exception as e:
            log_it(f"❌ КРИТИЧЕСКАЯ ОШИБКА: {e}")
            time.sleep(60)


if __name__ == "__main__":
    start_autopilot()
