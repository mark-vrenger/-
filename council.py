"""
council.py — Консилиум трейдеров v4.2
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ИСПРАВЛЕНИЯ v4.2 (аудит):
  🔴 БАГ #2:  Параллельные LLM-вызовы через ThreadPoolExecutor.
              Было: 14 вызовов последовательно = 50-150 сек.
              Стало: R1 параллельно + R2 параллельно = 10-20 сек.
              time.sleep() между агентами удалён (БАГ #15).
  🔴 БАГ #6:  Council() НЕ создаётся при импорте модуля.
              Lazy initialization через get_council().
              Было: падение при старте если OPENROUTER_API_KEY не задан.
  🟡 БАГ #8:  _build_context передаёт 7 последних свечей вместо 1.
              Агенты CANDLE/TREND теперь видят реальные паттерны.
  🟡 БАГ #12: Валидация RISK_PERCENT при старте.
              Если задано как 0.01 вместо 1.0 — предупреждение.
  🟢 БАГ #13: MAX_ATR_VALUE из config вместо magic 0.00500.
  🟢 БАГ #16: tech_summary не обрезается до 600 символов — увеличено до 1500.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os
import re
import json
import concurrent.futures
from dataclasses import dataclass, field, asdict
from typing import List, Optional
from datetime import datetime

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

from config import (
    GPT_TIMEOUT, GPT_MAX_RETRIES,
    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID,
    MIN_CONFIDENCE, RISK_PERCENT, MAX_LOT,
)

# ── БАГ #13: magic-число вынесено в config ──────────────────────────
try:
    from config import MAX_ATR_VALUE
except ImportError:
    MAX_ATR_VALUE = 0.00500

load_dotenv()

# ── БАГ #12: валидация RISK_PERCENT при импорте ─────────────────────
if not (0.1 <= RISK_PERCENT <= 5.0):
    raise ValueError(
        f"RISK_PERCENT={RISK_PERCENT} — ожидается значение в процентах (например, 1.0 для 1%). "
        f"Если задано как доля (0.01), умножьте на 100 в config.py."
    )

DEEPSEEK_MODEL = "deepseek/deepseek-v3.2"


# ─────────────────────────────────────────
#  DATA CLASSES
# ─────────────────────────────────────────

@dataclass
class AgentVoice:
    name:         str
    label:        str
    signal:       str        # 'BUY' | 'SELL' | 'WAIT'
    confidence:   int        # 1-10
    reasoning:    str
    changed_from: str = ""
    round_num:    int = 1


@dataclass
class CouncilDecision:
    signal:        str
    confidence:    int
    votes:         List[AgentVoice] = field(default_factory=list)
    debate_votes:  List[AgentVoice] = field(default_factory=list)
    blocked_by:    str   = ""
    block_reason:  str   = ""
    corr_adj:      int   = 0
    corr_summary:  str   = ""
    news_clear:    bool  = True
    news_detail:   str   = ""
    sl:            float = 0.0
    tp:            float = 0.0
    lot:           float = 0.0
    price:         float = 0.0
    session_time:  str   = ""
    consensus_pct: float = 0.0


# ─────────────────────────────────────────
#  ФИНАНСОВЫЙ РАСЧЁТ ЛОТА
# ─────────────────────────────────────────

def calculate_institutional_lot(balance: float, sl_points: float) -> float:
    """
    Финансово точный расчёт лота для EURUSD.
    Риск = RISK_PERCENT% от баланса.
    Point Value EURUSD = $1 на 1.0 лот при изменении на 1 point (0.00001).

    Пример: balance=10000, RISK_PERCENT=1.0, sl_points=150
      risk_usd = 10000 * 0.01 = 100
      lot = 100 / (150 * 1.0) = 0.67
    """
    if sl_points <= 0:
        return 0.01
    risk_usd    = balance * (RISK_PERCENT / 100)
    point_value = 1.0
    lot         = risk_usd / (sl_points * point_value)
    return max(0.01, min(round(lot, 2), MAX_LOT))


# ─────────────────────────────────────────
#  LLM FACTORY
# ─────────────────────────────────────────

def _make_llm(temperature: float = 0.2) -> ChatOpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY не задан. "
            "Добавьте в .env файл: OPENROUTER_API_KEY=sk-or-..."
        )
    return ChatOpenAI(
        model=DEEPSEEK_MODEL,
        temperature=temperature,
        openai_api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        request_timeout=GPT_TIMEOUT,
        max_retries=GPT_MAX_RETRIES,
    )


# ─────────────────────────────────────────
#  BASE AGENT
# ─────────────────────────────────────────

class _BaseAgent:
    NAME        = "BASE"
    LABEL       = "[BASE          ]"
    TEMPERATURE = 0.2

    def __init__(self):
        self.llm = _make_llm(self.TEMPERATURE)

    def _call(self, prompt: str) -> str:
        try:
            return self.llm.invoke(prompt).content
        except Exception as e:
            return f"ЛОГИКА: Ошибка: {e}\nУВЕРЕННОСТЬ: 0\nСИГНАЛ: WAIT"

    def _parse(self, text: str, round_num: int = 1) -> AgentVoice:
        conf, signal, reasoning = 0, "WAIT", ""
        for line in text.split("\n"):
            up = line.upper().strip()
            if "ЛОГИКА:"      in up: reasoning = line.split(":", 1)[-1].strip()
            if "УВЕРЕННОСТЬ:" in up:
                nums = re.findall(r"\d+", line)
                if nums: conf = min(int(nums[0]), 10)
            if "СИГНАЛ:" in up:
                for s in ("BUY", "SELL"):
                    if s in up: signal = s; break
        if not reasoning:
            for line in text.split("\n"):
                line = line.strip()
                if len(line) > 20 and "УВЕРЕН" not in line.upper() and "СИГНАЛ" not in line.upper():
                    reasoning = line[:120]; break
            if not reasoning:
                reasoning = text.strip()[:120]
        return AgentVoice(
            name=self.NAME, label=self.LABEL,
            signal=signal, confidence=conf,
            reasoning=reasoning, round_num=round_num,
        )

    def initial_vote(self, market_ctx: str) -> AgentVoice:
        raise NotImplementedError

    def debate_vote(self, market_ctx: str, others: List[AgentVoice]) -> AgentVoice:
        others_text = "\n".join(
            f"  [{v.name}]: {v.signal} ({v.confidence}/10) -- {v.reasoning[:80]}"
            for v in others
        )
        prompt = f"""{market_ctx}

=== POZITSII DRUGIKH AGENTOV ===
{others_text}

Raund DEBATOV. Prochitay argumenty kolleg.
Ty mozhesh smenit UVERENNOST (±2), no NE meniyay NAPRAVLENIYE signala.

ЛОГИКА: (na russkom, s uchetom kolleg)
УВЕРЕННОСТЬ: (1-10)
СИГНАЛ: (BUY/SELL/WAIT)
"""
        return self._parse(self._call(prompt), round_num=2)


# ─────────────────────────────────────────
#  7 СПЕЦИАЛИЗИРОВАННЫХ АГЕНТОВ
# ─────────────────────────────────────────

class CandleAgent(_BaseAgent):
    """М1/М5 — Свечные паттерны: Engulfing, Hammer, Doji, Pin Bar."""
    NAME        = "CANDLE"
    LABEL       = "[CANDLE /DSv3.2]"
    TEMPERATURE = 0.3

    def initial_vote(self, market_ctx: str) -> AgentVoice:
        prompt = f"""Ty -- ekspert po svechinym patternam CANDLE (DeepSeek V3.2).
TOLKO svechi M5 (posledniye 7 barov v kontekste). Ne smotrish na makro.

{market_ctx}

ZADACHA:
- Ishi bullish: Bullish Engulfing (2 svecha), Hammer, Morning Star (3 svechi), Pin Bar
- Ishi bearish: Bearish Engulfing (2 svecha), Shooting Star, Evening Star, Bearish Pin Bar
- Doji = neopredelennost → WAIT
- Sila patterna: bolshoye telo + podtverzhdenie obemom
- WAIT esli net chetko razlichimogo patterna

ЛОГИКА: (konkretnyy pattern, na kakih svechakh, na russkom)
УВЕРЕННОСТЬ: (1-10)
СИГНАЛ: (BUY/SELL/WAIT)
"""
        return self._parse(self._call(prompt))


class MomentumAgent(_BaseAgent):
    """М5/М15 — RSI, MACD, моментум."""
    NAME        = "MOMENTUM"
    LABEL       = "[MOMENT/DSv3.2]"
    TEMPERATURE = 0.3

    def initial_vote(self, market_ctx: str) -> AgentVoice:
        prompt = f"""Ty -- specialist po momentumu MOMENTUM (DeepSeek V3.2).
Rabotaesh s M5 i M15. Indikatory: RSI(14), MACD, skorost izmeneniya.

{market_ctx}

ZADACHA:
- RSI < 30 → oversold → BUY | RSI > 70 → overbought → SELL
- RSI 30-70 → neytralnaya zona, ishchi divergentsii
- MACD bullish kross → BUY | MACD bearish kross → SELL
- 3+ svechei rosta podryad + rost obema → impulsnyi BUY
- WAIT esli RSI v neytralnoy zone i net MACD signala

ЛОГИКА: (znacheniye RSI iz konteksta, MACD, kratko)
УВЕРЕННОСТЬ: (1-10)
СИГНАЛ: (BUY/SELL/WAIT)
"""
        return self._parse(self._call(prompt))


class TrendAgent(_BaseAgent):
    """H1/H4 — Тренд, SMA, ADX."""
    NAME        = "TREND"
    LABEL       = "[TREND /DSv3.2]"
    TEMPERATURE = 0.1

    def initial_vote(self, market_ctx: str) -> AgentVoice:
        prompt = f"""Ty -- konservativnyy agent trenda TREND (DeepSeek V3.2).
Snachala ne navredi. Torguesh TOLKO s trendom H4.
Smotri na 7 poslednikh H4 barov v kontekste.

{market_ctx}

ZADACHA:
- Vychisli napravleniye trenda H4 po posledovatelnosti zakrytiy (7 barov)
- SMA5 > SMA15 na H4 = bullish → razreshaesh BUY
- SMA5 < SMA15 na H4 = bearish → razreshaesh SELL
- Esli H4 bary raznonapsravlenyi (net chetko trenda) → ADX < 20 → WAIT
- H1 i H4 dolzhny sovpadat. Protivorechiye → WAIT
- Uverennost >= 8 tolko pri OCHEN chetkom trende (5+ barov v odnu storonu)

ЛОГИКА: (trend H4, ADX, kratko)
УВЕРЕННОСТЬ: (1-10)
СИГНАЛ: (BUY/SELL/WAIT)
"""
        return self._parse(self._call(prompt))


class StructureAgent(_BaseAgent):
    """М15/H1 — Уровни S/R, каналы, Фибоначчи."""
    NAME        = "STRUCTURE"
    LABEL       = "[STRUCT/DSv3.2]"
    TEMPERATURE = 0.2

    def initial_vote(self, market_ctx: str) -> AgentVoice:
        prompt = f"""Ty -- analitik struktury rynka STRUCTURE (DeepSeek V3.2).
Chitaesh rynok cherez urovni, kanaly i Fibonachchi (M15 + H1 bary v kontekste).

{market_ctx}

ZADACHA:
- Opredelit blizhayshiy uroven podporzhki (S) i soprotivleniya (R) po M15 baram
- Otskachivaniye ot S → BUY | Otskachivaniye ot R → SELL
- Tsena v seredine kanala → WAIT
- Fib 0.382/0.618 + odbiv usilyet signal
- WAIT esli do urovnya bolshe 15 punktov

ЛОГИКА: (konkretnyy uroven tseny, rasstoyaniye do nego)
УВЕРЕННОСТЬ: (1-10)
СИГНАЛ: (BUY/SELL/WAIT)
"""
        return self._parse(self._call(prompt))


class VolumeAgent(_BaseAgent):
    """Объёмный анализ: VSA, PGI, TVA."""
    NAME        = "VOLUME"
    LABEL       = "[VOLUME/DSv3.2]"
    TEMPERATURE = 0.2

    def initial_vote(self, market_ctx: str) -> AgentVoice:
        prompt = f"""Ty -- volumetricheskiy analitik VOLUME (DeepSeek V3.2).
Spetsializiruyeshsya na institutional flow: VSA, PGI, TVA.

{market_ctx}

ZADACHA:
- BULLISH_ABSORPTION (VSA) + PGI > 0.65 → silnyy BUY
- BEARISH_ABSORPTION (VSA) + PGI < 0.35 → silnyy SELL
- CUSTOM STRONG BUY (PGI-3TF) → BUY s uverennostyu 7+
- CUSTOM STRONG SELL (PGI-3TF) → SELL s uverennostyu 7+
- Obem nizhe srednego bez anomalii → WAIT (net institutional activity)
- TVA ratio > 1.4 (bychiy ATR >> medvezhiy) → usilyet BUY

ЛОГИКА: (VSA status, PGI znacheniye, obem ratio)
УВЕРЕННОСТЬ: (1-10)
СИГНАЛ: (BUY/SELL/WAIT)
"""
        return self._parse(self._call(prompt))


class DnaAgent(_BaseAgent):
    """CandleDNA — геномные паттерны из базы знаний."""
    NAME        = "DNA"
    LABEL       = "[DNA   /DSv3.2]"
    TEMPERATURE = 0.1

    def initial_vote(self, market_ctx: str) -> AgentVoice:
        prompt = f"""Ty -- genomnyy analitik CandleDNA DNA (DeepSeek V3.2).
Rabotayesh so statisticheskoy bazoy sveichnykh patternov.

{market_ctx}

ZADACHA:
- CUSTOM STRONG BUY (DNA) → BUY uverennost 7+
- CUSTOM STRONG SELL (DNA) → SELL uverennost 7+
- CUSTOM LEAN BUY → BUY uverennost 5
- CUSTOM LEAN SELL → SELL uverennost 5
- Esli DNA: patterny ne naydeny ili occurrences < 5 → WAIT
- Uverennost = (WR - 0.5) × 20, ogranitcheno 1-10

ЛОГИКА: (DNA WR%, kolichestvo primerov, esli est)
УВЕРЕННОСТЬ: (1-10)
СИГНАЛ: (BUY/SELL/WAIT)
"""
        return self._parse(self._call(prompt))


class SessionAgent(_BaseAgent):
    """Торговая сессия, время суток, ликвидность."""
    NAME        = "SESSION"
    LABEL       = "[SESSN /DSv3.2]"
    TEMPERATURE = 0.1

    def initial_vote(self, market_ctx: str) -> AgentVoice:
        prompt = f"""Ty -- ekspert po torgovym sessiyam SESSION (DeepSeek V3.2).
Tvoya zadacha: otsenivat KACHESTVO tekushchego momenta dlya torgov.

{market_ctx}

ZADACHA:
- London 08:00-12:00 UTC = luchsheye vremya → razreshaesh lyuboy signal
- NY 13:00-17:00 UTC = otlichnoye → razreshaesh lyuboy signal
- London+NY overlap 13:00-16:00 UTC = MAKS likvidnost → usilyet uverennost +1
- Asian 00:00-08:00 UTC = nizkaya volatilnost → WAIT dlya skalpinga
- 18:00-22:00 UTC = rollover, spreidy rastut → WAIT
- Ponedelnik 00:00-10:00 UTC = nizkaya likvidnost → WAIT
- Pyatnitsa 17:00+ UTC = opasnost gap → WAIT

ЛОГИКА: (tekushchaya sessiya, kachestvo momenta)
УВЕРЕННОСТЬ: (1-10)
СИГНАЛ: (BUY esli sessiya khoroshaya / WAIT esli plokha)
"""
        return self._parse(self._call(prompt))


# ─────────────────────────────────────────
#  COUNCIL — ОРКЕСТРАТОР
# ─────────────────────────────────────────

class Council:
    """
    4-раундовый процесс принятия решений.

    R1: ПАРАЛЛЕЛЬНЫЕ голоса всех 7 агентов (ThreadPoolExecutor).
    R2: ПАРАЛЛЕЛЬНЫЕ дебаты — агенты видят позиции друг друга.
        ANTI-ECHO: направление зафиксировано после R1.
    R3: Вето — Sentinel/SpreadGuard/Correlator.
    R4: Вердикт — консенсус + SL/TP/Lot.
    """

    def __init__(self):
        self._agents = [
            CandleAgent(),
            MomentumAgent(),
            TrendAgent(),
            StructureAgent(),
            VolumeAgent(),
            DnaAgent(),
            SessionAgent(),
        ]

    def run_session(
        self,
        m5,  m15, h1, h4,
        price:        float,
        spread:       float,
        rsi:          float,
        atr:          float,
        session:      str,
        balance:      float,
        tech_summary: str,
        corr_buy:     int  = 0,
        corr_sell:    int  = 0,
        corr_summary: str  = "",
        news_events:  list = None,
        vsa_status:   str  = "NORMAL",
        vwap_text:    str  = "",
    ) -> CouncilDecision:

        if news_events is None:
            news_events = []

        market_ctx = self._build_context(
            m5, m15, h1, h4,
            price=price, spread=spread, rsi=rsi, atr=atr,
            session=session, tech_summary=tech_summary,
            vsa_status=vsa_status, vwap_text=vwap_text,
        )

        print("  ┌── РАУНД 1: Параллельные голоса (7 агентов) ───────")
        r1_votes = self._round1(market_ctx)

        print("  ├── РАУНД 2: Параллельные дебаты (ANTI-ECHO) ────────")
        r2_votes = self._round2(market_ctx, r1_votes)

        print("  ├── РАУНД 3: Вето-проверка ───────────────────────────")
        block_by, block_reason = self._round3_veto(
            r2_votes, news_events, corr_buy, corr_sell, spread
        )
        if block_by:
            print(f"  │   ⛔ ВЕТО: {block_by} — {block_reason}")
        else:
            print("  │   ✅ Вето не сработало")

        print("  └── РАУНД 4: Итоговый вердикт ────────────────────────")
        decision = self._round4_verdict(
            r1_votes, r2_votes,
            block_by, block_reason,
            corr_buy, corr_sell, corr_summary,
            news_clear=(len(news_events) == 0),
            news_detail=", ".join(e.get("name", "?") for e in news_events[:3]),
            price=price, atr=atr, balance=balance,
        )

        self._log_decision(decision)
        return decision

    def print_protocol(self, decision: CouncilDecision):
        """Читаемый вывод протокола в консоль."""
        ts = decision.session_time or datetime.now().strftime("%H:%M")
        print(f"\n{'═'*62}")
        print(f"  КОНСИЛИУМ v4.2 | {ts} | {decision.price:.5f}")
        print(f"{'─'*62}")
        if decision.blocked_by:
            print(f"  ⛔ БЛОК: {decision.blocked_by} — {decision.block_reason}")
        else:
            icon = "🟢" if decision.signal == "BUY" else ("🔴" if decision.signal == "SELL" else "🟡")
            print(
                f"  {icon} СИГНАЛ: {decision.signal} | "
                f"Уверенность: {decision.confidence}/10 | "
                f"Консенсус: {decision.consensus_pct:.0f}%"
            )
            print("  Голоса R1:")
            for v in decision.votes:
                mark = "✅" if v.signal != "WAIT" else "⏳"
                print(f"    {mark} {v.label}: {v.signal} ({v.confidence}/10) | {v.reasoning[:55]}")
            if decision.lot > 0:
                print(f"  📦 Lot:{decision.lot} | SL:{decision.sl:.5f} | TP:{decision.tp:.5f}")
        print(f"{'═'*62}\n")

    # ── PRIVATE ─────────────────────────────

    def _build_context(
        self, m5, m15, h1, h4,
        price, spread, rsi, atr,
        session, tech_summary,
        vsa_status, vwap_text,
    ) -> str:
        """
        ── БАГ #8 ИСПРАВЛЕН ─────────────────────────────────────────────
        Было: передавалась только 1 последняя свеча на таймфрейм.
        Агенты CANDLE и TREND не могли видеть паттерны (нужно 2-3 свечи)
        и динамику (нужно 5-7 баров для SMA/тренда). AI фантазировал.

        Стало: последние 7 баров на каждый таймфрейм.
        ──────────────────────────────────────────────────────────────────
        """
        def _fmt(rates, name, n=7):
            if rates is None or len(rates) == 0:
                return f"{name}: нет данных"
            recent = rates[-n:] if len(rates) >= n else rates
            header = f"{name} (последние {len(recent)} баров, O/H/L/C/Vol):"
            rows   = [
                f"  [{i+1}] {r['open']:.5f}/{r['high']:.5f}/{r['low']:.5f}"
                f"/{r['close']:.5f} V={r['tick_volume']}"
                for i, r in enumerate(recent)
            ]
            return header + "\n" + "\n".join(rows)

        # ── БАГ #16 ИСПРАВЛЕН: увеличен лимит с 600 до 1500 символов ──
        return f"""=== РЫНОЧНЫЙ КОНТЕКСТ EURUSD ===
Цена: {price:.5f} | Спред: {spread:.1f}п | RSI(14)Wilder: {rsi:.1f} | ATR(14): {atr:.5f}
Сессия: {session}
VSA: {vsa_status} | {vwap_text}

{_fmt(m5,  "M5")}

{_fmt(m15, "M15")}

{_fmt(h1,  "H1")}

{_fmt(h4,  "H4")}

=== КАСТОМНЫЕ ИНДИКАТОРЫ ===
{tech_summary[:1500]}
"""

    def _round1(self, ctx: str) -> List[AgentVoice]:
        """
        ── БАГ #2 ИСПРАВЛЕН (часть 1): параллельные R1-вызовы ────────────
        Было: for agent in self._agents: agent.initial_vote(ctx) → seq 50-150s
        Стало: ThreadPoolExecutor → все 7 агентов опрашиваются одновременно
        ──────────────────────────────────────────────────────────────────
        """
        votes  = [None] * len(self._agents)
        errors = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=7) as executor:
            future_to_idx = {
                executor.submit(agent.initial_vote, ctx): i
                for i, agent in enumerate(self._agents)
            }
            for future in concurrent.futures.as_completed(future_to_idx):
                i     = future_to_idx[future]
                agent = self._agents[i]
                try:
                    votes[i] = future.result(timeout=GPT_TIMEOUT + 5)
                except Exception as e:
                    errors[i] = str(e)
                    votes[i]  = AgentVoice(
                        name=agent.NAME, label=agent.LABEL,
                        signal="WAIT", confidence=0,
                        reasoning=str(e)[:80], round_num=1,
                    )

        for i, v in enumerate(votes):
            icon = "🟢" if v.signal == "BUY" else ("🔴" if v.signal == "SELL" else "⚪")
            err  = f" [ERROR: {errors[i][:40]}]" if i in errors else ""
            print(f"  │  {icon} {self._agents[i].LABEL}: {v.signal} ({v.confidence}/10) | {v.reasoning[:55]}{err}")

        return votes

    def _round2(self, ctx: str, r1_votes: List[AgentVoice]) -> List[AgentVoice]:
        """
        ── БАГ #2 ИСПРАВЛЕН (часть 2): параллельные R2-дебаты ────────────
        ANTI-ECHO: направление заблокировано после R1 (устраняет эффект толпы).
        ──────────────────────────────────────────────────────────────────
        """
        r2_votes = [None] * len(self._agents)

        def _debate(i, agent, others_r1):
            others = [v for j, v in enumerate(r1_votes) if j != i]
            try:
                return i, agent.debate_vote(ctx, others), None
            except Exception as e:
                return i, r1_votes[i], str(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=7) as executor:
            futures = [
                executor.submit(_debate, i, agent, r1_votes)
                for i, agent in enumerate(self._agents)
            ]
            for future in concurrent.futures.as_completed(futures):
                i, v2, err = future.result()
                original   = r1_votes[i].signal

                # ANTI-ECHO: блокируем смену направления
                if v2.signal != original and original != "WAIT":
                    v2.signal = original
                    others = [v for j, v in enumerate(r1_votes) if j != i]
                    others_maj = max(
                        {"BUY", "SELL", "WAIT"},
                        key=lambda s: sum(1 for o in others if o.signal == s),
                    )
                    if others_maj != original:
                        v2.confidence = max(1, r1_votes[i].confidence - 1)
                    note = f" [R2-LOCKED:{original}→conf:{v2.confidence}]"
                else:
                    note = ""

                r2_votes[i] = v2
                ch = (
                    f" [conf:{r1_votes[i].confidence}→{v2.confidence}]"
                    if v2.confidence != r1_votes[i].confidence else ""
                )
                err_str = f" [ERR: {err[:30]}]" if err else ""
                print(f"  │  {self._agents[i].LABEL}: {v2.signal} ({v2.confidence}/10){ch}{note}{err_str}")

        return r2_votes

    def _round3_veto(
        self,
        votes:       List[AgentVoice],
        news_events: list,
        corr_buy:    int,
        corr_sell:   int,
        spread:      float,
    ) -> tuple:
        from config import MAX_SPREAD_PIPS, CLOSE_BEFORE_NEWS_MINUTES

        if news_events:
            names = ", ".join(e.get("name", "?") for e in news_events[:3])
            return "SENTINEL", f"Новости <{CLOSE_BEFORE_NEWS_MINUTES}min: {names}"

        if spread > MAX_SPREAD_PIPS * 3:
            return "SPREAD_GUARD", f"Спред {spread:.1f}п > {MAX_SPREAD_PIPS*3:.0f}п"

        majority = self._majority_signal(votes)
        if majority == "BUY"  and corr_sell > corr_buy  + 6:
            return "CORRELATOR", f"Корреляции против BUY (S={corr_sell} B={corr_buy})"
        if majority == "SELL" and corr_buy  > corr_sell + 6:
            return "CORRELATOR", f"Корреляции против SELL (B={corr_buy} S={corr_sell})"

        return "", ""

    def _round4_verdict(
        self,
        r1_votes, r2_votes,
        block_by, block_reason,
        corr_buy, corr_sell, corr_summary,
        news_clear, news_detail,
        price, atr, balance,
    ) -> CouncilDecision:

        active        = r2_votes if r2_votes else r1_votes
        majority      = self._majority_signal(active)
        matching      = [v for v in active if v.signal == majority]
        consensus_pct = len(matching) / len(active) * 100 if active else 0
        avg_conf      = sum(v.confidence for v in matching) / len(matching) if matching else 0

        corr_adj = 0
        if majority == "BUY":
            if corr_buy  > corr_sell + 2: corr_adj = +1
            elif corr_sell > corr_buy + 2: corr_adj = -1
        elif majority == "SELL":
            if corr_sell > corr_buy  + 2: corr_adj = +1
            elif corr_buy  > corr_sell + 2: corr_adj = -1

        final_conf = max(1, min(10, int(avg_conf) + corr_adj))

        # 7 агентов → порог 57% (4/7)
        if block_by:
            final_signal, final_conf = "WAIT", 0
        elif consensus_pct < 57 or final_conf < MIN_CONFIDENCE:
            final_signal = "WAIT"
        else:
            final_signal = majority

        sl = tp = lot = 0.0
        if final_signal in ("BUY", "SELL") and atr > 0:
            safe_atr  = min(atr, MAX_ATR_VALUE)  # ← из config (БАГ #13)
            sl_dist   = safe_atr * 1.5
            tp_dist   = safe_atr * 2.5
            sl_points = sl_dist / 0.00001

            if final_signal == "BUY":
                sl = round(price - sl_dist, 5)
                tp = round(price + tp_dist, 5)
            else:
                sl = round(price + sl_dist, 5)
                tp = round(price - tp_dist, 5)

            lot = calculate_institutional_lot(balance, sl_points)

        return CouncilDecision(
            signal=final_signal,
            confidence=final_conf,
            votes=r1_votes,
            debate_votes=r2_votes,
            blocked_by=block_by,
            block_reason=block_reason,
            corr_adj=corr_adj,
            corr_summary=corr_summary[:60],
            news_clear=news_clear,
            news_detail=news_detail[:60],
            sl=sl, tp=tp, lot=lot,
            price=price,
            session_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            consensus_pct=consensus_pct,
        )

    def _log_decision(self, decision: CouncilDecision):
        try:
            os.makedirs("logs", exist_ok=True)
            path = os.path.join("logs", f"{datetime.now().strftime('%Y-%m-%d')}_council.jsonl")
            with open(path, "a", encoding="utf-8") as f:
                json.dump({
                    "time":       decision.session_time,
                    "signal":     decision.signal,
                    "confidence": decision.confidence,
                    "consensus":  decision.consensus_pct,
                    "votes":      [asdict(v) for v in decision.votes],
                    "debate":     [asdict(v) for v in decision.debate_votes],
                    "sl":         decision.sl,
                    "tp":         decision.tp,
                    "lot":        decision.lot,
                }, f, ensure_ascii=False)
                f.write("\n")
        except Exception as e:
            print(f"[Council] Log error: {e}")

    @staticmethod
    def _majority_signal(votes: List[AgentVoice]) -> str:
        counts = {"BUY": 0, "SELL": 0, "WAIT": 0}
        for v in votes:
            counts[v.signal if v.signal in counts else "WAIT"] += 1
        return max(counts, key=counts.get)


# ─────────────────────────────────────────
#  TELEGRAM
# ─────────────────────────────────────────

def send_telegram(text: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        import urllib.request, urllib.parse
        url  = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        data = urllib.parse.urlencode({
            "chat_id":    TELEGRAM_CHAT_ID,
            "text":       text,
            "parse_mode": "Markdown",
        }).encode()
        urllib.request.urlopen(url, data=data, timeout=10)
    except Exception as e:
        print(f"[Telegram] Error: {e}")


# ─────────────────────────────────────────
#  LAZY SINGLETON (БАГ #6 ИСПРАВЛЕН)
# ─────────────────────────────────────────
#
# Было: council = Council()  ← выполнялось при import council
# Это создавало 7 LLM-инстансов при старте, даже если API-ключ не задан.
# Падение выглядело как "не запускается" без понятной причины.
#
# Стало: get_council() — объект создаётся только при первом вызове.
# В pro_auto_trade_pc.py: from council import get_council
#                          council = get_council()

_council_instance: Optional[Council] = None


def get_council() -> Council:
    """Возвращает singleton Council. Создаётся при первом вызове."""
    global _council_instance
    if _council_instance is None:
        _council_instance = Council()
    return _council_instance
