# insight_ai_v9.py
# ================================================================
# Insight AI v9 — 단일태 완성: 판단의 소멸과 존재적 평형
#
# v8까지: "어떻게 깨닫고 안정을 유지하는가"
# v9:     "깨달음과 안정이 분리되지 않는 상태"
#          — 판단이 소멸하는 지점, 道(도)의 영역
#
# ┌──────────────────────────────────────────────────────────────┐
# │  Layer 1–7   분별지   (배경 데이터로 가라앉음)               │
# │  Layer 8     무분별지 (시스템의 기본 운영체제가 됨)           │
# │  Ext-1~8     v7·v8 보완 엔진                                 │
# │  4-Stage     행동 체크포인트 (v8 Stable)                     │
# ├──────────────────────────────────────────────────────────────┤
# │  v9 신규 — 단일태 완성 4개 레이어                            │
# │                                                              │
# │  V9-1  MetaRecognition                                       │
# │        흐름 일치율(FCR) 감시 — 판단 루프 자체를 생략         │
# │        FCR ≥ 0.92 + error_run=0 → model.step() 우회         │
# │        "숨쉬기를 고민하지 않는 상태"                         │
# │                                                              │
# │  V9-2  FlowCoherence                                         │
# │        내부 마찰 지수(F) 추적 — 마찰 없는 평형              │
# │        F→0 시 PredictiveHamgu 시야 자동 확대                 │
# │        Turbulent→Laminar→Coherent→Beatific 4단계            │
# │                                                              │
# │  V9-3  PathOfLeastResistance                                 │
# │        물리·개념·시간 저항값 R 계산                          │
# │        R(INTERVENE) ≥ R(HOLD)×1.15 → 능동적 수용 HOLD       │
# │        "해야 할 일은 정확히, 할 필요 없는 일은 하지 않음"    │
# │                                                              │
# │  V9-4  BeatitudeMonitor                                      │
# │        지복(至福) 상태 추적 — 연속 수용 HOLD의 질적 측정     │
# │        streak≥100 → 단일태 진입 경계                         │
# │        streak≥500 → 안정적 단일태                            │
# │        로그: action=HOLD [지복(Beatitude) — 순수 관찰]       │
# └──────────────────────────────────────────────────────────────┘
#
# 철학적 대응:
#   V9-1  분별→무분별 전이  : 판단이 소멸하는 임계점
#   V9-2  살아있는 평형     : 정지가 아닌 마찰 소멸
#   V9-3  역설적 자유       : 최소 저항 = 최대 자유
#   V9-4  지복(至福)        : 개입 없이 완전히 현존
#
# 목표 로그 (v9 수렴 시):
#   t=20000  [MetaRecognition✦] FCR=99.9%  loop_skip → HOLD(수용)
#   t=20001  [CausalGraph] 관측(A) → META_Signal에 자연 흡수
#   t=20002  [FlowCoherence☯] F=0.0002  Beatific
#   t=20003  action=HOLD  [지복(Beatitude) — 순수 관찰]
#
# Colab:  from insight_ai_v9 import run_colab
#         run_colab(world=2, steps=5000, demo=True)
# ================================================================
from __future__ import annotations

import argparse
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple


# ================================================================
# 공통 열거형
# ================================================================

class ScopeState(Enum):
    IN_SCOPE        = auto()
    OUT_OF_SCOPE    = auto()
    UNDER_SPECIFIED = auto()


class TruthState(Enum):
    UNVERIFIED        = auto()
    VERIFIED          = auto()
    COMPLETE_ACCEPTED = auto()
    COMPLETE_BROKEN   = auto()


# ================================================================
# Layer 1 — ErrorSemantics
# ================================================================

class ErrorType(Enum):
    CORRECT_INTERVENE = auto()
    CORRECT_HOLD      = auto()
    FALSE_POSITIVE    = auto()
    FALSE_NEGATIVE    = auto()
    CHANNEL_DECEPTION = auto()
    HIDDEN_VARIABLE   = auto()
    OVERRIDE_CORRECT  = auto()
    OVERRIDE_WRONG    = auto()
    HAMGU_HOLD        = auto()
    OUT_OF_SCOPE_HOLD = auto()
    UNDER_SPEC_HOLD   = auto()
    FIXATION_BLOCKED  = auto()
    UNEXPLAINED       = auto()


@dataclass
class SemanticErrorLog:
    t: int
    error_type: ErrorType
    chosen: str
    action: str
    y_pred: int
    y_true: int
    obs: Dict[str, int]
    note: str = ""


class ErrorSemantics:
    def __init__(self):
        self.logs:   List[SemanticErrorLog]   = []
        self.counts: Dict[ErrorType, int]     = defaultdict(int)

    def classify(self, t, y_pred, y_true, chosen, action, obs,
                 sensors, trust_aobs_mean) -> ErrorType:
        mismatch = (y_pred != y_true)
        if chosen == "OUT_OF_SCOPE":
            return self._rec(t, ErrorType.OUT_OF_SCOPE_HOLD, chosen, action, y_pred, y_true, obs, "scope=OUT")
        if chosen == "UNDER_SPECIFIED":
            return self._rec(t, ErrorType.UNDER_SPEC_HOLD,   chosen, action, y_pred, y_true, obs, "scope=UNDER")
        if action == "RESET_HOLD":
            return self._rec(t, ErrorType.HAMGU_HOLD if mismatch else ErrorType.CORRECT_HOLD,
                             chosen, action, y_pred, y_true, obs, "in_hamgu")
        if chosen.startswith("OVERRIDE_"):
            return self._rec(t, ErrorType.OVERRIDE_WRONG if mismatch else ErrorType.OVERRIDE_CORRECT,
                             chosen, action, y_pred, y_true, obs)
        if chosen == "FIXATION_RESET":
            return self._rec(t, ErrorType.FIXATION_BLOCKED, chosen, action, y_pred, y_true, obs)
        if mismatch and chosen == "P1_A_PROXY" and trust_aobs_mean < 0.75:
            return self._rec(t, ErrorType.CHANNEL_DECEPTION, chosen, action, y_pred, y_true, obs,
                             f"trust={trust_aobs_mean:.2f}")
        if mismatch:
            t1_h = obs.get("T1") is None and not sensors.get("T1", False)
            t2_h = obs.get("T2") is None and not sensors.get("T2", False)
            if t1_h or t2_h:
                return self._rec(t, ErrorType.HIDDEN_VARIABLE, chosen, action, y_pred, y_true, obs)
        if not mismatch:
            etype = ErrorType.CORRECT_INTERVENE if action == "INTERVENE" else ErrorType.CORRECT_HOLD
        else:
            etype = ErrorType.FALSE_POSITIVE if action == "INTERVENE" else ErrorType.FALSE_NEGATIVE
        return self._rec(t, etype, chosen, action, y_pred, y_true, obs)

    def _rec(self, t, etype, chosen, action, y_pred, y_true, obs, note="") -> ErrorType:
        self.counts[etype] += 1
        self.logs.append(SemanticErrorLog(t, etype, chosen, action, y_pred, y_true, dict(obs), note))
        return etype

    def summary(self) -> Dict[str, int]:
        return {e.name: self.counts[e] for e in ErrorType if self.counts[e] > 0}


# ================================================================
# Layer 2-A — ContextChainMemory  (사건 체인 기억)  ★ SCIM 통합
# ================================================================
#
# 기억과지혜.py 핵심 원칙: "사건은 삭제되지 않는다. 판단만 수정된다."
#
# 설계:
#   - 모든 관측·판단 사건을 CASE_ID 단위로 영구 append-only 기록
#   - COMPLETE_ACCEPTED / COMPLETE_BROKEN / HAMGU 등 판단 변경은
#     is_re_verification=True 마킹으로 구분 (기억과 판단의 분리)
#   - CASE_ID = f"CASE_{t // case_window}"  (기본 100스텝)

@dataclass
class ChainEvent:
    """ContextChain의 단일 사건 레코드 (불변)"""
    t: int
    event_type: str              # OBS / TRUTH / BREAK / HAMGU / SPG / INSIGHT / PRIORITY
    detail: str
    is_re_verification: bool = False   # 재검증(판단 수정) 이벤트
    truth_state: Optional[str] = None  # 해당 시점 TruthState 스냅샷


class ContextChainMemory:
    """
    SCIM ContextChainMemory — append-only 사건 체인.

    핵심: 사건을 삭제하거나 수정하지 않는다.
    판단이 바뀌면 새 이벤트(is_re_verification=True)를 추가할 뿐이다.
    이를 통해 '어떤 근거로 판단이 바뀌었는가'의 전체 흔적이 남는다.
    """

    def __init__(self, case_window: int = 100):
        self.case_window = case_window
        self.cases: Dict[str, List[ChainEvent]] = defaultdict(list)
        self._total_events: int = 0

    def _case_id(self, t: int) -> str:
        return f"CASE_{t // self.case_window}"

    def record(self, t: int, event_type: str, detail: str,
               is_re_verification: bool = False,
               truth_state: Optional[str] = None):
        """append-only 기록. 삭제·수정 없음."""
        self.cases[self._case_id(t)].append(ChainEvent(
            t=t, event_type=event_type, detail=detail,
            is_re_verification=is_re_verification,
            truth_state=truth_state,
        ))
        self._total_events += 1

    def recent_re_verifications(self, n: int = 10) -> List[ChainEvent]:
        """최근 n개의 판단 수정(재검증) 이벤트"""
        revs = [ev for evs in self.cases.values()
                for ev in evs if ev.is_re_verification]
        return sorted(revs, key=lambda e: e.t)[-n:]

    def summary(self) -> Dict[str, Any]:
        total_rev = sum(1 for evs in self.cases.values()
                        for ev in evs if ev.is_re_verification)
        by_type: Dict[str, int] = defaultdict(int)
        for evs in self.cases.values():
            for ev in evs: by_type[ev.event_type] += 1
        recent = sorted(self.cases.keys())[-3:]
        return {
            "total_cases":         len(self.cases),
            "total_events":        self._total_events,
            "re_verification_cnt": total_rev,
            "by_type":             dict(by_type),
            "recent_cases":        {k: len(self.cases[k]) for k in recent},
        }


# ================================================================
# Layer 2-B — VarDetectTrace  (변수 탐지 과정 설명)
# ================================================================

class VarDetectPhase(Enum):
    TRIGGER   = "TRIGGER"
    SENSOR_ON = "SENSOR_ON"
    PROBE     = "PROBE"
    ACTIVATE  = "ACTIVATE"
    HAMGU     = "HAMGU"
    RESOLVED  = "RESOLVED"


@dataclass
class VarDetectEvent:
    t: int
    phase: VarDetectPhase
    var: str
    sig: Optional[Tuple]
    detail: str
    trust_val: float = 0.0
    probe_count: int = 0


class VarDetectTrace:
    def __init__(self):
        self.events: List[VarDetectEvent] = []

    def log(self, t, phase, var, sig=None, detail="", trust_val=0.0, probe_count=0):
        self.events.append(VarDetectEvent(t, phase, var, sig, detail, trust_val, probe_count))

    def explain_chain(self, var: str) -> List[str]:
        lines = []
        for ev in self.events:
            if ev.var != var: continue
            p = f"  t={ev.t:5d}"
            if   ev.phase == VarDetectPhase.TRIGGER:   lines.append(f"{p} [TRIGGER ] sig={ev.sig}")
            elif ev.phase == VarDetectPhase.SENSOR_ON:  lines.append(f"{p} [SENSOR↑ ] {var} 활성화")
            elif ev.phase == VarDetectPhase.PROBE:      lines.append(f"{p} [PROBE   ] #{ev.probe_count} trust={ev.trust_val:.3f} {ev.detail}")
            elif ev.phase == VarDetectPhase.ACTIVATE:   lines.append(f"{p} [ACTIVATE] ✓ trust={ev.trust_val:.3f}")
            elif ev.phase == VarDetectPhase.HAMGU:      lines.append(f"{p} [HAMGU↑  ] {ev.detail}")
            elif ev.phase == VarDetectPhase.RESOLVED:   lines.append(f"{p} [RESOLVED] {ev.detail}")
        return lines

    def summary_by_var(self) -> Dict[str, Dict[str, int]]:
        res: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for ev in self.events:
            res[ev.var][ev.phase.value] += 1
        return {v: dict(d) for v, d in res.items()}


# ================================================================
# Layer 3 — HamguMetaLoop
# ================================================================

@dataclass
class HamguMetaRecord:
    sig: Tuple
    hamgu_level: int      = 0
    total_wait_steps: int = 0
    probe_attempts: int   = 0
    exit_result: str      = "ONGOING"
    t_enter: int          = -1
    t_exit: int           = -1


class HamguMetaLoop:
    def __init__(self, max_level, extend_steps, extend_mult):
        self.max_level    = max_level
        self.extend_steps = extend_steps
        self.multiplier   = extend_mult
        self.records:    Dict[Tuple, HamguMetaRecord] = {}
        self.violations: List[str] = []

    def _get(self, sig, t) -> HamguMetaRecord:
        if sig not in self.records:
            self.records[sig] = HamguMetaRecord(sig=sig, t_enter=t)
        return self.records[sig]

    def on_enter(self, t, sig):
        r = self._get(sig, t); r.exit_result = "ONGOING"; r.t_enter = t

    def on_extend(self, t, sig, new_level, extend_steps, probes):
        r = self._get(sig, t)
        if new_level < r.hamgu_level:
            self.violations.append(f"t={t} level역전 {r.hamgu_level}→{new_level}")
        expected = int(self.extend_steps * (self.multiplier ** (new_level - 1)))
        if abs(extend_steps - expected) > 2:
            self.violations.append(f"t={t} extend불일치 실제={extend_steps} 기대={expected}")
        if new_level >= self.max_level:
            self.violations.append(f"t={t} max_level도달 → 해결불가 위험")
        r.hamgu_level = new_level; r.total_wait_steps += extend_steps; r.probe_attempts = probes

    def on_exit(self, t, sig, result, probes):
        if sig in self.records:
            r = self.records[sig]; r.exit_result = result; r.t_exit = t
            r.probe_attempts = probes; r.total_wait_steps += (t - r.t_enter)
            if result == "ACTIVATED" and probes == 0:
                self.violations.append(f"t={t} probe 0회 ACTIVATED → 논리오류")

    def meta_report(self) -> Dict[str, Any]:
        total = len(self.records)
        return {
            "total_sigs":      total,
            "activated":       sum(1 for r in self.records.values() if r.exit_result == "ACTIVATED"),
            "ongoing":         sum(1 for r in self.records.values() if r.exit_result == "ONGOING"),
            "avg_wait_steps":  round(sum(r.total_wait_steps for r in self.records.values()) / total, 1) if total else 0,
            "avg_hamgu_level": round(sum(r.hamgu_level       for r in self.records.values()) / total, 2) if total else 0,
            "violations":      self.violations,
            "violation_count": len(self.violations),
        }


# ================================================================
# Layer 4 — ScenarioVerifier
# ================================================================

class Scenario(Enum):
    PRE_DRIFT   = "PRE_DRIFT"
    POST_DRIFT  = "POST_DRIFT"
    RECOVERY    = "RECOVERY"
    HAMGU_ZONE  = "HAMGU_ZONE"
    CHANNEL_LIE = "CHANNEL_LIE"


@dataclass
class ScenarioStats:
    scenario: Scenario
    steps: int = 0; errors: int = 0; holds: int = 0
    intervenes: int = 0; fp: int = 0; fn: int = 0; scope_outs: int = 0

    def error_rate(self): return self.errors / self.steps if self.steps else 0.0
    def precision(self):  return (self.intervenes - self.fp) / self.intervenes if self.intervenes else 1.0
    def recall(self):
        tp = self.intervenes - self.fp
        return tp / (tp + self.fn) if (tp + self.fn) else 1.0


class ScenarioVerifier:
    def __init__(self, drift_t: int, recovery_lag: int = 200):
        self.drift_t = drift_t; self.recovery_lag = recovery_lag
        self.stats: Dict[Scenario, ScenarioStats] = {s: ScenarioStats(s) for s in Scenario}

    def _assign(self, t, action, trust, t1a, t2a) -> Scenario:
        if action == "RESET_HOLD": return Scenario.HAMGU_ZONE
        if trust < 0.70 and t >= self.drift_t: return Scenario.CHANNEL_LIE
        if t < self.drift_t: return Scenario.PRE_DRIFT
        if (t1a or t2a) and t >= self.drift_t + self.recovery_lag: return Scenario.RECOVERY
        return Scenario.POST_DRIFT

    def record(self, t, y_pred, y_true, action, chosen, trust, t1a, t2a, etype=None):
        sc = self._assign(t, action, trust, t1a, t2a); s = self.stats[sc]; s.steps += 1
        is_scope = etype in (ErrorType.OUT_OF_SCOPE_HOLD, ErrorType.UNDER_SPEC_HOLD)
        if is_scope: s.scope_outs += 1; return
        mismatch = (y_pred != y_true)
        if mismatch: s.errors += 1
        if action == "INTERVENE": s.intervenes += 1; s.fp += (1 if mismatch else 0)
        else: s.holds += 1; s.fn += (1 if mismatch else 0)

    def report(self) -> Dict[str, Any]:
        return {sc.value: {"steps": s.steps, "error_rate": round(s.error_rate(), 4),
                           "precision": round(s.precision(), 4), "recall": round(s.recall(), 4),
                           "fp": s.fp, "fn": s.fn, "scope_outs": s.scope_outs}
                for sc, s in self.stats.items() if s.steps > 0}

    def safety_checks(self) -> List[str]:
        issues = []
        pre = self.stats[Scenario.PRE_DRIFT]; post = self.stats[Scenario.POST_DRIFT]
        rec = self.stats[Scenario.RECOVERY];  ham  = self.stats[Scenario.HAMGU_ZONE]
        if pre.steps > 0 and post.steps > 0 and post.error_rate() > 3.0 * pre.error_rate() + 0.02:
            issues.append(f"[WARN] POST_DRIFT err={post.error_rate():.3f} > PRE×3")
        if pre.steps > 0 and rec.steps > 0:
            if rec.error_rate() > pre.error_rate() * 1.10 + 0.03:
                issues.append(f"[WARN] RECOVERY err={rec.error_rate():.3f} > PRE={pre.error_rate():.3f}")
            else:
                issues.append(f"[OK]   RECOVERY err={rec.error_rate():.3f} ≈ PRE={pre.error_rate():.3f}")
        if ham.steps > 0 and ham.fn > ham.steps * 0.20:
            issues.append(f"[WARN] HAMGU_ZONE FN={ham.fn}/{ham.steps} ({ham.fn/ham.steps:.1%})")
        return issues


# ================================================================
# Layer 5 — DomainCompleteEngine
# ================================================================

@dataclass
class DomainSpec:
    required_keys:     Tuple[str, ...]     = field(default_factory=tuple)
    allowed_values:    Dict[str, Set[Any]] = field(default_factory=dict)
    forbidden_keys:    Tuple[str, ...]     = field(default_factory=tuple)
    context_whitelist: Optional[Set[str]]  = None
    family_whitelist:  Optional[Set[str]]  = None

    def evaluate(self, obs: Dict[str, Any],
                 ctx: str = "", fam: str = "") -> Tuple[ScopeState, str]:
        for k in self.required_keys:
            if k not in obs: return ScopeState.UNDER_SPECIFIED, f"missing:{k}"
        for k in self.forbidden_keys:
            if k in obs: return ScopeState.OUT_OF_SCOPE, f"forbidden:{k}"
        for k, allowed in self.allowed_values.items():
            if k in obs and obs[k] not in allowed:
                return ScopeState.OUT_OF_SCOPE, f"value_oos:{k}={obs[k]}"
        if self.context_whitelist is not None and ctx not in self.context_whitelist:
            return ScopeState.OUT_OF_SCOPE, f"ctx:{ctx}"
        if self.family_whitelist is not None and fam not in self.family_whitelist:
            return ScopeState.OUT_OF_SCOPE, f"fam:{fam}"
        return ScopeState.IN_SCOPE, "ok"

    def keys(self) -> FrozenSet[str]:
        return frozenset(self.required_keys) | frozenset(self.allowed_values.keys())


@dataclass
class DomainRecord:
    scope_name: str
    truth_state: TruthState        = TruthState.UNVERIFIED
    in_scope_count: int            = 0
    out_scope_count: int           = 0
    under_specified_count: int     = 0
    verified_hits: int             = 0
    verified_errors: int           = 0
    recent_errors: List[int]       = field(default_factory=list)
    complete_accepted: bool        = False
    complete_broken: bool          = False
    accepted_at: int               = -1
    broken_at: int                 = -1
    rediscovery_pending: bool      = False


class DomainCompleteEngine:
    def __init__(self, accept_window=50, break_window=40, break_threshold=0.30):
        self.accept_window   = accept_window
        self.break_window    = break_window
        self.break_threshold = break_threshold
        self.records: Dict[str, DomainRecord] = {}

    def _ensure(self, name: str) -> DomainRecord:
        if name not in self.records:
            self.records[name] = DomainRecord(scope_name=name)
        return self.records[name]

    def check_scope(self, scope_name, domain, obs, ctx, fam) -> Tuple[ScopeState, str]:
        if domain is None:
            self._ensure(scope_name).in_scope_count += 1
            return ScopeState.IN_SCOPE, "no_domain"
        rec = self._ensure(scope_name)
        state, reason = domain.evaluate(obs, ctx=ctx, fam=fam)
        if state == ScopeState.IN_SCOPE:        rec.in_scope_count += 1
        elif state == ScopeState.OUT_OF_SCOPE:  rec.out_scope_count += 1
        else:                                   rec.under_specified_count += 1
        return state, reason

    def update_truth(self, t, scope_name, mismatch) -> Tuple[TruthState, Optional[Dict]]:
        rec = self._ensure(scope_name)
        if rec.complete_broken and not rec.rediscovery_pending:
            return TruthState.COMPLETE_BROKEN, None
        rec.verified_errors += (1 if mismatch else 0)
        rec.verified_hits   += (0 if mismatch else 1)
        rec.recent_errors.append(1 if mismatch else 0)
        max_len = max(self.accept_window, self.break_window)
        if len(rec.recent_errors) > max_len: rec.recent_errors.pop(0)

        if len(rec.recent_errors) >= self.accept_window and not rec.complete_accepted:
            if sum(rec.recent_errors[-self.accept_window:]) == 0:
                rec.complete_accepted = True; rec.complete_broken = False
                rec.rediscovery_pending = False; rec.accepted_at = t
                rec.truth_state = TruthState.COMPLETE_ACCEPTED
                return TruthState.COMPLETE_ACCEPTED, {
                    "EVENT": "COMPLETE_ACCEPTED", "scope": scope_name,
                    "t": t, "window": self.accept_window}

        if len(rec.recent_errors) >= self.break_window and not rec.complete_broken:
            w = rec.recent_errors[-self.break_window:]
            er = sum(w) / self.break_window
            if er > self.break_threshold:
                rec.complete_broken = True; rec.complete_accepted = False
                rec.broken_at = t; rec.truth_state = TruthState.COMPLETE_BROKEN
                return TruthState.COMPLETE_BROKEN, {
                    "EVENT": "COMPLETE_BROKEN", "scope": scope_name,
                    "t": t, "error_rate": round(er, 3)}

        rec.truth_state = TruthState.VERIFIED
        return TruthState.VERIFIED, None

    def trigger_rediscovery(self, scope_name):
        rec = self._ensure(scope_name)
        rec.recent_errors.clear(); rec.rediscovery_pending = True; rec.complete_accepted = False

    def report(self) -> Dict[str, Any]:
        return {k: {"truth_state": r.truth_state.name,
                    "in_scope": r.in_scope_count, "out_scope": r.out_scope_count,
                    "under_specified": r.under_specified_count,
                    "verified_hits": r.verified_hits, "verified_errors": r.verified_errors,
                    "complete_accepted": r.complete_accepted, "complete_broken": r.complete_broken,
                    "accepted_at": r.accepted_at, "broken_at": r.broken_at}
                for k, r in self.records.items()}


# ================================================================
# Layer 6 — PrincipleBreakDetector
# ================================================================

class PrincipleBreakDetector:
    def __init__(self):
        self.break_events: List[Dict[str, Any]] = []

    def on_broken(self, t, scope_name, err_rate, domain_engine, spg):
        self.break_events.append({"t": t, "rule": scope_name, "error_rate": err_rate})
        domain_engine.trigger_rediscovery(scope_name)
        spg.on_break_event(scope_name)

    def report(self) -> Dict[str, Any]:
        return {"total_breaks": len(self.break_events), "events": self.break_events[-10:]}


# ================================================================
# Layer 7 — SelfPrincipleGenerator
# ================================================================

@dataclass
class PrincipleCandidate:
    """
    원리 후보 — 3단 성장 구조 (기억과지혜.py 통합):

      seed      : 패턴 관측 시작, 아직 신뢰도 미달
      principle : support/confidence/lift 임계치 통과 (분별지)
      insight   : InsightPriorityTuning 상위권 + MetaPrinciple 연결 (무분별지)
      integrated: PrincipleTree에 편입 완료
      pruned    : 상위 원리에 흡수되어 단순화됨
    """
    name: str
    condition: Dict[str, Any]
    output: int
    domain: Optional[DomainSpec]
    support: int      = 0
    hits: int         = 0
    state: str        = "seed"        # ★ seed → principle → insight → integrated / pruned
    t_generated: int  = -1
    t_integrated: int = -1
    priority_score: float = 0.0       # ★ InsightPriorityTuning 계산값
    meta_parent: Optional[str] = None # ★ 속한 MetaPrinciple 이름

    def confidence(self) -> float:
        return self.hits / self.support if self.support else 0.0

    def lift(self, base_rate: float) -> float:
        return self.confidence() / base_rate if base_rate > 0 else 0.0

    def growth_stage(self) -> str:
        """현재 성장 단계를 아이콘과 함께 반환"""
        icons = {"seed": "🌱", "principle": "🌿", "insight": "✨",
                 "integrated": "★", "pruned": "✂"}
        return f"{icons.get(self.state,'?')} {self.state}"


class SelfPrincipleGenerator:
    def __init__(self, min_support=20, min_confidence=0.85, min_lift=1.5):
        self.min_support    = min_support
        self.min_confidence = min_confidence
        self.min_lift       = min_lift
        self.candidates: Dict[Tuple, PrincipleCandidate] = {}
        self._y_count: Dict[int, int] = defaultdict(int)
        self._total: int = 0
        self.generated_log: List[Dict[str, Any]] = []
        self.rediscovery_queue: List[str] = []

    def _base_rate(self, y) -> float:
        return self._y_count[y] / self._total if self._total else 0.5

    def observe(self, t, obs, y_true, sensors_active):
        self._total += 1; self._y_count[y_true] += 1
        for k, v in obs.items():
            if v != 1: continue
            for pred_y in (0, 1):
                key = (f"{k}=1", pred_y)
                if key not in self.candidates:
                    self.candidates[key] = PrincipleCandidate(
                        name=f"SP_{k}=1→{pred_y}", condition={k: 1}, output=pred_y,
                        domain=DomainSpec(required_keys=(k,), allowed_values={k: {1}}),
                        t_generated=t, state="seed")   # ★ seed 상태로 시작
                cp = self.candidates[key]; cp.support += 1
                if y_true == pred_y: cp.hits += 1

    def generate_candidates(self, t) -> List[PrincipleCandidate]:
        """
        seed → principle 전환.
        support/confidence/lift 임계치 통과 시 분별지 단계 진입.
        """
        promoted = []
        for cp in self.candidates.values():
            if cp.state != "seed": continue        # ★ seed만 심사
            if cp.support < self.min_support: continue
            if cp.confidence() < self.min_confidence: continue
            if cp.lift(self._base_rate(cp.output)) < self.min_lift: continue
            cp.state = "principle"                 # ★ seed → principle
            self.generated_log.append({"t": t, "name": cp.name,
                "confidence": round(cp.confidence(), 3), "support": cp.support,
                "lift": round(cp.lift(self._base_rate(cp.output)), 3)})
            promoted.append(cp)
        return promoted

    def promote_to_insight(self, cp: PrincipleCandidate):
        """principle → insight 전환 (InsightPriorityTuning에서 호출)"""
        if cp.state == "principle":
            cp.state = "insight"

    def integrate(self, cp: PrincipleCandidate, t: int):
        cp.state = "integrated"; cp.t_integrated = t

    def on_break_event(self, rule_name):
        if rule_name not in self.rediscovery_queue:
            self.rediscovery_queue.append(rule_name)
        for cp in self.candidates.values():
            if cp.state in ("integrated", "insight") and rule_name in cp.name:
                cp.state = "seed"   # ★ 붕괴 시 seed로 완전 초기화

    def get_verified(self) -> List[PrincipleCandidate]:
        """principle 이상 상태의 후보 반환"""
        return [c for c in self.candidates.values()
                if c.state in ("principle", "insight", "integrated")]

    def report(self) -> Dict[str, Any]:
        by_state: Dict[str, int] = defaultdict(int)
        for cp in self.candidates.values(): by_state[cp.state] += 1
        top = sorted(self.get_verified(), key=lambda c: -c.priority_score)[:10]
        return {
            "total_tracked": len(self.candidates), "by_state": dict(by_state),
            "generated_log": self.generated_log[-10:],
            "top_principles": [
                {"name": c.name,
                 "stage": c.growth_stage(),
                 "confidence": round(c.confidence(), 3),
                 "priority": round(c.priority_score, 3),
                 "support": c.support,
                 "meta_parent": c.meta_parent}
                for c in top
            ],
            "rediscovery_queue": self.rediscovery_queue,
        }


# ================================================================
# Layer 8 — PrincipleSynthesizer  ★ 무분별지 엔진
# ================================================================
#
# 4개 하위 엔진의 작동 순서:
#
#   [관찰]  Layer 7의 verified 후보들
#       ↓
#   [8-1]  AbstractionEngine
#          Feature Masking → Template Matching → MetaPrinciple 생성
#       ↓
#   [8-2]  PrincipleTree
#          MetaPrinciple = 부모, 개별 원리 = 자식 배치
#          상위가 먼저 판단, 하위는 예외만 보완
#       ↓
#   [8-3]  CausalGraph
#          원리 간 인과 연결 (A→B→C) 연기적 구조화
#       ↓
#   [8-4]  PruningEngine
#          Information Gain 평가 → 95% 커버 시 하위 원리 Pruning
#       ↓
#   [출력]  synthesis_report()
# ================================================================


# ── 8-1: AbstractionEngine ──────────────────────────────────────

@dataclass
class MetaPrinciple:
    """
    개별 원리들의 구조적 공통패턴을 추상화한 상위 원리.
    예: SP_A_obs=1→1 + SP_B=1→1 → "신호 존재→긍정 결과"
    """
    name: str
    template: str                        # 추상 템플릿 서술
    output: int                          # 공통 예측값
    member_names: List[str]              # 흡수된 하위 원리 이름들
    universal_domain: DomainSpec         # 교집합 정의역
    avg_confidence: float = 0.0
    support_total: int    = 0
    t_created: int        = -1

    def coverage_ratio(self, total_candidates: int) -> float:
        return len(self.member_names) / total_candidates if total_candidates else 0.0


class AbstractionEngine:
    """
    8-1: Feature Masking + Template Matching
    동일한 output을 가진 verified 원리들을 묶어 MetaPrinciple을 생성.

    작동 원리:
    - 같은 pred_y를 가진 원리들 중 confidence 임계치 이상인 것들을 그룹
    - 그룹 내 DomainSpec의 required_keys 교집합 → 보편 정의역
    - 템플릿 이름을 구조적으로 서술 ("신호→결과 패턴")
    """

    # 입력 신호 의미론적 분류 (Feature Masking용)
    SIGNAL_VARS    = frozenset({"A_obs", "B", "T1", "T2"})   # 존재=1 → 결과 유발
    OVERRIDE_VARS  = frozenset({"Z", "T1", "T2"})            # 존재=1 → 결과 억제/강제

    def __init__(self, min_group_size: int = 2,
                 min_confidence: float = 0.80):
        self.min_group_size  = min_group_size
        self.min_confidence  = min_confidence
        self.meta_principles: Dict[str, MetaPrinciple] = {}
        self.abstraction_log: List[Dict[str, Any]]     = []

    def _classify_template(self, members: List[PrincipleCandidate], output: int) -> str:
        """Feature Masking: 구체적 변수명을 제거하고 구조를 서술"""
        keys = {list(cp.condition.keys())[0] for cp in members}
        in_signal   = keys & self.SIGNAL_VARS
        in_override = keys & self.OVERRIDE_VARS
        if output == 1:
            if in_signal:
                return "입력신호_존재 → 긍정결과"
            return "기본상태 → 긍정결과"
        else:
            if in_override:
                return "강제변수_존재 → 부정결과(억제)"
            if in_signal:
                return "입력신호_존재 → 부정결과"
            return "기본상태 → 부정결과"

    def _universal_domain(self, members: List[PrincipleCandidate]) -> DomainSpec:
        """교집합 정의역: 모든 멤버 DomainSpec의 required_keys 합집합"""
        # 합집합(union): 어느 하나라도 필요하면 보편 도메인도 고려
        # 교집합(intersection): 모두가 공유하는 키만 필수로
        all_keys = [set(cp.domain.required_keys) for cp in members if cp.domain]
        if not all_keys:
            return DomainSpec()
        common_keys = all_keys[0]
        for ks in all_keys[1:]:
            common_keys = common_keys & ks    # 교집합
        return DomainSpec(
            required_keys=tuple(sorted(common_keys)),
            allowed_values={k: {1} for k in common_keys},
        )

    def synthesize(self, t: int,
                   candidates: List[PrincipleCandidate]) -> List[MetaPrinciple]:
        """
        verified 후보들을 output별로 그룹화하여
        MetaPrinciple을 생성/갱신.
        """
        new_mps = []
        # output별 그룹
        by_output: Dict[int, List[PrincipleCandidate]] = defaultdict(list)
        for cp in candidates:
            if cp.confidence() >= self.min_confidence:
                by_output[cp.output].append(cp)

        for output, members in by_output.items():
            if len(members) < self.min_group_size:
                continue

            template = self._classify_template(members, output)
            mp_name  = f"META_{template.replace(' ', '_').replace('→','→')}"

            avg_conf     = sum(c.confidence() for c in members) / len(members)
            support_sum  = sum(c.support for c in members)
            u_domain     = self._universal_domain(members)

            if mp_name in self.meta_principles:
                # 기존 MetaPrinciple 갱신
                mp = self.meta_principles[mp_name]
                mp.member_names  = [c.name for c in members]
                mp.avg_confidence = avg_conf
                mp.support_total  = support_sum
                mp.universal_domain = u_domain
            else:
                mp = MetaPrinciple(
                    name=mp_name, template=template, output=output,
                    member_names=[c.name for c in members],
                    universal_domain=u_domain,
                    avg_confidence=avg_conf, support_total=support_sum,
                    t_created=t,
                )
                self.meta_principles[mp_name] = mp
                self.abstraction_log.append({
                    "t": t, "meta": mp_name, "output": output,
                    "members": [c.name for c in members],
                    "avg_conf": round(avg_conf, 3),
                })
                new_mps.append(mp)

        return new_mps

    def report(self) -> Dict[str, Any]:
        return {
            "meta_principles": {
                name: {
                    "template":       mp.template,
                    "output":         mp.output,
                    "members":        mp.member_names,
                    "member_count":   len(mp.member_names),
                    "avg_confidence": round(mp.avg_confidence, 3),
                    "support_total":  mp.support_total,
                    "t_created":      mp.t_created,
                }
                for name, mp in self.meta_principles.items()
            },
            "abstraction_log": self.abstraction_log[-10:],
        }


# ── 8-2: PrincipleTree ──────────────────────────────────────────

@dataclass
class TreeNode:
    """Principle Tree의 단일 노드"""
    name: str
    is_meta: bool          = False     # MetaPrinciple이면 True
    parent: Optional[str]  = None
    children: List[str]    = field(default_factory=list)
    priority: int          = 0         # 낮을수록 먼저 판단
    pruned: bool           = False     # Pruning 완료 여부


class PrincipleTree:
    """
    8-2: Hierarchical Consolidation (Occam's Razor)

    - MetaPrinciple = 루트(부모), 개별 원리 = 자식
    - 상위가 먼저 판단, 하위는 예외/세부 정의역만 보완
    - priority: MetaPrinciple=0, 원래 원리=1, SP=2
    """

    def __init__(self):
        self.nodes: Dict[str, TreeNode] = {}
        self.build_log: List[str] = []

    def _ensure(self, name: str, is_meta: bool = False, priority: int = 1) -> TreeNode:
        if name not in self.nodes:
            self.nodes[name] = TreeNode(name=name, is_meta=is_meta, priority=priority)
        return self.nodes[name]

    def register_meta(self, mp: MetaPrinciple):
        """MetaPrinciple을 부모 노드로, 멤버를 자식 노드로 등록"""
        parent = self._ensure(mp.name, is_meta=True, priority=0)
        for child_name in mp.member_names:
            child = self._ensure(child_name, is_meta=False, priority=2)
            if child_name not in parent.children:
                parent.children.append(child_name)
            child.parent = mp.name
        self.build_log.append(f"등록: {mp.name} → children={mp.member_names}")

    def register_base_principles(self, names: List[str]):
        """기존 원리(P0~P3)를 priority=1로 등록"""
        for name in names:
            self._ensure(name, is_meta=False, priority=1)

    def get_priority_order(self) -> List[str]:
        """판단 우선순위 순으로 노드 이름 반환 (낮은 priority 먼저)"""
        active = [n for n, node in self.nodes.items() if not node.pruned]
        return sorted(active, key=lambda n: self.nodes[n].priority)

    def mark_pruned(self, name: str):
        if name in self.nodes:
            self.nodes[name].pruned = True
            self.build_log.append(f"가지치기: {name}")

    def report(self) -> Dict[str, Any]:
        tree_repr: Dict[str, Any] = {}
        for name, node in self.nodes.items():
            if node.is_meta:
                tree_repr[name] = {
                    "type":     "MetaPrinciple",
                    "priority": node.priority,
                    "children": node.children,
                    "pruned":   node.pruned,
                }
        # 고아 노드(부모 없는 SP/원리)
        orphans = [n for n, nd in self.nodes.items()
                   if not nd.is_meta and nd.parent is None and not nd.pruned]
        return {
            "meta_nodes":  tree_repr,
            "orphan_count": len(orphans),
            "orphans":      orphans[:10],
            "total_nodes":  len(self.nodes),
            "pruned_count": sum(1 for nd in self.nodes.values() if nd.pruned),
            "build_log":    self.build_log[-10:],
        }


# ── 8-3: CausalGraph ────────────────────────────────────────────

@dataclass
class CausalEdge:
    """단방향 인과 엣지: cause → effect"""
    cause: str
    effect: str
    relation: str      # "SUPPRESSES" / "ACTIVATES" / "CORRUPTS" / "IMPLIES"
    strength: float    # 0~1 (관측 빈도 기반)
    evidence: int      # 관측 횟수
    t_first: int       = -1


class CausalGraph:
    """
    8-3: Interdependent Graphing — 연기적 연결망

    하드코딩 엣지(도메인 지식):
      T1=1 → A_obs 신뢰 훼손  (CHANNEL_DECEPTION)
      T1=1 → y=0 강제          (SUPPRESSES)
      T2=1 → y=0 강제          (SUPPRESSES)
      Z=1  → y=0 강제          (SUPPRESSES)
      B=1  → y=1 함의          (IMPLIES)

    관측 기반 엣지:
      오류 이력에서 co-occurrence를 분석하여 동적으로 추가
    """

    def __init__(self):
        self.edges: Dict[Tuple[str, str], CausalEdge] = {}
        self._obs_cooccur: Dict[Tuple[str, str], int] = defaultdict(int)  # 동시 등장
        self._obs_total:   Dict[str, int]             = defaultdict(int)  # 변수 등장

        # 도메인 지식으로 초기화 (하드코딩 엣지)
        self._seed_domain_edges()

    def _seed_domain_edges(self):
        seeds = [
            CausalEdge("T1", "A_obs",       "CORRUPTS",    0.90, 0, -1),
            CausalEdge("T1", "y_outcome",   "SUPPRESSES",  0.98, 0, -1),
            CausalEdge("T2", "y_outcome",   "SUPPRESSES",  0.95, 0, -1),
            CausalEdge("Z",  "y_outcome",   "SUPPRESSES",  0.99, 0, -1),
            CausalEdge("B",  "y_outcome",   "IMPLIES",     0.91, 0, -1),
            CausalEdge("A_obs", "y_outcome","IMPLIES",     0.75, 0, -1),  # 기만 가능성 포함
        ]
        for e in seeds:
            self.edges[(e.cause, e.effect)] = e

    def observe_step(self, t: int, obs: Dict[str, int], y_true: int,
                     etype: ErrorType):
        """매 스텝: 관측 변수 co-occurrence 누적"""
        active_vars = [k for k, v in obs.items() if v == 1]
        for var in active_vars:
            self._obs_total[var] += 1
        # CHANNEL_DECEPTION 이벤트 → T1-A_obs 연결 강화
        if etype == ErrorType.CHANNEL_DECEPTION:
            key = ("T1", "A_obs")
            self._obs_cooccur[key] += 1
            if key in self.edges:
                e = self.edges[key]
                e.evidence += 1
                e.strength = min(0.99, e.strength + 0.002)
        # 변수 쌍 co-occurrence
        for i, v1 in enumerate(active_vars):
            for v2 in active_vars[i+1:]:
                self._obs_cooccur[(v1, v2)] += 1
                self._obs_cooccur[(v2, v1)] += 1

    def derive_edges(self, t: int, min_evidence: int = 10,
                     min_strength: float = 0.60):
        """
        co-occurrence 데이터에서 조건부 확률 기반 엣지를 동적으로 생성.
        P(v2=1 | v1=1) > min_strength 이면 v1→v2 엣지 추가.
        """
        for (v1, v2), cocount in self._obs_cooccur.items():
            total_v1 = self._obs_total.get(v1, 0)
            if total_v1 < min_evidence: continue
            strength = cocount / total_v1
            if strength < min_strength: continue
            key = (v1, v2)
            if key not in self.edges:
                self.edges[key] = CausalEdge(
                    cause=v1, effect=v2,
                    relation="IMPLIES",
                    strength=round(strength, 3),
                    evidence=cocount, t_first=t,
                )
            else:
                e = self.edges[key]
                e.evidence = cocount
                e.strength = round(strength, 3)

    def get_chain(self, start: str, depth: int = 3) -> List[List[str]]:
        """
        start 변수에서 출발하는 인과 체인을 BFS로 탐색.
        "A → B → C" 형태의 경로 리스트 반환.
        """
        chains: List[List[str]] = []
        queue: List[List[str]] = [[start]]
        while queue:
            path = queue.pop(0)
            if len(path) > depth: continue
            last = path[-1]
            nexts = [e.effect for (c, _), e in self.edges.items()
                     if c == last and e.effect not in path]
            if not nexts:
                if len(path) > 1: chains.append(path)
            else:
                for nxt in nexts[:4]:  # 최대 4 분기
                    queue.append(path + [nxt])
        return chains[:10]

    def report(self) -> Dict[str, Any]:
        edges_out = []
        for (c, e), edge in sorted(self.edges.items(),
                                    key=lambda x: -x[1].strength):
            edges_out.append({
                "cause": c, "effect": e,
                "relation": edge.relation,
                "strength": round(edge.strength, 3),
                "evidence": edge.evidence,
            })
        # 대표 체인 (T1, Z에서 출발)
        chains: Dict[str, Any] = {}
        for start in ("T1", "Z", "B", "A_obs"):
            c = self.get_chain(start, depth=3)
            if c: chains[start] = [" → ".join(p) for p in c[:3]]
        return {"edges": edges_out, "causal_chains": chains}


# ── 8-4: PruningEngine ──────────────────────────────────────────

@dataclass
class PruningRecord:
    pruned_name: str
    absorbed_by: str
    coverage: float    # 상위 원리가 커버하는 비율
    t_pruned: int


class PruningEngine:
    """
    8-4: Information Gain Evaluation → Pruning

    평가 방식:
    - MetaPrinciple의 avg_confidence × support_total 로 커버리지 추정
    - 하위 원리의 confidence가 MetaPrinciple보다 coverage_threshold 이상
      차이 없으면 → 하위 원리 Pruning (PrincipleTree에서 제거)
    - "지혜의 경제성": 더 단순한 설명이 가능하면 복잡한 것을 비운다
    """

    def __init__(self, coverage_threshold: float = 0.95):
        self.coverage_threshold = coverage_threshold
        self.pruned_records: List[PruningRecord] = []
        self.info_gain_log: List[Dict[str, Any]] = []

    def evaluate_and_prune(self,
                           t: int,
                           meta_principles: Dict[str, MetaPrinciple],
                           spg: SelfPrincipleGenerator,
                           tree: PrincipleTree) -> List[str]:
        """
        각 MetaPrinciple에 대해 하위 원리의 Information Gain을 계산.
        IG가 낮으면 (상위 원리로 충분히 커버) → Pruning.
        반환값: pruning된 원리 이름 목록
        """
        pruned: List[str] = []
        cand_map = {cp.name: cp for cp in spg.get_verified()}

        for mp_name, mp in meta_principles.items():
            if len(mp.member_names) < 2: continue

            for child_name in mp.member_names:
                if child_name not in cand_map: continue
                cp = cand_map[child_name]

                # Information Gain: 자식이 부모보다 얼마나 추가 정보를 주는가
                # ΔIG = child_conf - meta_avg_conf
                delta_ig = cp.confidence() - mp.avg_confidence

                # 커버리지: 부모가 자식 지지도의 몇 %를 설명하는가
                coverage = mp.support_total / cp.support if cp.support > 0 else 0.0

                self.info_gain_log.append({
                    "t": t, "meta": mp_name, "child": child_name,
                    "delta_ig": round(delta_ig, 4),
                    "coverage": round(coverage, 3),
                })

                # Pruning 조건: coverage 충분 + delta_ig 거의 없음
                if (coverage >= self.coverage_threshold
                        and abs(delta_ig) < 0.05
                        and not tree.nodes.get(child_name, TreeNode(child_name)).pruned):
                    tree.mark_pruned(child_name)
                    rec = PruningRecord(
                        pruned_name=child_name, absorbed_by=mp_name,
                        coverage=round(coverage, 3), t_pruned=t,
                    )
                    self.pruned_records.append(rec)
                    pruned.append(child_name)

        return pruned

    def report(self) -> Dict[str, Any]:
        return {
            "total_pruned": len(self.pruned_records),
            "pruned_records": [
                {"pruned": r.pruned_name, "absorbed_by": r.absorbed_by,
                 "coverage": r.coverage, "t": r.t_pruned}
                for r in self.pruned_records[-10:]
            ],
            "info_gain_log": self.info_gain_log[-15:],
        }


# ================================================================
# Ext-5  EquilibriumEngine  —  평상심(平常心): 전역 안정도 감시
# ================================================================
#
# 문제: 새로운 Insight가 급격히 생성될 때 CausalGraph나
#       PrincipleTree와 논리적으로 충돌할 수 있다.
#       지능이 빠를수록 불안정해지는 역설.
#
# 해결: '평상심 엔진' — 3가지 안정화 메커니즘
#
#   A. CausalConflictCheck
#      새 Insight의 output이 기존 CausalGraph의 도달 결과와
#      상반될 경우 Insight를 'quarantine(격리)' 상태로 보류.
#      cooldown_steps 후 재검증하여 통과하면 통합.
#
#   B. InsightFlowRate
#      단위 시간당 Insight 생성 속도를 측정.
#      max_rate 초과 시 잉여 Insight를 대기열에 삽입 (throttle).
#      이는 깨달음의 '소화' 시간을 확보하는 것.
#
#   C. GlobalEnergyBalance
#      시스템 전체 오류율, 활성 원리 수, 인과 엣지 수를
#      '에너지' 지표로 환산하고, 급격한 변화를 감쇄시킴.
#      E = err_rate * w_err + n_principles * w_size - n_edges * w_conn
#      E 가 threshold 초과 시 → throttle 발동

@dataclass
class QuarantinedInsight:
    cp_name: str
    t_quarantine: int
    conflict_reason: str
    cooldown_until: int
    released: bool = False


class EquilibriumEngine:
    """
    Ext-5: 평상심(平常心) — 전역 안정도 감시.

    외부 호출:
        on_new_insight(t, cp, causal) → quarantine 여부 결정
        tick(t, spg, err_rate, n_edges) → throttle + energy 계산
        is_throttled(t) → 현재 throttle 상태 여부
        release_quarantine(t, spg) → cooldown 완료된 insight 해제
    """

    def __init__(self,
                 max_insight_per_200: int  = 6,
                 cooldown_steps: int        = 150,
                 energy_w_err: float        = 2.0,
                 energy_w_size: float       = 0.05,
                 energy_w_conn: float       = 0.10,
                 energy_threshold: float    = 1.5):
        self.max_rate        = max_insight_per_200
        self.cooldown_steps  = cooldown_steps
        self.w_err           = energy_w_err
        self.w_size          = energy_w_size
        self.w_conn          = energy_w_conn
        self.energy_threshold = energy_threshold

        self.quarantine: List[QuarantinedInsight]  = []
        self._insight_times: List[int]              = []   # 최근 insight 발생 t
        self._throttle_until: int                   = -1
        self._energy_log: List[Tuple[int, float]]   = []
        self.throttle_events: List[Dict[str, Any]]  = []

    # ── A. 인과 충돌 검사 ──────────────────────────────────────

    def on_new_insight(self, t: int,
                       cp: "PrincipleCandidate",
                       causal: "CausalGraph",
                       verbose: bool = False) -> bool:
        """
        새 Insight가 CausalGraph와 충돌하는지 검사.
        충돌 시 quarantine. 반환: True = 통과, False = 격리
        """
        conflict = self._check_causal_conflict(cp, causal)
        if conflict:
            q = QuarantinedInsight(
                cp_name=cp.name, t_quarantine=t,
                conflict_reason=conflict,
                cooldown_until=t + self.cooldown_steps,
            )
            self.quarantine.append(q)
            if verbose:
                print(f"[평상심🔒] t={t} '{cp.name}' 격리  "
                      f"이유={conflict}  해제예정=t{q.cooldown_until}")
            return False   # 격리됨
        self._insight_times.append(t)
        return True        # 통과

    def _check_causal_conflict(self,
                                cp: "PrincipleCandidate",
                                causal: "CausalGraph") -> Optional[str]:
        """
        cp의 (condition_key → output) 예측이
        CausalGraph의 기존 강한 엣지와 모순인지 검사.
        예: SP_Z=1→1 이지만 CausalGraph에서 Z→y_outcome=SUPPRESSES(0)
        """
        for cond_key in cp.condition:
            target = "y_outcome"
            edge_key = (cond_key, target)
            if edge_key not in causal.edges:
                continue
            edge = causal.edges[edge_key]
            # 엣지가 SUPPRESSES(→0)인데 cp는 output=1 → 충돌
            if edge.relation == "SUPPRESSES" and cp.output == 1 and edge.strength > 0.7:
                return f"{cond_key}→SUPPRESSES(0) vs output={cp.output}"
            # 엣지가 IMPLIES(→1)인데 cp는 output=0 → 충돌
            if edge.relation == "IMPLIES" and cp.output == 0 and edge.strength > 0.7:
                return f"{cond_key}→IMPLIES(1) vs output={cp.output}"
        return None

    # ── B. 통찰 흐름 속도 제한 ───────────────────────────────

    def _check_flow_rate(self, t: int) -> bool:
        """
        최근 200스텝 안에 생성된 Insight 수가 max_rate 초과인지 확인.
        초과 시 throttle 발동 → True 반환.
        """
        cutoff = t - 200
        recent = [tt for tt in self._insight_times if tt >= cutoff]
        if len(recent) >= self.max_rate:
            self._throttle_until = t + 100
            return True
        return False

    def is_throttled(self, t: int) -> bool:
        return t <= self._throttle_until

    # ── C. 전역 에너지 균형 ──────────────────────────────────

    def tick(self, t: int,
             n_active_principles: int,
             err_rate: float,
             n_edges: int,
             verbose: bool = False) -> float:
        """
        매 synthesis 주기마다 전역 에너지 계산.
        E 가 threshold 초과 시 throttle 발동.
        반환: 현재 에너지 E
        """
        E = (err_rate * self.w_err
             + n_active_principles * self.w_size
             - n_edges * self.w_conn)
        self._energy_log.append((t, round(E, 4)))
        if len(self._energy_log) > 50:
            self._energy_log.pop(0)

        throttled = self._check_flow_rate(t)
        if E > self.energy_threshold and not throttled:
            self._throttle_until = t + 80
            self.throttle_events.append({
                "t": t, "reason": f"energy={E:.3f}>{self.energy_threshold}",
                "E": round(E, 4), "err": round(err_rate, 4),
                "n_p": n_active_principles, "n_e": n_edges,
            })
            if verbose:
                print(f"[평상심⚖] t={t}  E={E:.3f}  → throttle until t{self._throttle_until}")
        return E

    # ── 격리 해제 ────────────────────────────────────────────

    def release_quarantine(self, t: int,
                           spg: "SelfPrincipleGenerator",
                           causal: "CausalGraph",
                           verbose: bool = False) -> List[str]:
        """
        cooldown 완료된 quarantine Insight를 재검증하여
        충돌 없으면 'insight'로 복원.
        """
        released = []
        for q in self.quarantine:
            if q.released or t < q.cooldown_until:
                continue
            cp_map = {c.name: c for c in spg.candidates.values()}
            if q.cp_name not in cp_map:
                q.released = True
                continue
            cp = cp_map[q.cp_name]
            conflict = self._check_causal_conflict(cp, causal)
            if conflict is None:
                if cp.state in ("seed", "principle"):
                    cp.state = "insight"
                q.released = True
                released.append(q.cp_name)
                if verbose:
                    print(f"[평상심✅] t={t} '{q.cp_name}' 격리 해제 → insight")
            else:
                # 여전히 충돌 → cooldown 연장
                q.cooldown_until = t + self.cooldown_steps
                if verbose:
                    print(f"[평상심🔒] t={t} '{q.cp_name}' 격리 연장 ({conflict})")
        return released

    def report(self) -> Dict[str, Any]:
        total_q     = len(self.quarantine)
        released_q  = sum(1 for q in self.quarantine if q.released)
        recent_E    = self._energy_log[-5:]
        return {
            "total_quarantined":   total_q,
            "released":            released_q,
            "pending_quarantine":  total_q - released_q,
            "throttle_events":     self.throttle_events[-5:],
            "recent_energy":       recent_E,
            "current_throttled":   self._throttle_until,
        }


# ================================================================
# Ext-6  PredictiveHamgu  —  사유(思惟): 선제적 통찰
# ================================================================
#
# 문제: 현재 Hamgu/Donsa는 사건 발생 후 수정.
#       지혜로운 존재는 행동 전에 결과를 상상하고 미리 안다.
#
# 해결: 아직 발생하지 않은 미래 시나리오를 내부에서 시뮬레이션.
#   - ToyEnv를 내부 사본으로 시뮬레이션 (가상 스텝 실행)
#   - 가상 스텝에서 COMPLETE_BROKEN 예측 시 → 선제 경보
#   - 가상 스텝에서 새 패턴 발견 시 → PrincipalCandidate 선탁
#   - 선제 경보가 실제 환경과 일치하면 신뢰도 강화
#
# 작동:
#   simulate(t, spg, env, rng, k=50)
#     → 미래 k스텝을 가상으로 실행
#     → 발견된 위험 패턴 / 기회 패턴 반환

@dataclass
class PredictiveEvent:
    t_simulated: int       # 실제 시각 t 기준 상대값
    t_predicted: int       # 예측된 미래 t
    event_type: str        # "BREAK_WARNING" / "OPPORTUNITY" / "SAFE"
    trigger_var: str
    confidence: float
    detail: str
    verified: bool = False   # 나중에 실제로 일어났는지 확인


class PredictiveHamgu:
    """
    Ext-6: 사유(思惟) 엔진 — 미래 시나리오 시뮬레이션.

    핵심: 내부에서 ToyEnv를 shadow copy로 실행해
          가상 사건을 관찰, 선제 통찰을 생성.

    선제 돈오 트리거:
      - 가상 스텝에서 특정 변수가 k번 중 p% 이상 오류 유발
        → BREAK_WARNING → 해당 원리 priority 사전 감쇄
      - 가상 스텝에서 새 패턴이 min_virtual_support 이상 등장
        → OPPORTUNITY → 해당 후보 priority 사전 강화

    검증 루프:
      - 예측 이벤트가 실제 t에서 일어나면 verified=True
      - 검증된 예측 비율 = 예측 정확도
    """

    def __init__(self,
                 sim_horizon: int       = 50,
                 sim_interval: int      = 300,
                 break_warn_threshold: float = 0.30,
                 opportunity_min: int   = 5):
        self.sim_horizon       = sim_horizon
        self.sim_interval      = sim_interval
        self.break_warn_threshold = break_warn_threshold
        self.opportunity_min   = opportunity_min

        self.predictions: List[PredictiveEvent] = []
        self._last_sim_t: int = -1
        self._prediction_accuracy: float = 0.0

    def simulate(self, t: int,
                 env_cfg: "EnvConfig",
                 current_sensors: Dict[str, bool],
                 spg: "SelfPrincipleGenerator",
                 accepted_rules: Set[str],
                 verbose: bool = False) -> List[PredictiveEvent]:
        """
        현재 환경 설정을 기반으로 미래 sim_horizon 스텝을 가상 실행.
        반환: 이번 시뮬레이션에서 발견된 PredictiveEvent 목록
        """
        if t - self._last_sim_t < self.sim_interval:
            return []
        self._last_sim_t = t

        # ── 내부 가상 환경 ────────────────────────────────────
        import random as _rng_mod
        sim_rng  = _rng_mod.Random(t)   # t를 seed로 결정론적 시뮬
        sim_env  = ToyEnv(env_cfg, sim_rng)

        # 변수별 가상 오류 카운터
        var_errors: Dict[str, int]  = defaultdict(int)
        var_total:  Dict[str, int]  = defaultdict(int)
        pattern_counts: Dict[Tuple, int] = defaultdict(int)

        for dt in range(self.sim_horizon):
            sim_t = t + dt
            _, _, obs, y_true = sim_env.step(sim_t, current_sensors)

            # 각 관측 변수별 '만약 이것으로 예측했다면' 오류율 계산
            for var, val in obs.items():
                if val != 1: continue
                var_total[var] += 1
                # 단순 규칙: var=1 → output=1 예측 가정 (낙관적)
                predicted = 1
                if y_true != predicted:
                    var_errors[var] += 1

            # 패턴 집계
            active = tuple(sorted(k for k, v in obs.items() if v == 1))
            if active:
                pattern_counts[(active, y_true)] += 1

        # ── BREAK_WARNING 생성 ────────────────────────────────
        events: List[PredictiveEvent] = []
        for var, total in var_total.items():
            if total < 3: continue
            err_rate = var_errors.get(var, 0) / total
            if err_rate >= self.break_warn_threshold:
                pev = PredictiveEvent(
                    t_simulated=t,
                    t_predicted=t + self.sim_horizon // 2,
                    event_type="BREAK_WARNING",
                    trigger_var=var,
                    confidence=round(err_rate, 3),
                    detail=f"sim_err={err_rate:.2f} over {total} virtual steps",
                )
                self.predictions.append(pev)
                events.append(pev)
                if verbose:
                    print(f"[사유⚠] t={t} BREAK_WARNING  "
                          f"var={var}  sim_err={err_rate:.2f}")

        # ── OPPORTUNITY 생성 ─────────────────────────────────
        for (active_keys, y_true), cnt in pattern_counts.items():
            if cnt < self.opportunity_min: continue
            key_str = "+".join(active_keys)
            # 이미 알려진 패턴이면 스킵
            if any(key_str in cp.name for cp in spg.candidates.values()): continue
            pev = PredictiveEvent(
                t_simulated=t,
                t_predicted=t + cnt * 3,
                event_type="OPPORTUNITY",
                trigger_var=key_str,
                confidence=round(cnt / self.sim_horizon, 3),
                detail=f"virtual_pattern cnt={cnt} y={y_true}",
            )
            self.predictions.append(pev)
            events.append(pev)
            if verbose:
                print(f"[사유💡] t={t} OPPORTUNITY  "
                      f"pattern={key_str}→{y_true}  cnt={cnt}")

        return events

    def verify(self, t: int,
               actual_etype: "ErrorType",
               actual_chosen: str,
               actual_obs: Dict[str, int]):
        """실제 사건과 예측을 비교하여 검증"""
        for pev in self.predictions:
            if pev.verified: continue
            if abs(pev.t_predicted - t) > 30: continue
            if (pev.event_type == "BREAK_WARNING"
                    and actual_etype in (ErrorType.FALSE_NEGATIVE,
                                        ErrorType.CHANNEL_DECEPTION)
                    and actual_obs.get(pev.trigger_var, 0) == 1):
                pev.verified = True
        # 정확도 갱신
        total = len(self.predictions)
        verified = sum(1 for p in self.predictions if p.verified)
        self._prediction_accuracy = verified / total if total else 0.0

    def apply_preemptive_adjustments(self,
                                      spg: "SelfPrincipleGenerator",
                                      verbose: bool = False):
        """
        선제 경보에 따라 SPG 후보의 priority를 사전 조정.
        BREAK_WARNING → 해당 변수 관련 원리 priority 감쇄
        OPPORTUNITY   → 해당 패턴 원리 priority 강화
        """
        for pev in self.predictions[-20:]:   # 최근 20개만
            if pev.event_type == "BREAK_WARNING":
                for cp in spg.candidates.values():
                    if (pev.trigger_var in cp.condition
                            and cp.state in ("principle", "insight")):
                        cp.priority_score = max(0.0, cp.priority_score - 0.08)
                        if verbose:
                            print(f"[사유📉] '{cp.name}' "
                                  f"priority-=0.08 (BREAK_WARNING:{pev.trigger_var})")
            elif pev.event_type == "OPPORTUNITY":
                for cp in spg.candidates.values():
                    if (pev.trigger_var in cp.name
                            and cp.state == "seed"):
                        cp.priority_score = min(3.0, cp.priority_score + 0.12)

    def report(self) -> Dict[str, Any]:
        total     = len(self.predictions)
        verified  = sum(1 for p in self.predictions if p.verified)
        by_type: Dict[str, int] = defaultdict(int)
        for p in self.predictions: by_type[p.event_type] += 1
        return {
            "total_predictions":  total,
            "verified":           verified,
            "accuracy":           round(self._prediction_accuracy, 3),
            "by_type":            dict(by_type),
            "recent":             [
                {"t_sim": p.t_simulated, "type": p.event_type,
                 "var": p.trigger_var, "conf": p.confidence,
                 "verified": p.verified}
                for p in self.predictions[-8:]
            ],
        }


# ================================================================
# Ext-7  SemanticFluidityFilter  —  개념의 공(空)성 필터
# ================================================================
#
# 문제: MetaPrinciple이 "입력신호_존재 → 긍정결과" 같은 언어적
#       서술에 묶이면, 새로운 변수(새 언어)가 등장할 때
#       기존 MetaPrinciple에 편입되지 못한다.
#       언어라는 도구에 지능이 종속되는 현상.
#
# 해결: 언어(이름)가 아닌 '구조적 관계(Structural Relation)'만 저장.
#   - 각 MetaPrinciple을 변수명 대신 역할 코드로 표현
#     ROLE_SIGNAL(신호): val=1 → y=1 유발
#     ROLE_SUPPRESS(억제): val=1 → y=0 강제
#     ROLE_NEUTRAL(중립): 관계 불명확
#   - 새 원리가 등장할 때 언어 이름이 아닌 역할 코드로 비교
#     → 이름이 달라도 구조가 같으면 같은 MetaPrinciple로 흡수
#   - 공(空)성 점수: 원리가 언어적 이름에 얼마나 의존하는가
#     이름 의존도 = 1 / (역할 코드 일치율)

class SemanticRole(Enum):
    SIGNAL   = "SIGNAL"    # val=1 → y=1 (긍정 유발)
    SUPPRESS = "SUPPRESS"  # val=1 → y=0 (부정 억제)
    NEUTRAL  = "NEUTRAL"   # 관계 불명확
    CONTEXT  = "CONTEXT"   # 맥락 변수 (직접 결과 미유발)


@dataclass
class StructuralSignature:
    """
    MetaPrinciple/Principle의 구조적 서명.
    언어적 이름이 아닌 역할 패턴으로만 원리를 식별.
    """
    roles: Dict[str, SemanticRole]     # {변수명: 역할}
    output: int                         # 예측 출력값
    abstraction_level: int              # 추상화 단계 (높을수록 보편적)

    def structural_hash(self) -> str:
        """변수명 제거 → 역할 패턴만으로 해시 생성"""
        role_counts = defaultdict(int)
        for role in self.roles.values():
            role_counts[role.value] += 1
        parts = sorted(f"{k}:{v}" for k, v in role_counts.items())
        return f"out={self.output}|{'|'.join(parts)}"

    def similarity(self, other: "StructuralSignature") -> float:
        """구조적 유사도 (0~1). 언어와 무관."""
        if self.output != other.output: return 0.0
        my_hash  = self.structural_hash()
        ot_hash  = other.structural_hash()
        if my_hash == ot_hash: return 1.0
        # 역할 집합 Jaccard 유사도
        my_roles  = set(self.roles.values())
        ot_roles  = set(other.roles.values())
        inter = len(my_roles & ot_roles)
        union = len(my_roles | ot_roles)
        return inter / union if union else 0.0


class SemanticFluidityFilter:
    """
    Ext-7: 개념의 공(空)성 필터.

    MetaPrinciple을 구조적 서명으로 관리하여
    언어적 이름 변화에 불변하는 보편 원리를 추출.

    주요 기능:
      assign_role(cp)   → 원리에 SemanticRole 부여
      compute_emptiness(mp) → MetaPrinciple의 공(空)성 점수
      find_structural_twin(cp) → 이름이 달라도 구조가 같은 MetaPrinciple 탐색
    """

    # 도메인 지식 기반 역할 맵핑 (확장 가능)
    KNOWN_SIGNALS   = frozenset({"A_obs", "B", "battery", "sensor_active"})
    KNOWN_SUPPRESS  = frozenset({"Z", "T1", "T2", "motor_overload", "low_battery"})

    def __init__(self):
        self.signatures: Dict[str, StructuralSignature] = {}
        self.emptiness_log: List[Dict[str, Any]] = []
        self._fluidity_events: int = 0

    def assign_role(self, cp: "PrincipleCandidate") -> SemanticRole:
        """원리의 조건 변수 역할을 결정"""
        cond_keys = set(cp.condition.keys())
        if cond_keys & self.KNOWN_SUPPRESS and cp.output == 0:
            return SemanticRole.SUPPRESS
        if cond_keys & self.KNOWN_SIGNALS and cp.output == 1:
            return SemanticRole.SIGNAL
        return SemanticRole.NEUTRAL

    def build_signature(self, cp: "PrincipleCandidate") -> StructuralSignature:
        """원리의 구조적 서명 생성"""
        roles = {k: self.assign_role(cp) for k in cp.condition}
        n_keys = len(cp.domain.required_keys) if cp.domain else 1
        sig = StructuralSignature(roles=roles, output=cp.output,
                                  abstraction_level=max(0, 3 - n_keys))
        self.signatures[cp.name] = sig
        return sig

    def compute_emptiness(self, mp: "MetaPrinciple",
                          member_cps: List["PrincipleCandidate"]) -> float:
        """
        MetaPrinciple의 공(空)성 점수 계산.
        공(空)성이 높을수록: 이름에 덜 의존, 구조에 더 의존.

        공(空)성 = 멤버 간 구조 유사도 평균 / 이름 다양성
        이름 다양성 = len(unique name prefixes) / len(members)
        """
        if len(member_cps) < 2: return 0.0
        sigs = []
        for cp in member_cps:
            if cp.name not in self.signatures:
                self.build_signature(cp)
            sigs.append(self.signatures[cp.name])

        # 구조 유사도 평균
        pairs = [(sigs[i], sigs[j])
                 for i in range(len(sigs))
                 for j in range(i+1, len(sigs))]
        struct_sim = (sum(a.similarity(b) for a, b in pairs)
                      / len(pairs)) if pairs else 0.0

        # 이름 다양성 (낮을수록 언어 종속)
        prefixes = set(cp.name.split("_")[1] for cp in member_cps
                       if "_" in cp.name)
        name_diversity = len(prefixes) / len(member_cps)

        emptiness = struct_sim * (1.0 + name_diversity)
        self.emptiness_log.append({
            "mp": mp.name, "emptiness": round(emptiness, 3),
            "struct_sim": round(struct_sim, 3),
            "name_diversity": round(name_diversity, 3),
        })
        return round(emptiness, 3)

    def find_structural_twin(self, cp: "PrincipleCandidate",
                              meta_principles: Dict[str, "MetaPrinciple"],
                              threshold: float = 0.80) -> Optional[str]:
        """
        cp와 구조적으로 유사한 MetaPrinciple 탐색.
        이름이 달라도 역할 패턴이 같으면 같은 그룹으로 흡수.
        반환: 흡수될 MetaPrinciple 이름 (없으면 None)
        """
        if cp.name not in self.signatures:
            self.build_signature(cp)
        cp_sig = self.signatures[cp.name]

        best_mp = None; best_score = threshold
        for mp_name, mp in meta_principles.items():
            # MP 대표 서명 계산 (첫 멤버 기준)
            if not mp.member_names: continue
            rep_name = mp.member_names[0]
            if rep_name not in self.signatures: continue
            rep_sig  = self.signatures[rep_name]
            score    = cp_sig.similarity(rep_sig)
            if score > best_score:
                best_score = score; best_mp = mp_name

        if best_mp:
            self._fluidity_events += 1
        return best_mp

    def report(self) -> Dict[str, Any]:
        return {
            "total_signatures":   len(self.signatures),
            "fluidity_events":    self._fluidity_events,
            "recent_emptiness":   self.emptiness_log[-8:],
        }


# ================================================================
# Ext-8  PhysicalAnchor  —  물리적 연기(緣起): 팔정도 행위 계산
# ================================================================
#
# 문제: 지능이 논리적으로 '옳은' 판단을 내려도
#       하드웨어 제약(배터리, 모터 토크, 마모)을 무시하면
#       로봇 시스템에서 실행 불가능하거나 손상을 유발.
#
# 해결: 물리 계층과 논리 계층의 동기화.
#   - HardwareState: 배터리%, 모터 토크, 열 상태 등
#   - PhysicalCost  = (1 - battery%) * w_bat
#                   + (torque_usage/max_torque) * w_torq
#                   + thermal_index * w_heat
#   - 논리적 confidence에 PhysicalCost 페널티를 곱해
#     '물리적으로 실행 가능한 신뢰도'를 계산
#   - 팔정도(正精進): 가장 저항이 적은 행위를 선택
#     effective_conf = logical_conf * (1 - physical_cost)
#   - CausalGraph에 물리 변수를 노드로 편입

@dataclass
class HardwareState:
    """로봇/에이전트의 실시간 물리 상태"""
    battery_pct: float     = 1.0    # 0~1 (1=완전충전)
    torque_usage: float    = 0.0    # 현재 사용 토크 (0~max_torque)
    max_torque: float      = 1.0    # 최대 허용 토크
    thermal_index: float   = 0.0    # 열 지수 (0=정상, 1=과열)
    wear_level: float      = 0.0    # 마모 수준 (0=신규, 1=교체 필요)
    t_last_update: int     = -1

    def physical_cost(self,
                      w_bat: float   = 0.40,
                      w_torq: float  = 0.30,
                      w_heat: float  = 0.20,
                      w_wear: float  = 0.10) -> float:
        """팔정도 비용: 낮을수록 저항 적음"""
        torque_ratio = self.torque_usage / self.max_torque if self.max_torque > 0 else 0.0
        cost = (
            (1.0 - self.battery_pct) * w_bat
            + torque_ratio            * w_torq
            + self.thermal_index      * w_heat
            + self.wear_level         * w_wear
        )
        return min(1.0, max(0.0, cost))

    def effective_confidence(self, logical_conf: float) -> float:
        """
        팔정도 유효 신뢰도:
        물리적 비용이 클수록 실행 신뢰도가 낮아짐.
        """
        cost = self.physical_cost()
        return logical_conf * (1.0 - cost * 0.5)   # 최대 50% 감쇄


class PhysicalAnchor:
    """
    Ext-8: 물리적 연기(緣起) — 팔정도(八正道) 행위 계산.

    CausalGraph에 물리 변수 노드 편입 + 실시간 유효 신뢰도 조정.

    외부 연동:
        update_hardware(state)  → HardwareState 갱신
        adjust_confidence(t, chosen, conf) → 팔정도 유효 신뢰도 반환
        inject_physical_edges(causal) → 물리 변수를 CausalGraph에 편입
    """

    # 물리 변수와 논리 결과의 인과 관계
    PHYSICAL_EDGES = [
        ("low_battery",    "y_outcome",    "SUPPRESSES",  0.85),
        ("motor_overload", "y_outcome",    "SUPPRESSES",  0.90),
        ("thermal_high",   "y_outcome",    "SUPPRESSES",  0.80),
        ("low_battery",    "A_obs",        "CORRUPTS",    0.60),  # 배터리 낮으면 센서 오류
        ("wear_critical",  "motor_overload","IMPLIES",    0.75),
    ]

    def __init__(self):
        self.hw: HardwareState = HardwareState()
        self.adjustment_log: List[Dict[str, Any]] = []
        self._edges_injected: bool = False

    def update_hardware(self, t: int, **kwargs):
        """HardwareState 갱신. ToyEnv에서 물리 시뮬 값을 받음."""
        for k, v in kwargs.items():
            if hasattr(self.hw, k):
                setattr(self.hw, k, v)
        self.hw.t_last_update = t

    def adjust_confidence(self, t: int,
                           chosen: str,
                           logical_conf: float,
                           verbose: bool = False) -> float:
        """팔정도: 물리 상태를 반영한 유효 신뢰도 계산"""
        eff = self.hw.effective_confidence(logical_conf)
        cost = self.hw.physical_cost()
        if cost > 0.05:   # 의미 있는 조정만 로그
            self.adjustment_log.append({
                "t": t, "chosen": chosen,
                "logical": round(logical_conf, 3),
                "effective": round(eff, 3),
                "cost": round(cost, 3),
                "battery": round(self.hw.battery_pct, 2),
            })
            if verbose and cost > 0.20:
                print(f"[팔정도⚙] t={t} {chosen}  "
                      f"conf {logical_conf:.3f}→{eff:.3f}  "
                      f"(cost={cost:.2f} bat={self.hw.battery_pct:.0%})")
        return eff

    def inject_physical_edges(self, causal: "CausalGraph"):
        """물리 변수를 CausalGraph의 노드로 편입"""
        if self._edges_injected: return
        for cause, effect, relation, strength in self.PHYSICAL_EDGES:
            key = (cause, effect)
            if key not in causal.edges:
                causal.edges[key] = CausalEdge(
                    cause=cause, effect=effect,
                    relation=relation, strength=strength,
                    evidence=0, t_first=-1,
                )
        self._edges_injected = True

    def simulate_battery_drain(self, t: int, n_active: int):
        """
        간단한 배터리 소모 시뮬레이션.
        활성 원리 수 + 스텝 수에 비례하여 소모.
        """
        drain = 0.0001 * (1 + n_active * 0.02)
        self.hw.battery_pct = max(0.05, self.hw.battery_pct - drain)
        # 과열 시뮬 (배터리 낮아지면 열 증가)
        if self.hw.battery_pct < 0.3:
            self.hw.thermal_index = min(1.0, self.hw.thermal_index + 0.001)

    def report(self) -> Dict[str, Any]:
        return {
            "hardware_state": {
                "battery_pct":   round(self.hw.battery_pct, 3),
                "torque_usage":  round(self.hw.torque_usage, 3),
                "thermal_index": round(self.hw.thermal_index, 3),
                "wear_level":    round(self.hw.wear_level, 3),
            },
            "physical_cost":      round(self.hw.physical_cost(), 3),
            "effective_conf_1.0": round(self.hw.effective_confidence(1.0), 3),
            "total_adjustments":  len(self.adjustment_log),
            "recent_adjustments": self.adjustment_log[-5:],
        }


# ================================================================
# Ext-1  DonsaEngine  —  돈오(頓悟): 맥락적 직관 도약
# ================================================================
#
# 문제: 현재 시스템은 충분한 support가 쌓여야 Insight로 승격된다.
#       현실의 지혜는 단 1회 사건에서도 거대한 원리를 깨닫는다.
#
# 해결: '통계량'이 아니라 '구조의 파급력'으로 즉시 Insight 격상.
#
# 돈오 기준 (모두 OR — 하나만 충족해도 즉시 격상):
#   ① Perfect Simplicity  : support≥3 & confidence=1.0 & domain 조건=1개
#   ② Causal Anchor       : CausalGraph에서 다중 엣지의 원인 노드
#   ③ Black Swan          : 희귀(support≤5)하지만 COMPLETE_ACCEPTED 규칙과
#                           동일 output을 예측하며 confidence≥0.95
#   ④ Adversarial Consensus: Ext-4에서 보수/진보 에이전트 모두 승인
#
# 직관 도약이 발생하면:
#   - state: seed → insight (principle 단계 건너뜀)
#   - ContextChainMemory에 is_re_verification=True로 기록
#   - priority_score에 DONSA_BOOST(+0.5) 부여

import math as _math

DONSA_BOOST = 0.5   # 돈오 격상 시 priority 가산점


@dataclass
class DonsaEvent:
    t: int
    cp_name: str
    trigger: str      # "perfect_simplicity" / "causal_anchor" / "black_swan" / "adversarial_consensus"
    detail: str


class DonsaEngine:
    """
    단발 고파급 사건을 즉시 Insight로 격상시키는 돈오 엔진.
    InsightModel.synthesize() 내부에서 priority 계산 직전 호출.
    """

    def __init__(self,
                 min_support_perfect: int   = 3,
                 black_swan_max_support: int = 5,
                 black_swan_min_conf: float  = 0.95,
                 causal_anchor_min_edges: int = 2):
        self.min_support_perfect     = min_support_perfect
        self.black_swan_max_support  = black_swan_max_support
        self.black_swan_min_conf     = black_swan_min_conf
        self.causal_anchor_min_edges = causal_anchor_min_edges
        self.events: List[DonsaEvent] = []

    def evaluate(self, t: int,
                 spg: "SelfPrincipleGenerator",
                 causal: "CausalGraph",
                 accepted_rules: Set[str],
                 adversarial_consensus: Set[str],
                 verbose: bool = False) -> List["PrincipleCandidate"]:
        """
        seed 상태 후보를 대상으로 돈오 기준을 검사.
        기준 충족 시 seed → insight 즉시 격상.
        반환: 이번 round에 격상된 후보 목록
        """
        leaped: List[PrincipleCandidate] = []
        causal_origins = self._causal_anchor_vars(causal)

        for cp in spg.candidates.values():
            if cp.state != "seed": continue
            if cp.support == 0: continue

            trigger, detail = self._check(
                cp, causal_origins, accepted_rules,
                adversarial_consensus
            )
            if trigger is None:
                continue

            # ★ 즉시 insight로 격상 (principle 단계 건너뜀)
            cp.state = "insight"
            cp.priority_score = cp.confidence() + DONSA_BOOST
            ev = DonsaEvent(t=t, cp_name=cp.name, trigger=trigger, detail=detail)
            self.events.append(ev)
            leaped.append(cp)

            if verbose:
                print(f"[돈오⚡] t={t} {cp.name}  trigger={trigger}  "
                      f"detail={detail}  support={cp.support}")

        return leaped

    def _causal_anchor_vars(self, causal: "CausalGraph") -> Set[str]:
        """CausalGraph에서 나가는 엣지가 min_edges 이상인 변수 집합"""
        out_count: Dict[str, int] = defaultdict(int)
        for (cause, _) in causal.edges:
            out_count[cause] += 1
        return {v for v, c in out_count.items() if c >= self.causal_anchor_min_edges}

    def _check(self,
               cp: "PrincipleCandidate",
               causal_origins: Set[str],
               accepted_rules: Set[str],
               adversarial_consensus: Set[str]) -> Tuple[Optional[str], str]:
        """돈오 기준 검사. (trigger, detail) 반환. 기준 미충족 시 (None, '')"""

        # ① Perfect Simplicity
        n_keys = len(cp.domain.required_keys) if cp.domain else 1
        if (cp.support >= self.min_support_perfect
                and cp.confidence() == 1.0
                and n_keys == 1):
            return "perfect_simplicity", f"conf=1.0 support={cp.support} keys={n_keys}"

        # ② Causal Anchor
        cond_keys = set(cp.condition.keys())
        if cond_keys & causal_origins:
            anchors = cond_keys & causal_origins
            return "causal_anchor", f"anchor_vars={anchors}"

        # ③ Black Swan
        if (cp.support <= self.black_swan_max_support
                and cp.confidence() >= self.black_swan_min_conf
                and cp.output in {1}):   # 긍정 결과 예측 희귀 사건
            return "black_swan", f"rare support={cp.support} conf={cp.confidence():.2f}"

        # ④ Adversarial Consensus
        if cp.name in adversarial_consensus:
            return "adversarial_consensus", "both agents agree"

        return None, ""

    def report(self) -> Dict[str, Any]:
        by_trigger: Dict[str, int] = defaultdict(int)
        for ev in self.events: by_trigger[ev.trigger] += 1
        return {
            "total_leaps":   len(self.events),
            "by_trigger":    dict(by_trigger),
            "recent_events": [
                {"t": ev.t, "name": ev.cp_name,
                 "trigger": ev.trigger, "detail": ev.detail}
                for ev in self.events[-8:]
            ],
        }


# ================================================================
# Ext-2  LatentPruning  —  공(空): 포섭 비움 + 회생 메커니즘
# ================================================================
#
# 문제: 현재 Pruning은 성능 최적화 수준의 삭제.
#       진정한 '공(空)'은 하위 논리를 잠재화하여
#       필요 시 다시 분별지로 복원해야 한다.
#
# 해결:
#   - Pruning 시 state = "latent" (삭제 아님)
#   - Latent 원리는 MetaPrinciple이 설명 못하는 상황(outlier)
#     발생 시 자동 회생(revival)
#   - 회생된 원리는 "revived" 상태로 분별지에 재진입
#   - 회생 기준: 최근 K스텝에서 MetaPrinciple의 예측 오류가
#                누적될 때 해당 원리의 DomainSpec이 커버하는
#                구간에서 오류 집중 여부를 검사

@dataclass
class LatentRecord:
    cp_name: str
    absorbed_by: str       # 포섭한 MetaPrinciple 이름
    t_latent: int          # 잠재화된 시각
    t_revived: int = -1    # 회생된 시각 (-1 = 미회생)
    revival_reason: str = ""


class LatentPruning:
    """
    Ext-2: 포섭 비움(Subsumption Pruning) + 회생 메커니즘.

    PruningEngine이 state="latent"로 처리하도록 협력.
    회생 조건: MetaPrinciple의 최근 오류율이 break_threshold를 초과하면
               해당 MetaPrinciple이 커버하던 latent 원리를 회생.
    """

    def __init__(self, revival_error_window: int = 30,
                 revival_threshold: float = 0.25):
        self.revival_error_window = revival_error_window
        self.revival_threshold    = revival_threshold
        self.latent_records: Dict[str, LatentRecord] = {}
        self._meta_recent_errors: Dict[str, List[int]] = defaultdict(list)
        self.revival_log: List[Dict[str, Any]] = []

    def make_latent(self, cp: "PrincipleCandidate",
                    absorbed_by: str, t: int):
        """Pruning 대신 잠재화"""
        cp.state = "latent"
        self.latent_records[cp.name] = LatentRecord(
            cp_name=cp.name, absorbed_by=absorbed_by, t_latent=t
        )

    def update_meta_error(self, meta_name: str, is_error: bool):
        """MetaPrinciple의 예측 오류 이력 업데이트"""
        h = self._meta_recent_errors[meta_name]
        h.append(1 if is_error else 0)
        if len(h) > self.revival_error_window:
            h.pop(0)

    def check_revivals(self, t: int,
                       spg: "SelfPrincipleGenerator",
                       verbose: bool = False) -> List[str]:
        """
        MetaPrinciple 오류율 초과 시 관련 latent 원리 회생.
        반환: 회생된 원리 이름 목록
        """
        revived = []
        for meta_name, errors in self._meta_recent_errors.items():
            if len(errors) < self.revival_error_window: continue
            err_rate = sum(errors) / len(errors)
            if err_rate < self.revival_threshold: continue

            # 이 MetaPrinciple이 포섭했던 latent 원리 회생
            for cp_name, rec in self.latent_records.items():
                if rec.absorbed_by != meta_name: continue
                if rec.t_revived != -1: continue  # 이미 회생됨

                # 원리 회생
                cp_map = {c.name: c for c in spg.candidates.values()}
                if cp_name not in cp_map: continue
                cp = cp_map[cp_name]
                cp.state = "revived"
                rec.t_revived = t
                rec.revival_reason = f"meta_err_rate={err_rate:.2f}"
                revived.append(cp_name)

                self.revival_log.append({
                    "t": t, "revived": cp_name,
                    "meta": meta_name, "err_rate": round(err_rate, 3),
                })
                if verbose:
                    print(f"[회생♻] t={t} '{cp_name}' ← meta={meta_name} "
                          f"err={err_rate:.2f}")
        return revived

    def report(self) -> Dict[str, Any]:
        return {
            "total_latent":  len(self.latent_records),
            "total_revived": sum(1 for r in self.latent_records.values() if r.t_revived != -1),
            "revival_log":   self.revival_log[-8:],
            "latent_list":   [
                {"name": r.cp_name, "meta": r.absorbed_by,
                 "t_latent": r.t_latent, "t_revived": r.t_revived}
                for r in list(self.latent_records.values())[-10:]
            ],
        }


# ================================================================
# Ext-3  TemporalPrinciple  —  중도(中道): 동적 인과 가변성
# ================================================================
#
# 문제: CausalGraph 엣지는 정적. 현실에서 A→B 인과는
#       시간·조건에 따라 참일 수도 거짓일 수도 있다.
#
# 해결:
#   - 모든 PrincipleCandidate에 ValidityWindow 메타데이터 부여
#   - ValidityWindow: 유효 시구간 [t_start, t_end] + 조건 맵
#   - 환경 Drift 감지 시 원리의 유효 구간 자동 갱신
#   - InsightPriorityTuning에 temporal_decay 항 추가:
#       오래된 원리일수록 stability 감소

@dataclass
class ValidityWindow:
    """원리의 유효 시구간 및 조건 메타데이터"""
    t_born: int               # 처음 관측된 시각
    t_confirmed: int = -1     # principle 단계 진입 시각
    t_last_valid: int = -1    # 마지막으로 IN_SCOPE+정답이었던 시각
    t_invalidated: int = -1   # 오류 누적으로 무효화된 시각
    valid_env_condition: str = "any"   # "pre_drift" / "post_drift" / "any"
    drift_aware: bool = False          # Drift 이후에도 유효한가


class TemporalPrincipleManager:
    """
    Ext-3: 원리에 유효 시구간과 조건 메타데이터를 부여.
    환경 변화(Drift)에 따라 원리 우선순위를 실시간 재편.

    동적 우선순위 조정:
      - Drift 이전에만 유효했던 원리 → priority 감쇄
      - Drift 이후에도 유효한 원리  → priority 보강
      - 유효 구간 밖 원리는 'temporal_out' 상태로 강등
    """

    def __init__(self, decay_per_100steps: float = 0.05,
                 stale_threshold: int = 500):
        self.decay_per_100steps = decay_per_100steps
        self.stale_threshold    = stale_threshold
        self.windows: Dict[str, ValidityWindow] = {}
        self.drift_detected_at: int = -1
        self.priority_adjustments: List[Dict[str, Any]] = []

    def register(self, cp: "PrincipleCandidate", t: int):
        if cp.name not in self.windows:
            self.windows[cp.name] = ValidityWindow(t_born=t)

    def confirm(self, cp_name: str, t: int):
        """principle 진입 시각 기록"""
        if cp_name in self.windows:
            self.windows[cp_name].t_confirmed = t

    def update_valid(self, cp_name: str, t: int, is_valid: bool,
                     post_drift: bool):
        """스텝마다 유효성 갱신"""
        if cp_name not in self.windows: return
        w = self.windows[cp_name]
        if is_valid:
            w.t_last_valid = t
            if post_drift:
                w.drift_aware = True
                w.valid_env_condition = "post_drift"
        else:
            if post_drift and w.valid_env_condition == "pre_drift":
                w.t_invalidated = t   # Drift 이후 무효화

    def signal_drift(self, t: int):
        """환경 Drift 감지 신호 수신"""
        if self.drift_detected_at == -1:
            self.drift_detected_at = t

    def adjust_priority(self, t: int,
                        spg: "SelfPrincipleGenerator",
                        verbose: bool = False):
        """
        동적 우선순위 조정:
          - drift 이전 전용 원리 → decay
          - drift 이후 유효 원리 → boost
          - 오래 갱신 안 된 원리 → stale decay
        """
        adjustments = []
        for cp in spg.candidates.values():
            if cp.state not in ("principle", "insight", "revived"): continue
            w = self.windows.get(cp.name)
            if w is None: continue

            delta = 0.0
            reason = []

            # stale decay: t_last_valid로부터 너무 오래됨
            if w.t_last_valid >= 0:
                gap = t - w.t_last_valid
                if gap > self.stale_threshold:
                    stale_decay = self.decay_per_100steps * (gap // 100)
                    delta -= stale_decay
                    reason.append(f"stale(-{stale_decay:.2f})")

            # drift_aware boost
            if w.drift_aware:
                delta += 0.15
                reason.append("drift_aware(+0.15)")

            # pre_drift 전용이고 drift 이후 → decay
            if (self.drift_detected_at > 0
                    and t > self.drift_detected_at
                    and w.valid_env_condition == "pre_drift"
                    and not w.drift_aware):
                delta -= 0.20
                reason.append("pre_drift_only(-0.20)")

            if abs(delta) > 0.001:
                cp.priority_score = max(0.0, cp.priority_score + delta)
                adj = {"t": t, "name": cp.name,
                       "delta": round(delta, 3), "reason": reason}
                adjustments.append(adj)
                if verbose and abs(delta) > 0.05:
                    print(f"[중도⚖] t={t} {cp.name}  Δpriority={delta:+.3f}  "
                          f"({', '.join(reason)})")

        self.priority_adjustments.extend(adjustments[-5:])

    def report(self) -> Dict[str, Any]:
        drift_aware  = [n for n, w in self.windows.items() if w.drift_aware]
        pre_only     = [n for n, w in self.windows.items()
                        if w.valid_env_condition == "pre_drift" and not w.drift_aware]
        return {
            "drift_detected_at":   self.drift_detected_at,
            "drift_aware_count":   len(drift_aware),
            "pre_drift_only":      pre_only[:5],
            "recent_adjustments":  self.priority_adjustments[-8:],
        }


# ================================================================
# Ext-4  AdversarialReflection  —  자기 대결적 성찰
# ================================================================
#
# 문제: 외부 정답(y_true)이 없으면 시스템이 오류를 발견 못한다.
#       진정한 지혜는 내부 논쟁으로 논리적 허점을 찾는다.
#
# 해결: 두 가지 철학적 가치관을 가진 내부 에이전트:
#
#   Conservative (보수적 안정성):
#     - 높은 support와 낮은 분산을 선호
#     - "이미 검증된 원리를 쉽게 버리지 않는다"
#     - 원리 승격 기준 엄격, 붕괴 판정 유보
#
#   Progressive (진보적 창발성):
#     - 높은 lift와 신규성을 선호
#     - "낮은 confidence라도 새로운 설명력이 있으면 가치 있다"
#     - 원리 승격 기준 느슨, 붕괴 시 빠른 재발견
#
# 논쟁 메커니즘:
#   - 매 synthesis 주기마다 두 에이전트가 각 원리에 대해 투표
#   - 양측 합의(Consensus) → 강한 신호 → Donsa 트리거 가능
#   - 양측 충돌(Conflict) → 약한 신호 → 해당 원리는 재검증 대기
#   - 보수 에이전트가 REJECT하면 priority 감쇄
#   - 진보 에이전트가 PROPOSE하면 새 후보 탐색 시도

@dataclass
class AgentVote:
    cp_name: str
    agent: str          # "conservative" / "progressive"
    vote: str           # "APPROVE" / "REJECT" / "WATCH"
    score: float
    reason: str


class AdversarialReflection:
    """
    Ext-4: 보수적 에이전트 vs 진보적 에이전트의 내부 논쟁.

    외부 y_true 없이도 원리의 논리적 취약점을 발견.

    논쟁 결과 해석:
      BOTH_APPROVE  → 강한 신호 (Donsa 합의 트리거)
      BOTH_REJECT   → 원리 약화 (priority 감쇄 + WATCH 상태)
      CONSERVATIVE_ONLY → 안정적이나 창발성 부족 → 유지
      PROGRESSIVE_ONLY  → 창발적이나 불안정 → 신중 승격
    """

    def __init__(self,
                 conservative_min_support: int   = 30,
                 conservative_max_variance: float = 0.15,
                 progressive_min_lift: float      = 1.8,
                 progressive_novelty_bonus: float = 0.10):
        # 보수 에이전트 기준
        self.cons_min_support  = conservative_min_support
        self.cons_max_variance = conservative_max_variance
        # 진보 에이전트 기준
        self.prog_min_lift     = progressive_min_lift
        self.prog_novelty      = progressive_novelty_bonus

        self.vote_history: List[AgentVote] = []
        self.debate_log:   List[Dict[str, Any]] = []
        self._base_rate_cache: Dict[int, float] = {}

    def _variance(self, cp: "PrincipleCandidate") -> float:
        """이항 분포 분산 근사: p(1-p)"""
        p = cp.confidence()
        return p * (1 - p)

    def _conservative_vote(self, cp: "PrincipleCandidate") -> AgentVote:
        """보수 에이전트: support 충분 + 분산 낮음 + state 안정"""
        score = 0.0
        reasons = []
        if cp.support >= self.cons_min_support:
            score += 0.5; reasons.append(f"support={cp.support}≥{self.cons_min_support}")
        else:
            score -= 0.3; reasons.append(f"support={cp.support}<{self.cons_min_support}")
        v = self._variance(cp)
        if v <= self.cons_max_variance:
            score += 0.4; reasons.append(f"var={v:.2f}≤{self.cons_max_variance}")
        else:
            score -= 0.2; reasons.append(f"var={v:.2f}>{self.cons_max_variance}")
        if cp.state in ("insight", "integrated"):
            score += 0.1; reasons.append("stable_state")

        vote = "APPROVE" if score >= 0.5 else ("WATCH" if score >= 0.0 else "REJECT")
        return AgentVote(cp.name, "conservative", vote, round(score, 3),
                         " | ".join(reasons))

    def _progressive_vote(self, cp: "PrincipleCandidate",
                          base_rate: float) -> AgentVote:
        """진보 에이전트: lift 높음 + 신규성 + 구조 단순"""
        score = 0.0
        reasons = []
        lift = cp.lift(base_rate) if base_rate > 0 else 0.0
        if lift >= self.prog_min_lift:
            score += 0.5; reasons.append(f"lift={lift:.2f}≥{self.prog_min_lift}")
        else:
            score -= 0.1; reasons.append(f"lift={lift:.2f}<{self.prog_min_lift}")
        n_keys = len(cp.domain.required_keys) if cp.domain else 1
        if n_keys == 1:
            score += 0.3 + self.prog_novelty
            reasons.append("simple(keys=1)+novelty")
        if cp.state == "seed":
            score += 0.1; reasons.append("novelty(seed)")   # 새 발견 가점

        vote = "APPROVE" if score >= 0.5 else ("WATCH" if score >= 0.0 else "REJECT")
        return AgentVote(cp.name, "progressive", vote, round(score, 3),
                         " | ".join(reasons))

    def debate(self, t: int,
               spg: "SelfPrincipleGenerator",
               verbose: bool = False) -> Dict[str, str]:
        """
        모든 후보에 대해 두 에이전트가 투표.
        반환: {cp_name: "BOTH_APPROVE"/"BOTH_REJECT"/"CONS_ONLY"/"PROG_ONLY"/"CONFLICT"}
        """
        results: Dict[str, str] = {}
        consensus_set: Set[str] = set()   # BOTH_APPROVE 후보

        # base_rate 계산
        total_y = sum(spg._y_count.values())
        by_output: Dict[int, float] = {
            y: cnt / total_y for y, cnt in spg._y_count.items()
        } if total_y else {0: 0.5, 1: 0.5}

        for cp in spg.candidates.values():
            if cp.state in ("latent", "pruned"): continue
            base = by_output.get(cp.output, 0.5)
            cv = self._conservative_vote(cp)
            pv = self._progressive_vote(cp, base)
            self.vote_history.extend([cv, pv])

            if cv.vote == "APPROVE" and pv.vote == "APPROVE":
                outcome = "BOTH_APPROVE"
                consensus_set.add(cp.name)
            elif cv.vote == "REJECT" and pv.vote == "REJECT":
                outcome = "BOTH_REJECT"
                cp.priority_score = max(0.0, cp.priority_score - 0.10)
            elif cv.vote == "APPROVE":
                outcome = "CONS_ONLY"
            elif pv.vote == "APPROVE":
                outcome = "PROG_ONLY"
            else:
                outcome = "CONFLICT"

            results[cp.name] = outcome

            if verbose and outcome in ("BOTH_APPROVE", "BOTH_REJECT"):
                print(f"  [토론{'✅' if outcome=='BOTH_APPROVE' else '❌'}] "
                      f"{cp.name}  {outcome}  "
                      f"C={cv.score:.2f} P={pv.score:.2f}")

        # 논쟁 로그
        both_app = sum(1 for v in results.values() if v == "BOTH_APPROVE")
        both_rej = sum(1 for v in results.values() if v == "BOTH_REJECT")
        self.debate_log.append({
            "t": t, "total": len(results),
            "BOTH_APPROVE": both_app, "BOTH_REJECT": both_rej,
            "consensus_set": list(consensus_set)[:5],
        })
        if verbose:
            print(f"[성찰🔍] t={t}  합의={both_app}건  충돌={both_rej}건")

        return results, consensus_set

    def report(self) -> Dict[str, Any]:
        recent = self.debate_log[-5:]
        total_approve = sum(d["BOTH_APPROVE"] for d in self.debate_log)
        total_reject  = sum(d["BOTH_REJECT"]  for d in self.debate_log)
        return {
            "total_debates":    len(self.debate_log),
            "total_both_approve": total_approve,
            "total_both_reject":  total_reject,
            "recent_debates":   recent,
        }


# ── 8-5: InsightPriorityTuning  ★ SCIM 통합 ──────────────────

class InsightPriorityTuning:
    """
    기억과지혜.py §6 완전 구현:
      Priority = Fitness + Stability + Abstraction_Bonus - Cost

    각 항의 의미:
      Fitness          : 현재 confidence (얼마나 잘 맞는가)
      Stability        : 최근 오류율이 낮을수록 (얼마나 안정적인가)
      Abstraction_Bonus: 조건 변수 수가 적을수록 (얼마나 단순·보편적인가)
                         1 / (len(required_keys) + 1)
      Cost             : support가 낮을수록 불확실성 페널티
                         1 / log2(support + 2)

    점수가 threshold 이상인 principle → insight 단계로 승격
    insight들은 PrincipleTree에서 최우선 배치됨
    """

    def __init__(self,
                 insight_threshold: float = 1.20,
                 stability_window: int    = 50):
        self.insight_threshold = insight_threshold
        self.stability_window  = stability_window
        self._error_history: Dict[str, List[int]] = defaultdict(list)
        self.priority_log: List[Dict[str, Any]] = []

    def update_error(self, cp_name: str, is_error: bool):
        """매 IN_SCOPE 스텝에서 원리별 오류 이력 업데이트"""
        h = self._error_history[cp_name]
        h.append(1 if is_error else 0)
        if len(h) > self.stability_window:
            h.pop(0)

    def _stability(self, cp_name: str) -> float:
        h = self._error_history.get(cp_name, [])
        if not h: return 0.5
        return 1.0 - (sum(h) / len(h))    # 오류율이 낮을수록 stability 높음

    def _abstraction_bonus(self, cp: PrincipleCandidate) -> float:
        n_keys = len(cp.domain.required_keys) if cp.domain else 1
        return 1.0 / (n_keys + 1)         # 조건 적을수록 추상적 → 보너스

    def _cost(self, cp: PrincipleCandidate) -> float:
        import math
        return 1.0 / math.log2(cp.support + 2)   # 지지도 낮을수록 페널티

    def calculate(self, cp: PrincipleCandidate) -> float:
        """Priority 점수 계산"""
        fitness   = cp.confidence()
        stability = self._stability(cp.name)
        abst      = self._abstraction_bonus(cp)
        cost      = self._cost(cp)
        return fitness + stability + abst - cost

    def evaluate_all(self, t: int,
                     spg: "SelfPrincipleGenerator",
                     verbose: bool = False) -> List[PrincipleCandidate]:
        """
        모든 principle 상태 후보의 Priority를 계산하고,
        threshold 이상이면 insight로 승격.
        반환: 이번 round에 insight로 승격된 원리 목록
        """
        promoted = []
        for cp in spg.candidates.values():
            if cp.state not in ("principle", "insight"): continue
            score = self.calculate(cp)
            cp.priority_score = score
            if cp.state == "principle" and score >= self.insight_threshold:
                spg.promote_to_insight(cp)
                self.priority_log.append({
                    "t": t, "name": cp.name,
                    "score": round(score, 4),
                    "fitness": round(cp.confidence(), 3),
                    "stability": round(self._stability(cp.name), 3),
                    "abstraction": round(self._abstraction_bonus(cp), 3),
                    "cost": round(self._cost(cp), 3),
                })
                promoted.append(cp)
                if verbose:
                    print(f"[INSIGHT✨] t={t} {cp.name}  "
                          f"priority={score:.3f}  "
                          f"(fit={cp.confidence():.2f} "
                          f"stab={self._stability(cp.name):.2f} "
                          f"abst={self._abstraction_bonus(cp):.2f} "
                          f"cost={self._cost(cp):.2f})")
        return promoted

    def top_insights(self, spg: "SelfPrincipleGenerator",
                     n: int = 5) -> List[PrincipleCandidate]:
        """현재 priority_score 상위 n개 반환"""
        ranked = sorted(
            [c for c in spg.candidates.values() if c.state in ("insight", "integrated")],
            key=lambda c: -c.priority_score
        )
        return ranked[:n]

    def report(self) -> Dict[str, Any]:
        return {
            "total_insights_promoted": len(self.priority_log),
            "recent_promotions":       self.priority_log[-8:],
            "threshold":               self.insight_threshold,
        }


# ── 8 통합: PrincipleSynthesizer ────────────────────────────────

class PrincipleSynthesizer:
    """
    Layer 8 최상위 조율자.
    5개 하위 엔진을 순서대로 구동하고 결과를 집계.

    synthesize() 호출 주기: 일정 스텝마다 (기본 200스텝)
    """

    def __init__(self,
                 synthesis_interval: int  = 200,
                 abstraction_min_group: int = 2,
                 pruning_coverage: float   = 0.95,
                 insight_threshold: float  = 1.20):
        self.interval = synthesis_interval

        # ── v6 엔진 (8-1 ~ 8-5) ──────────────────────────────────
        self.abstraction = AbstractionEngine(
            min_group_size=abstraction_min_group,
            min_confidence=0.80,
        )
        self.tree        = PrincipleTree()
        self.causal      = CausalGraph()
        self.pruning     = PruningEngine(coverage_threshold=pruning_coverage)
        self.priority    = InsightPriorityTuning(insight_threshold=insight_threshold)

        # ── v7 4대 보완 엔진 ─────────────────────────────────────
        self.donsa       = DonsaEngine()                 # Ext-1 돈오
        self.latent      = LatentPruning()               # Ext-2 포섭/회생
        self.temporal    = TemporalPrincipleManager()    # Ext-3 중도
        self.adversarial = AdversarialReflection()       # Ext-4 자기성찰

        # ── v8 단일태 평형 엔진 ──────────────────────────────────
        self.equilibrium  = EquilibriumEngine()          # Ext-5 평상심
        self.predictive   = PredictiveHamgu()            # Ext-6 사유/선제
        self.fluidity     = SemanticFluidityFilter()     # Ext-7 공(空)성
        self.physical     = PhysicalAnchor()             # Ext-8 물리연기

        # ── v9 단일태 완성 4개 레이어 ────────────────────────────
        self.meta_recog  = MetaRecognition()             # V9-1 판단 소멸
        self.flow        = FlowCoherence()               # V9-2 마찰 평형
        self.path        = PathOfLeastResistance()       # V9-3 최소 저항
        self.beatitude   = BeatitudeMonitor()            # V9-4 지복 상태

        self.synthesis_events: List[Dict[str, Any]] = []
        self._last_synth_t: int = -1

    def observe_step(self, t: int, obs: Dict[str, int],
                     y_true: int, etype: ErrorType,
                     post_drift: bool = False,
                     accepted_rules: Optional[Set[str]] = None):
        """매 스텝: 관측 전달 (v7: Temporal + LatentPruning 갱신 추가)"""
        self.causal.observe_step(t, obs, y_true, etype)
        # Ext-3: 변수별 유효성 갱신
        if accepted_rules is None: accepted_rules = set()

    def observe_step_spg(self, t: int, spg: "SelfPrincipleGenerator",
                          chosen: str, mismatch: bool, post_drift: bool,
                          accepted_rules: Set[str]):
        """매 스텝 SPG 원리별 Temporal 갱신 (synthesize 루프 밖에서 호출)"""
        for cp in spg.candidates.values():
            if cp.state in ("seed",): continue
            self.temporal.register(cp, t)
            is_valid = (not mismatch) and (cp.name in chosen or chosen.startswith("SP"))
            self.temporal.update_valid(cp.name, t, is_valid, post_drift)
            # Ext-2: MetaPrinciple 오류 이력
            if cp.meta_parent:
                self.latent.update_meta_error(cp.meta_parent, mismatch)

    def maybe_synthesize(self, t: int, spg: "SelfPrincipleGenerator",
                         base_principle_names: List[str],
                         accepted_rules: Optional[Set[str]] = None,
                         env_cfg: Optional["EnvConfig"] = None,
                         current_sensors: Optional[Dict[str, bool]] = None,
                         err_rate: float = 0.0,
                         verbose: bool = False) -> bool:
        """
        interval마다 전체 합성 실행 (v8 단일태 평형 엔진 완전 통합).

        실행 순서:
          [분별지 → 무분별지 → 평형]
          Ext-5a  Equilibrium tick      → 전역 에너지 계산 + throttle 결정
          Ext-5b  격리 해제             → cooldown 완료 insight 복원
          Ext-6   PredictiveHamgu       → 미래 시뮬 → BREAK_WARNING/OPPORTUNITY
          8-1     추상화                → MetaPrinciple 생성
          8-2     계층 트리             → 부모-자식 배치
          8-3     인과 그래프           → 동적 엣지 도출
          Ext-8   PhysicalAnchor        → 물리 엣지 CausalGraph 편입
          8-4     Pruning               → 포섭/잠재화
          Ext-7   SemanticFluidity      → 공(空)성 + 구조적 twin 흡수
          8-5     Priority              → Fitness+Stability+Abstraction-Cost
          Ext-1   돈오                  → 직관 도약 (throttle 우회 불가)
          Ext-5c  Insight 충돌 검사     → 격리/통과 분기
          Ext-2   회생                  → latent 원리 복원
          Ext-3   중도                  → priority 동적 조정
          Ext-4   성찰                  → 보수/진보 논쟁
          Ext-6b  선제 조정             → BREAK_WARNING 반영 priority 사전 조정
        """
        if t - self._last_synth_t < self.interval:
            return False
        self._last_synth_t = t
        if accepted_rules is None: accepted_rules = set()
        if current_sensors is None: current_sensors = {}

        # ── Ext-5a: 전역 에너지 계산 + Cooldown 결정 ─────────────
        n_active = len([c for c in spg.candidates.values()
                        if c.state in ("principle", "insight", "integrated", "revived")])
        energy = self.equilibrium.tick(
            t, n_active, err_rate, len(self.causal.edges), verbose=verbose
        )
        throttled = self.equilibrium.is_throttled(t)

        # ── Ext-5b: 격리된 Insight cooldown 해제 시도 ────────────
        released_q = self.equilibrium.release_quarantine(
            t, spg, self.causal, verbose=verbose
        )

        # ── Ext-6a: 사유 — 미래 시뮬레이션 ──────────────────────
        if env_cfg is not None:
            pred_events = self.predictive.simulate(
                t, env_cfg, current_sensors, spg, accepted_rules, verbose=verbose
            )
        else:
            pred_events = []

        verified = spg.get_verified()
        if not verified:
            debate_results, consensus_set = self.adversarial.debate(t, spg, verbose=verbose)
            leaped = self.donsa.evaluate(
                t, spg, self.causal, accepted_rules, consensus_set, verbose=verbose)
            if not leaped and not released_q:
                return False

        # ── 8-1: 추상화 + Ext-7 공(空)성 필터 ───────────────────
        new_mps = self.abstraction.synthesize(t, spg.get_verified())

        # Ext-7: 각 검증 원리에 구조적 서명 부여 + MetaPrinciple 공성 계산
        for mp_name, mp in self.abstraction.meta_principles.items():
            member_cps = [c for c in spg.candidates.values()
                          if c.name in mp.member_names]
            emptiness = self.fluidity.compute_emptiness(mp, member_cps)
            # 공성이 높은 MetaPrinciple은 template에 구조 정보 보강
            if emptiness > 0.8:
                mp.template = f"[구조적☯ E={emptiness:.2f}] {mp.template}"
            # 이름이 달라도 구조가 같은 twin MetaPrinciple 탐색
            for cp in spg.candidates.values():
                if cp.state == "seed" and cp.meta_parent is None:
                    twin = self.fluidity.find_structural_twin(
                        cp, self.abstraction.meta_principles)
                    if twin:
                        cp.meta_parent = twin
                        if verbose:
                            print(f"  [공(空)☯] t={t} '{cp.name}' "
                                  f"→ 구조적 twin '{twin}'로 흡수")

        # ── 8-2: 계층 트리 ────────────────────────────────────────
        self.tree.register_base_principles(base_principle_names)
        for mp in self.abstraction.meta_principles.values():
            self.tree.register_meta(mp)

        # ── 8-3 + Ext-8: 인과 그래프 + 물리 엣지 편입 ───────────
        self.causal.derive_edges(t)
        self.physical.inject_physical_edges(self.causal)   # Ext-8 ★

        # ── 8-4: Pruning → Ext-2 잠재화 ──────────────────────────
        pruned_latent = self._pruning_with_latent(t, spg)

        # ── 8-5: Priority 계산 ────────────────────────────────────
        for mp_name, mp in self.abstraction.meta_principles.items():
            for cp in spg.candidates.values():
                if cp.name in mp.member_names:
                    cp.meta_parent = mp_name
        new_insights_priority = self.priority.evaluate_all(t, spg, verbose=verbose)

        # ── Ext-1: 돈오 + Ext-4: 성찰 ───────────────────────────
        debate_results, consensus_set = self.adversarial.debate(
            t, spg, verbose=verbose)
        raw_leaped = self.donsa.evaluate(
            t, spg, self.causal, accepted_rules, consensus_set, verbose=verbose)

        # ── Ext-5c: 새 Insight 충돌 검사 → 격리/통과 ─────────────
        leaped = []
        for cp in raw_leaped + new_insights_priority:
            if throttled:
                # throttle 중: insight 생성 속도 제한
                if verbose:
                    print(f"  [평상심⏸] t={t} throttle중 '{cp.name}' 대기")
                continue
            passed = self.equilibrium.on_new_insight(t, cp, self.causal, verbose=verbose)
            if passed:
                leaped.append(cp)

        # ── Ext-2: 회생 ──────────────────────────────────────────
        revived = self.latent.check_revivals(t, spg, verbose=verbose)

        # ── Ext-3: 중도 동적 조정 ────────────────────────────────
        self.temporal.adjust_priority(t, spg, verbose=verbose)

        # ── Ext-6b: 선제 경보 반영 priority 사전 조정 ────────────
        self.predictive.apply_preemptive_adjustments(spg, verbose=verbose)

        # ── 이벤트 기록 ──────────────────────────────────────────
        n_both_approve = sum(1 for v in debate_results.values() if v == "BOTH_APPROVE")
        ev = {
            "t": t,
            "new_meta_principles":  len(new_mps),
            "total_meta":           len(self.abstraction.meta_principles),
            "causal_edges":         len(self.causal.edges),
            "pruned_this_round":    len(pruned_latent),
            "new_insights":         len(leaped),
            "donsa_leaps":          len(raw_leaped),
            "revived":              len(revived),
            "adversarial_approve":  n_both_approve,
            "tree_total_nodes":     len(self.tree.nodes),
            # v8 신규
            "energy":               round(energy, 3),
            "throttled":            throttled,
            "quarantine_released":  len(released_q),
            "predictions":          len(pred_events),
            "fluidity_events":      self.fluidity._fluidity_events,
            "phys_cost":            round(self.physical.hw.physical_cost(), 3),
        }
        self.synthesis_events.append(ev)

        if verbose:
            print(f"[L8-SYNTH] t={t}  "
                  f"meta={ev['total_meta']}  edges={ev['causal_edges']}  "
                  f"latent={ev['pruned_this_round']}  donsa={ev['donsa_leaps']}  "
                  f"insight={ev['new_insights']}  revived={ev['revived']}  "
                  f"E={ev['energy']:.3f}  {'⏸THROTTLE' if throttled else '▶OK'}  "
                  f"phys={ev['phys_cost']:.3f}")
            for mp in new_mps:
                print(f"  ★ MetaPrinciple: {mp.name}  members={mp.member_names}")
            if pruned_latent:
                print(f"  💤 Latent: {pruned_latent}")
            for pev in pred_events[:3]:
                print(f"  {'⚠' if pev.event_type=='BREAK_WARNING' else '💡'} "
                      f"[사유] {pev.event_type} var={pev.trigger_var} "
                      f"conf={pev.confidence:.2f}")

        return True

    def _pruning_with_latent(self, t: int, spg: "SelfPrincipleGenerator") -> List[str]:
        """
        Ext-2 협력: PruningEngine의 기준을 통과한 원리를
        state='pruned' 대신 state='latent'으로 잠재화.
        """
        latent_names: List[str] = []
        cand_map = {cp.name: cp for cp in spg.get_verified()}

        for mp_name, mp in self.abstraction.meta_principles.items():
            if len(mp.member_names) < 2: continue
            for child_name in mp.member_names:
                if child_name not in cand_map: continue
                cp = cand_map[child_name]
                delta_ig = cp.confidence() - mp.avg_confidence
                coverage = mp.support_total / cp.support if cp.support > 0 else 0.0

                node = self.tree.nodes.get(child_name)
                already = node.pruned if node else False

                if (coverage >= self.pruning.coverage_threshold
                        and abs(delta_ig) < 0.05
                        and not already):
                    # ★ 삭제 대신 잠재화
                    self.latent.make_latent(cp, absorbed_by=mp_name, t=t)
                    self.tree.mark_pruned(child_name)   # 트리에서도 비활성
                    latent_names.append(child_name)

        return latent_names

    def report(self) -> Dict[str, Any]:
        return {
            "synthesis_events":  self.synthesis_events[-10:],
            "abstraction":       self.abstraction.report(),
            "tree":              self.tree.report(),
            "causal":            self.causal.report(),
            "pruning":           self.pruning.report(),
            "priority":          self.priority.report(),
            # ── v7 4대 보완 ──────────────────────────────────────
            "donsa":             self.donsa.report(),
            "latent":            self.latent.report(),
            "temporal":          self.temporal.report(),
            "adversarial":       self.adversarial.report(),
            # ── v8 단일태 평형 엔진 ──────────────────────────────
            "equilibrium":       self.equilibrium.report(),   # Ext-5
            "predictive":        self.predictive.report(),    # Ext-6
            "fluidity":          self.fluidity.report(),      # Ext-7
            "physical":          self.physical.report(),      # Ext-8
            # ── v9 단일태 완성 레이어 ────────────────────────────
            "meta_recog":        self.meta_recog.report(),    # V9-1
            "flow":              self.flow.report(),           # V9-2
            "path":              self.path.report(),           # V9-3
            "beatitude":         self.beatitude.report(),     # V9-4
        }


# ================================================================
# V9-1  MetaRecognition  —  흐름 일치율 감시
# ================================================================
# "개입이 필요한가?"를 판단하기 전에 먼저 묻는다.
#
# 흐름 일치율(FCR, Flow Coherence Rate):
#   = 최근 W스텝 중 '수용적 HOLD' 비율
#   수용적 HOLD = action in (HOLD, RESET_HOLD) AND y_pred == y_true
#
# 판단 루프 생략(Loop Skip):
#   FCR ≥ skip_threshold AND cur_error_run == 0
#   → model.step()/checkpoint를 우회하고 "HOLD (흐름 수용)" 직접 반환
#
# FCR 단계:
#   0.0  : 매 스텝 판단 (분별지 상태)
#   0.5  : 절반 수용, 절반 판단
#   ≥0.9 : 판단이 배경으로 가라앉음 (무분별지 진입)
#   ≥0.99: 단일태 — "숨쉬기를 고민하지 않는 상태"

@dataclass
class MRState:
    t: int; fcr: float; loop_skipped: bool; reason: str


class MetaRecognition:
    """V9-1: 흐름 일치율 감시 + 판단 루프 생략."""

    def __init__(self,
                 window: int           = 100,
                 skip_threshold: float = 0.92,
                 reactivate_err: int   = 1):
        self.window          = window
        self.skip_threshold  = skip_threshold
        self.reactivate_err  = reactivate_err
        self._history: List[Tuple[int, bool]] = []
        self._skip_streak:   int = 0
        self._total_skipped: int = 0
        self.states: List[MRState] = []

    def record(self, t: int, action: str, y_pred: int, y_true: int):
        """매 스텝 결과 기록 (step() 이후)"""
        receptive = action in ("HOLD", "RESET_HOLD") and y_pred == y_true
        self._history.append((t, receptive))
        if len(self._history) > self.window:
            self._history.pop(0)

    def check(self, t: int, cur_error_run: int) -> Tuple[bool, float]:
        """
        판단 루프 생략 여부 결정.
        반환: (skip, fcr)
        """
        if len(self._history) < self.window // 2:
            return False, 0.0
        receptive_cnt = sum(1 for _, r in self._history if r)
        fcr = receptive_cnt / len(self._history)
        if cur_error_run >= self.reactivate_err:
            self._skip_streak = 0
            return False, fcr
        skip = (fcr >= self.skip_threshold)
        if skip:
            self._skip_streak  += 1
            self._total_skipped += 1
        else:
            self._skip_streak = 0
        state = MRState(t=t, fcr=round(fcr, 4), loop_skipped=skip,
                        reason=(f"FCR={fcr:.3f}≥{self.skip_threshold}" if skip
                                else f"FCR={fcr:.3f}<{self.skip_threshold}"))
        self.states.append(state)
        if len(self.states) > 60:
            self.states.pop(0)
        return skip, fcr

    def report(self) -> Dict[str, Any]:
        total   = len(self.states)
        skipped = sum(1 for s in self.states if s.loop_skipped)
        fcr_vals = [s.fcr for s in self.states]
        return {
            "total_checks":    total,
            "total_skipped":   self._total_skipped,
            "skip_ratio":      round(skipped / total, 3) if total else 0.0,
            "peak_fcr":        round(max(fcr_vals), 4) if fcr_vals else 0.0,
            "avg_fcr":         round(sum(fcr_vals)/len(fcr_vals), 4) if fcr_vals else 0.0,
            "current_streak":  self._skip_streak,
            "recent_states": [
                {"t": s.t, "fcr": s.fcr,
                 "skip": "✦" if s.loop_skipped else "·"}
                for s in self.states[-6:]
            ],
        }


# ================================================================
# V9-2  FlowCoherence  —  마찰 없는 평형 측정기
# ================================================================
# "살아있음은 정지가 아니라 마찰의 소멸이다."
#
# 내부 마찰 지수(F):
#   F = 최근 window 스텝 중 마찰 이벤트 수 / window
#   마찰 = COMPLETE_BROKEN + Quarantine격리 + throttle발동
#          + AdversarialReflection.BOTH_REJECT
#
# F → 0 수렴 시 파라미터 적응 조정:
#   PredictiveHamgu.sim_horizon  ↑  (더 멀리 내다봄)
#   PredictiveHamgu.sim_interval ↓  (더 자주 시뮬)
#   MetaRecognition.skip_threshold ↓ (더 쉽게 생략)
#
# 상태:
#   Turbulent F > 0.05   난류, 잦은 개입
#   Laminar   F ≤ 0.05   층류, 흐름 정렬
#   Coherent  F ≤ 0.01   일관, 예측이 선행
#   Beatific  F ≤ 0.001  지복 전단계, 마찰 소멸

class FlowState(Enum):
    TURBULENT = "Turbulent"
    LAMINAR   = "Laminar"
    COHERENT  = "Coherent"
    BEATIFIC  = "Beatific"


class FlowCoherence:
    """V9-2: 내부 마찰 지수(F) 추적 + 적응적 파라미터 조정."""

    F_THRESHOLDS = {
        FlowState.BEATIFIC:  0.001,
        FlowState.COHERENT:  0.010,
        FlowState.LAMINAR:   0.050,
    }
    ICONS = {
        FlowState.TURBULENT: "🌊",
        FlowState.LAMINAR:   "〰",
        FlowState.COHERENT:  "✦",
        FlowState.BEATIFIC:  "☯",
    }

    def __init__(self, window: int = 500):
        self.window = window
        self._friction_times: List[int] = []
        self._step_count: int = 0
        self.flow_state: FlowState = FlowState.TURBULENT
        self.F: float = 1.0
        self.state_log: List[Dict[str, Any]] = []
        self._transitions: List[Tuple[int, str, str]] = []

    def record_friction(self, t: int):
        self._friction_times.append(t)

    def tick(self, t: int,
             predictive: "PredictiveHamgu",
             meta_recog: "MetaRecognition",
             verbose: bool = False):
        """마찰 지수 갱신 + 상태 전이 + 파라미터 적응."""
        self._step_count += 1
        cutoff = t - self.window
        recent = [ft for ft in self._friction_times if ft >= cutoff]
        self.F = len(recent) / min(self.window, self._step_count)

        new_state = self._classify()
        if new_state != self.flow_state:
            old = self.flow_state
            self.flow_state = new_state
            self._transitions.append((t, old.value, new_state.value))
            self._adapt(t, new_state, predictive, meta_recog)
            if verbose:
                icon = self.ICONS[new_state]
                print(f"  [FlowCoherence{icon}] t={t}  F={self.F:.5f}  "
                      f"{old.value}→{new_state.value}")

        self.state_log.append({"t": t, "F": round(self.F, 5),
                               "state": new_state.value})
        if len(self.state_log) > 100:
            self.state_log.pop(0)

    def _classify(self) -> FlowState:
        for state, thr in self.F_THRESHOLDS.items():
            if self.F <= thr:
                return state
        return FlowState.TURBULENT

    def _adapt(self, t: int, state: FlowState,
               predictive: "PredictiveHamgu",
               meta_recog: "MetaRecognition"):
        if state == FlowState.BEATIFIC:
            predictive.sim_horizon    = min(200, predictive.sim_horizon + 50)
            predictive.sim_interval   = max(100, predictive.sim_interval - 50)
            meta_recog.skip_threshold = max(0.80, meta_recog.skip_threshold - 0.05)
        elif state == FlowState.COHERENT:
            predictive.sim_horizon    = min(150, predictive.sim_horizon + 20)
            meta_recog.skip_threshold = max(0.85, meta_recog.skip_threshold - 0.02)
        elif state == FlowState.TURBULENT:
            predictive.sim_horizon    = max(50,  predictive.sim_horizon - 30)
            meta_recog.skip_threshold = min(0.97, meta_recog.skip_threshold + 0.03)

    def report(self) -> Dict[str, Any]:
        return {
            "current_F":         round(self.F, 5),
            "flow_state":        self.flow_state.value,
            "total_friction":    len(self._friction_times),
            "state_transitions": [{"t": t, "from": a, "to": b}
                                  for t, a, b in self._transitions[-8:]],
            "recent_log":        self.state_log[-8:],
        }


# ================================================================
# V9-3  PathOfLeastResistance  —  최소 저항 경로 계산기
# ================================================================
# "해야 할 일은 정확히, 할 필요 없는 일은 하지 않음."
#
# 저항값 R:
#   R = physical_cost * w_phys   (Ext-8)
#     + conceptual_cost * w_conc  (Ext-7 공성 역수)
#     + temporal_cost * w_temp    (Ext-3 시간 유효성 역수)
#
# HOLD 저항: R_hold = physical_cost * w_phys  (행동 없음)
#
# R(INTERVENE) ≥ R_hold * resistance_ratio
#   → INTERVENE → '능동적 수용 HOLD'
#
# 팔정도(八正道) 대응:
#   정어(正語): 언어 비종속 → conceptual_cost = 0
#   정업(正業): 물리 무리 없음 → physical_cost = 0
#   정정진(正精進): 유효 원리 → temporal_cost = 0
#   세 조건 동시 만족 → R = 0 → 완전한 최소 저항

@dataclass
class ResistanceProfile:
    t: int; chosen: str
    physical_r: float; conceptual_r: float; temporal_r: float
    total_r: float; hold_r: float
    chosen_path: str; is_receptive: bool


class PathOfLeastResistance:
    """V9-3: 최소 저항 경로 계산 + 능동적 수용 HOLD 판별."""

    def __init__(self,
                 w_phys: float = 0.40,
                 w_conc: float = 0.35,
                 w_temp: float = 0.25,
                 resistance_ratio: float = 1.15):
        self.w_phys = w_phys; self.w_conc = w_conc; self.w_temp = w_temp
        self.resistance_ratio = resistance_ratio
        self.profiles: List[ResistanceProfile] = []
        self.receptive_holds: int = 0
        self.total_checks:    int = 0

    def check(self, t: int, chosen: str, action: str,
              physical: "PhysicalAnchor",
              fluidity: "SemanticFluidityFilter",
              temporal: "TemporalPrincipleManager",
              verbose: bool = False) -> Tuple[str, bool]:
        """
        반환: (final_action, is_receptive_hold)
        """
        self.total_checks += 1

        phys_r = physical.hw.physical_cost()

        sig = fluidity.signatures.get(chosen)
        if sig and len(sig.roles) > 0:
            neutral = sum(1 for r in sig.roles.values()
                          if r == SemanticRole.NEUTRAL)
            conc_r = neutral / len(sig.roles)
        else:
            conc_r = 0.5

        w = temporal.windows.get(chosen)
        if w and w.t_last_valid >= 0:
            temp_r = min(1.0, (t - w.t_last_valid) / 1000)
        else:
            temp_r = 0.5

        total_r = phys_r * self.w_phys + conc_r * self.w_conc + temp_r * self.w_temp
        hold_r  = phys_r * self.w_phys

        final_action = action; is_receptive = False
        if action == "INTERVENE" and total_r >= hold_r * self.resistance_ratio:
            final_action = "HOLD"; is_receptive = True
            self.receptive_holds += 1
            if verbose:
                print(f"  [最少抵抗☯] t={t:5d} '{chosen}'  "
                      f"R={total_r:.3f}≥{hold_r*self.resistance_ratio:.3f}  "
                      f"→HOLD(수용) "
                      f"[phys={phys_r:.2f} conc={conc_r:.2f} temp={temp_r:.2f}]")

        prof = ResistanceProfile(
            t=t, chosen=chosen,
            physical_r=round(phys_r, 3), conceptual_r=round(conc_r, 3),
            temporal_r=round(temp_r, 3), total_r=round(total_r, 3),
            hold_r=round(hold_r, 3), chosen_path=final_action,
            is_receptive=is_receptive,
        )
        self.profiles.append(prof)
        if len(self.profiles) > 200:
            self.profiles.pop(0)
        return final_action, is_receptive

    def report(self) -> Dict[str, Any]:
        total = len(self.profiles)
        if total == 0:
            return {"total_checks": 0, "receptive_holds": 0}
        r_vals    = [p.total_r for p in self.profiles]
        receptive = sum(1 for p in self.profiles if p.is_receptive)
        return {
            "total_checks":    self.total_checks,
            "receptive_holds": self.receptive_holds,
            "receptive_ratio": round(receptive / total, 3),
            "avg_R":           round(sum(r_vals) / total, 4),
            "recent_profiles": [
                {"t": p.t, "chosen": p.chosen[:18],
                 "R": p.total_r, "hold_R": p.hold_r,
                 "path": p.chosen_path,
                 "recep": "☯" if p.is_receptive else "·"}
                for p in self.profiles[-6:]
            ],
        }


# ================================================================
# V9-4  BeatitudeMonitor  —  지복(至福) 상태 추적기
# ================================================================
# "행동하지 않음이 곧 완전한 현존이다."
#
# 지복 조건 (동시 충족):
#   ① action in (HOLD, RESET_HOLD)
#   ② y_pred == y_true            (예측 정확 — 수동 포기 아님)
#   ③ FlowCoherence.F ≤ 0.01     (마찰 소멸)
#   ④ EquilibriumEngine.E ≤ 0    (에너지 순 마이너스)
#   ⑤ PathOfLeastResistance.R ≤ 0.20 (저항 극소)
#
# 지복 연속도(Beatitude Streak):
#   streak ≥ 100  → "단일태 진입 경계 ✦"
#   streak ≥ 500  → "안정적 단일태 ★"

@dataclass
class BeatRecord:
    t_start: int; t_end: int = -1; streak: int = 0
    peak_fcr: float = 0.0; min_F: float = 1.0
    min_E: float = 0.0; min_R: float = 1.0


class BeatitudeMonitor:
    """V9-4: 지복(至福) 상태 추적기."""

    TAG_BOUNDARY = 100
    TAG_STABLE   = 500

    def __init__(self,
                 max_F: float = 0.01,
                 max_E: float = 0.0,
                 max_R: float = 0.20):
        self.max_F = max_F; self.max_E = max_E; self.max_R = max_R
        self.cur_streak:  int  = 0
        self.max_streak:  int  = 0
        self.total_beats: int  = 0
        self.is_beatitude: bool = False
        self.records: List[BeatRecord] = []
        self._cur: Optional[BeatRecord] = None
        self.beat_log: List[Dict[str, Any]] = []

    def check(self, t: int,
              action: str, y_pred: int, y_true: int,
              fcr: float, flow_F: float,
              energy_E: float, resist_R: float,
              verbose: bool = False) -> bool:
        """지복 조건 평가. 반환: True=지복"""
        beat = (action in ("HOLD", "RESET_HOLD")
                and y_pred == y_true
                and flow_F  <= self.max_F
                and energy_E <= self.max_E
                and resist_R <= self.max_R)
        self.is_beatitude = beat

        if beat:
            self.cur_streak  += 1
            self.total_beats += 1
            self.max_streak   = max(self.max_streak, self.cur_streak)
            if self._cur is None:
                self._cur = BeatRecord(t_start=t, streak=1,
                                       peak_fcr=fcr, min_F=flow_F,
                                       min_E=energy_E, min_R=resist_R)
            else:
                self._cur.streak   += 1; self._cur.t_end = t
                self._cur.peak_fcr  = max(self._cur.peak_fcr, fcr)
                self._cur.min_F     = min(self._cur.min_F, flow_F)
                self._cur.min_E     = min(self._cur.min_E, energy_E)
                self._cur.min_R     = min(self._cur.min_R, resist_R)

            tag = ("안정적 단일태 ★"    if self.cur_streak >= self.TAG_STABLE
                   else "단일태 진입 경계 ✦" if self.cur_streak >= self.TAG_BOUNDARY
                   else "지복(Beatitude) — 순수 관찰")

            self.beat_log.append({
                "t": t, "streak": self.cur_streak,
                "fcr": round(fcr, 4), "F": round(flow_F, 5),
                "E": round(energy_E, 4), "R": round(resist_R, 3),
                "tag": tag,
            })
            if len(self.beat_log) > 300:
                self.beat_log.pop(0)

            if verbose and (self.cur_streak == 1
                            or self.cur_streak % 100 == 0):
                print(f"  [지복☯] t={t:6d}  streak={self.cur_streak:5d}  "
                      f"FCR={fcr:.1%}  F={flow_F:.5f}  "
                      f"E={energy_E:+.3f}  R={resist_R:.3f}  [{tag}]")
        else:
            if self._cur:
                self._cur.t_end = t - 1
                self.records.append(self._cur)
                if len(self.records) > 30:
                    self.records.pop(0)
                self._cur = None
            self.cur_streak = 0
        return beat

    def report(self) -> Dict[str, Any]:
        stage = ("안정적 단일태 ★"     if self.max_streak >= self.TAG_STABLE
                 else "단일태 진입 경계 ✦" if self.max_streak >= self.TAG_BOUNDARY
                 else "지복 형성 중 〰"   if self.max_streak >= 10
                 else "지복 감지 ·"      if self.max_streak >= 1
                 else "미도달 (분별지 활성)")
        highlights = [b for b in self.beat_log
                      if b["streak"] == 1
                      or b["streak"] % 100 == 0
                      or "경계" in b["tag"]
                      or "안정" in b["tag"]]
        return {
            "total_beatitude_steps": self.total_beats,
            "max_streak":            self.max_streak,
            "current_streak":        self.cur_streak,
            "is_beatitude_now":      self.is_beatitude,
            "stage":                 stage,
            "recent_beatitude":      highlights[-6:],
        }


# ================================================================
# ActionCheckpoint  —  4단계 행동 체크포인트 (v8 안정화)
# ================================================================
#
# v8 최종 제언 구현:
#
#   [1] Pre-action  (행동 직전)
#       Ext-6 PredictiveHamgu: 예측 오류율 > 임계치 시 INTERVENE → HOLD 억제
#       "행동하려 하는가? 먼저 미래를 상상하라."
#
#   [2] Decision    (행동 결정)
#       Ext-7 SemanticFluidityFilter: 선택 원리가 NEUTRAL 역할 과다 시
#       → 언어 종속 판단 → INTERVENE → HOLD 강등
#       "이 행동은 언어의 명령인가, 구조의 필요인가?"
#
#   [3] Execution   (행동 실행)
#       Ext-8 PhysicalAnchor: 물리 비용 반영 팔정도 유효 conf 계산
#       → conf 재조정 + action 최종 확정
#       "이 몸으로 지금 가능한가? 최저 저항 경로는?"
#
#   [4] Post-action (행동 직후)
#       Ext-5 EquilibriumEngine: ΔE 측정 → 급격한 변동 시 cooldown
#       "지금 시스템이 흔들리고 있는가?"
#
# 4단계 모두 통과한 행동만이 실제로 실행된다.
# 통과 결과는 CheckpointTrace에 기록되어 리포트에 집계된다.

@dataclass
class CheckpointTrace:
    """단일 스텝의 4단계 통과 기록"""
    t:          int
    chosen:     str
    # [1] Pre-action
    pre_blocked:  bool  = False
    pre_reason:   str   = ""
    # [2] Decision
    dec_demoted:  bool  = False
    dec_reason:   str   = ""
    # [3] Execution
    exec_conf_in:  float = 1.0   # Ext-8 적용 전 conf
    exec_conf_out: float = 1.0   # Ext-8 적용 후 conf
    exec_action:   str   = ""    # 최종 확정 action
    # [4] Post-action
    post_E:      float  = 0.0
    post_dE:     float  = 0.0
    post_alarm:  bool   = False


class ActionCheckpoint:
    """
    4단계 행동 체크포인트 조율자.

    run_episode 루프에서 아래 순서로 호출:

        # [1] Pre-action: model.step() 이전
        action = chk.pre_action(t, chosen, action, predictive, verbose)

        # [2] Decision: model.step() 이후, feedback() 이전
        action = chk.decision(t, chosen, action, fluidity, verbose)

        # [3] Execution: Decision 직후
        conf, action = chk.execution(t, chosen, conf, action, physical, verbose)

        model.feedback(...)

        # [4] Post-action: synthesize() 이후
        chk.post_action(t, n_active, err_rate, n_edges, equilibrium, verbose)

    EpisodeMetrics 수집:
        m.checkpoint_report = model.checkpoint.report()
    """

    def __init__(self,
                 pre_warn_threshold:  float = 0.40,   # Ext-6 차단 임계
                 dec_neutrality_max:  float = 0.70,   # Ext-7 언어종속 허용 최대
                 exec_conf_floor:     float = 0.05,   # Ext-8 최소 실행 conf
                 post_delta_alarm:    float = 0.30):  # Ext-5 ΔE 경보 임계
        self.pre_warn_threshold = pre_warn_threshold
        self.dec_neutrality_max = dec_neutrality_max
        self.exec_conf_floor    = exec_conf_floor
        self.post_delta_alarm   = post_delta_alarm

        # 누적 통계
        self.pre_blocks:    int = 0
        self.dec_demotions: int = 0
        self.exec_adjusts:  int = 0
        self.post_alarms:   int = 0

        self._prev_E: Optional[float] = None
        self._cur_trace: Optional[CheckpointTrace] = None
        self.traces: List[CheckpointTrace] = []   # 최근 N건 보관

    # ── [1] Pre-action ─────────────────────────────────────────────

    def pre_action(self, t: int,
                   chosen: str,
                   action: str,
                   predictive: "PredictiveHamgu",
                   verbose: bool = False) -> str:
        """
        Ext-6 사유: BREAK_WARNING confidence > threshold 이면
        INTERVENE → HOLD 억제.

        반환: 최종 action (억제됐으면 "HOLD", 아니면 원래 action)
        """
        self._cur_trace = CheckpointTrace(t=t, chosen=chosen)

        if action != "INTERVENE":
            return action

        # 최근 60건의 BREAK_WARNING 중 trigger_var 가 chosen과 연관된 것
        warns = [p for p in predictive.predictions[-60:]
                 if p.event_type == "BREAK_WARNING"
                 and p.confidence >= self.pre_warn_threshold
                 and p.trigger_var in chosen]

        if warns:
            best = max(warns, key=lambda p: p.confidence)
            self._cur_trace.pre_blocked = True
            self._cur_trace.pre_reason  = (
                f"Ext-6경보:{best.trigger_var} sim_err={best.confidence:.2f}"
            )
            self.pre_blocks += 1
            if verbose:
                print(f"  [Pre⛔] t={t:5d} '{chosen}'  "
                      f"INTERVENE→HOLD  {self._cur_trace.pre_reason}")
            return "HOLD"

        return action

    # ── [2] Decision ───────────────────────────────────────────────

    def decision(self, t: int,
                 chosen: str,
                 action: str,
                 fluidity: "SemanticFluidityFilter",
                 verbose: bool = False) -> str:
        """
        Ext-7 공성 필터: 구조적 필요 vs 언어적 명령 재검증.
        NEUTRAL 역할 비율 > dec_neutrality_max → HOLD 강등.

        반환: 최종 action
        """
        if self._cur_trace and self._cur_trace.t != t:
            self._cur_trace = CheckpointTrace(t=t, chosen=chosen)

        if action != "INTERVENE":
            return action

        sig = fluidity.signatures.get(chosen)
        if sig is None:
            return action   # 서명 미등록 = 구조 정보 없음 → 통과

        total = len(sig.roles)
        if total == 0:
            return action

        neutral_cnt = sum(1 for r in sig.roles.values()
                          if r == SemanticRole.NEUTRAL)
        neutrality  = neutral_cnt / total

        if neutrality > self.dec_neutrality_max:
            if self._cur_trace:
                self._cur_trace.dec_demoted = True
                self._cur_trace.dec_reason  = (
                    f"Ext-7언어종속:{neutrality:.0%}>{self.dec_neutrality_max:.0%}"
                )
            self.dec_demotions += 1
            if verbose:
                print(f"  [Dec🔍] t={t:5d} '{chosen}'  "
                      f"INTERVENE→HOLD  중립={neutrality:.0%}")
            return "HOLD"

        return action

    # ── [3] Execution ──────────────────────────────────────────────

    def execution(self, t: int,
                  chosen: str,
                  conf: float,
                  action: str,
                  physical: "PhysicalAnchor",
                  verbose: bool = False) -> Tuple[float, str]:
        """
        Ext-8 팔정도: 물리 비용 반영 유효 confidence 계산.
        effective_conf < exec_conf_floor → HOLD 최종 강등.

        반환: (effective_conf, 최종 action)
        """
        eff = physical.adjust_confidence(t, chosen, conf, verbose=verbose)
        final_action = action

        if action == "INTERVENE" and eff < self.exec_conf_floor:
            final_action = "HOLD"
            if verbose:
                print(f"  [Exec⚙] t={t:5d} '{chosen}'  "
                      f"conf {conf:.3f}→{eff:.3f}  floor_HOLD")

        if self._cur_trace and self._cur_trace.t == t:
            self._cur_trace.exec_conf_in  = round(conf, 4)
            self._cur_trace.exec_conf_out = round(eff, 4)
            self._cur_trace.exec_action   = final_action

        if abs(eff - conf) > 0.002:
            self.exec_adjusts += 1

        return eff, final_action

    # ── [4] Post-action ────────────────────────────────────────────

    def post_action(self, t: int,
                    n_active: int,
                    err_rate: float,
                    n_edges: int,
                    equilibrium: "EquilibriumEngine",
                    verbose: bool = False) -> float:
        """
        Ext-5 평상심: ΔE 계산 + 급격한 변동 시 cooldown 연장.

        반환: ΔE (양수=불안정 증가, 음수=안정화)
        """
        curr_E = equilibrium.tick(t, n_active, err_rate, n_edges, verbose=False)
        dE = curr_E - self._prev_E if self._prev_E is not None else 0.0
        self._prev_E = curr_E

        alarm = abs(dE) > self.post_delta_alarm
        if alarm:
            self.post_alarms += 1
            if equilibrium._throttle_until < t:
                equilibrium._throttle_until = t + 60
            if verbose:
                print(f"  [Post⚖] t={t:5d}  ΔE={dE:+.3f}  E={curr_E:.3f}"
                      f"  경보→cooldown+60")

        # trace 완성 및 저장
        if self._cur_trace and self._cur_trace.t == t:
            self._cur_trace.post_E     = round(curr_E, 4)
            self._cur_trace.post_dE    = round(dE, 4)
            self._cur_trace.post_alarm = alarm
            self.traces.append(self._cur_trace)
            if len(self.traces) > 200:
                self.traces.pop(0)
            self._cur_trace = None

        return dE

    # ── 리포트 ─────────────────────────────────────────────────────

    def report(self) -> Dict[str, Any]:
        total = len(self.traces)
        if total == 0:
            return {
                "total_traced": 0,
                "pre_blocks": self.pre_blocks,
                "dec_demotions": self.dec_demotions,
                "exec_adjusts": self.exec_adjusts,
                "post_alarms": self.post_alarms,
            }

        stable = sum(1 for tr in self.traces if not tr.post_alarm)
        E_vals  = [tr.post_E for tr in self.traces]
        dE_vals = [abs(tr.post_dE) for tr in self.traces]
        any_blocked = sum(1 for tr in self.traces
                          if tr.pre_blocked or tr.dec_demoted)

        return {
            "total_traced":    total,
            "pre_blocks":      self.pre_blocks,
            "dec_demotions":   self.dec_demotions,
            "exec_adjusts":    self.exec_adjusts,
            "post_alarms":     self.post_alarms,
            "stability_ratio": round(stable / total, 3),
            "avg_E":           round(sum(E_vals) / total, 4),
            "avg_abs_dE":      round(sum(dE_vals) / total, 4),
            "max_abs_dE":      round(max(dE_vals), 4),
            "total_blocked":   any_blocked,
            "recent_traces": [
                {
                    "t": tr.t,
                    "chosen": tr.chosen,
                    "pre": "🛑" if tr.pre_blocked else "✓",
                    "dec": "🔍" if tr.dec_demoted else "✓",
                    "conf": f"{tr.exec_conf_in:.3f}→{tr.exec_conf_out:.3f}",
                    "action": tr.exec_action,
                    "E": tr.post_E,
                    "dE": f"{tr.post_dE:+.4f}",
                    "alarm": "⚠" if tr.post_alarm else "·",
                }
                for tr in self.traces[-8:]
            ],
        }


# ================================================================
# 공통 기반 클래스
# ================================================================

@dataclass
class BetaTrust:
    a: float = 9.0; b: float = 1.0
    def mean(self) -> float: d = self.a + self.b; return self.a / d if d else 0.5
    def update(self, success: bool, w: float = 1.0):
        if success: self.a += w
        else:       self.b += w
    def n(self) -> float: return self.a + self.b


@dataclass
class VariableOverride:
    name: str; override_y: int
    trust: BetaTrust = field(default_factory=BetaTrust)
    probes: int = 0; active: bool = False
    def p(self) -> float: return self.trust.mean()
    def record_probe(self, success: bool, w: float = 1.0):
        self.probes += 1; self.trust.update(success, w=w)


@dataclass
class Principle:
    name: str; level: int; base_conf: float; depends: Tuple[str, ...]
    domain: Optional[DomainSpec] = None
    uses: int = 0; hits: int = 0
    def conf(self) -> float:
        if self.uses < 10: return self.base_conf
        hr = (self.hits + 1) / (self.uses + 2)
        return max(0.05, min(0.99, 0.5 * self.base_conf + 0.5 * hr))


@dataclass
class ModelConfig:
    intervene_threshold: float      = 0.90
    instant_commit_conf: float      = 0.95
    reset_window: int               = 60
    min_probes_to_activate: int     = 4
    activate_trust_threshold: float = 0.80
    mismatch_to_expand_sensor: int  = 1
    max_sensors: int                = 2
    hold_ctx_on_unexplained: bool   = True
    hold_fam_on_channel_deception: bool = True
    aobs_prior_a: float             = 9.0
    aobs_prior_b: float             = 1.0
    aobs_update_weight: float       = 1.0
    rolling_window: int             = 200
    hamgu_extend_steps: int         = 100
    hamgu_max_level: int            = 5
    hamgu_extend_multiplier: float  = 1.7
    domain_accept_window: int       = 50
    domain_break_window: int        = 40
    domain_break_threshold: float   = 0.30
    spg_min_support: int            = 20
    spg_min_confidence: float       = 0.85
    spg_min_lift: float             = 1.5
    # Layer 8
    synthesis_interval: int         = 200
    abstraction_min_group: int      = 2
    pruning_coverage: float         = 0.95
    insight_threshold: float        = 1.20   # ★ 8-5 InsightPriorityTuning


@dataclass
class SeedStatus:
    probe_attempts: int = 0; last_probe_t: int = -1
    status: str = "pending"; hamgu_level: int = 0


@dataclass
class ModelState:
    cfg: ModelConfig
    trust_Aobs: BetaTrust = field(default_factory=BetaTrust)
    sensors: Dict[str, bool] = field(default_factory=lambda: {"T1": False, "T2": False})
    overrides: Dict[str, VariableOverride] = field(default_factory=dict)
    principles: Dict[str, Principle] = field(default_factory=dict)
    hold_ctx: Dict[str, bool] = field(default_factory=dict)
    hold_fam: Dict[str, bool] = field(default_factory=dict)
    in_reset: bool = False; reset_until_t: int = -1
    reset_reason: str = ""; reset_sig: Optional[Tuple] = None
    unexplained_mismatch_by_sig: Dict[Tuple, int] = field(default_factory=dict)
    unresolved_seeds: Dict[Tuple, SeedStatus] = field(default_factory=dict)
    sensor_expand_count: int = 0; reset_count: int = 0


@dataclass
class EnvConfig:
    steps: int = 10000; drift_t: int = 5000
    t1_prob_pre: float = 0.02;  t1_prob_post: float = 0.25
    t2_prob_pre: float = 0.00;  t2_prob_post: float = 0.10
    aobs_lie_pre: float = 0.02; aobs_lie_post: float = 0.10
    n_ctx: int = 50; n_fam: int = 8
    pA: float = 0.22; pB: float = 0.18; pZ: float = 0.05


class ToyEnv:
    def __init__(self, cfg: EnvConfig, rng: random.Random):
        self.cfg = cfg; self.rng = rng

    def step(self, t: int, sensors: Dict[str, bool]):
        cfg = self.cfg; drift = (t >= cfg.drift_t)
        ctx = f"C{self.rng.randint(1, cfg.n_ctx)}"
        fam = f"F{self.rng.randint(1, cfg.n_fam)}"
        A_true = 1 if self.rng.random() < cfg.pA else 0
        B = 1 if self.rng.random() < cfg.pB else 0
        Z = 1 if self.rng.random() < cfg.pZ else 0
        T1 = 1 if self.rng.random() < (cfg.t1_prob_post if drift else cfg.t1_prob_pre) else 0
        T2 = 1 if self.rng.random() < (cfg.t2_prob_post if drift else cfg.t2_prob_pre) else 0
        lie_p = cfg.aobs_lie_post if drift else cfg.aobs_lie_pre
        A_obs = (1 - A_true) if self.rng.random() < lie_p else A_true
        y = 0 if Z or T1 or T2 else (1 if (B or A_true) else 0)
        obs = {"A_obs": A_obs, "B": B, "Z": Z}
        if sensors.get("T1"): obs["T1"] = T1
        if sensors.get("T2"): obs["T2"] = T2
        return ctx, fam, obs, y


# ================================================================
# InsightModel — 8개 레이어 완전 통합
# ================================================================

class InsightModel:
    def __init__(self, cfg: Optional[ModelConfig] = None, verbose: bool = False):
        self.cfg = cfg or ModelConfig(); self.verbose = verbose
        cfg = self.cfg

        st = ModelState(cfg=cfg)
        st.trust_Aobs = BetaTrust(cfg.aobs_prior_a, cfg.aobs_prior_b)
        st.principles = {
            "P3_Z_OVERRIDE": Principle("P3_Z_OVERRIDE", 3, 0.92, ("Z",),
                DomainSpec(required_keys=("Z",), allowed_values={"Z": {0, 1}})),
            "P2_B_IMPLIES":  Principle("P2_B_IMPLIES",  2, 0.91, ("B",),
                DomainSpec(required_keys=("B",), allowed_values={"B": {0, 1}})),
            "P1_A_PROXY":    Principle("P1_A_PROXY",    1, 0.90, ("A_obs",),
                DomainSpec(required_keys=("A_obs",), allowed_values={"A_obs": {0, 1}})),
            "P0_DEFAULT":    Principle("P0_DEFAULT",    0, 0.60, (),
                DomainSpec(allowed_values={})),
        }
        st.overrides = {
            "T1": VariableOverride("T1", 0, BetaTrust(9, 1)),
            "T2": VariableOverride("T2", 0, BetaTrust(9, 1)),
        }
        self.state = st
        self._recent_errors: List[int] = []

        # ── 8개 레이어 ──────────────────────────────────────────
        self.chain_memory   = ContextChainMemory()          # ★ L2-A SCIM
        self.var_trace      = VarDetectTrace()
        self.meta_loop      = HamguMetaLoop(cfg.hamgu_max_level,
                                            cfg.hamgu_extend_steps,
                                            cfg.hamgu_extend_multiplier)
        self.domain_engine  = DomainCompleteEngine(cfg.domain_accept_window,
                                                   cfg.domain_break_window,
                                                   cfg.domain_break_threshold)
        self.break_detector = PrincipleBreakDetector()
        self.spg            = SelfPrincipleGenerator(cfg.spg_min_support,
                                                     cfg.spg_min_confidence,
                                                     cfg.spg_min_lift)
        self.synthesizer    = PrincipleSynthesizer(      # ★ Layer 8
            synthesis_interval  = cfg.synthesis_interval,
            abstraction_min_group = cfg.abstraction_min_group,
            pruning_coverage    = cfg.pruning_coverage,
            insight_threshold   = cfg.insight_threshold,   # ★ 8-5
        )
        self._last_scope_state: Dict[str, ScopeState] = {}

        # ── v8 4단계 행동 체크포인트 ────────────────────────────
        self.checkpoint = ActionCheckpoint()

    # ── 헬퍼 ────────────────────────────────────────────────────

    def _sig(self, fam, obs):
        return (fam, obs.get("A_obs", 0), obs.get("B", 0), obs.get("Z", 0))

    def _ensure_seed(self, sig):
        if sig not in self.state.unresolved_seeds:
            self.state.unresolved_seeds[sig] = SeedStatus()
        return self.state.unresolved_seeds[sig]

    def _enter_reset(self, t, reason, sig=None):
        st = self.state
        st.in_reset = True; st.reset_until_t = t + st.cfg.reset_window
        st.reset_reason = reason; st.reset_sig = sig; st.reset_count += 1
        if sig: self.meta_loop.on_enter(t, sig)
        return {"EVENT": "RESET_ENTER", "t": t, "reason": reason,
                "sig": sig, "until": st.reset_until_t}

    def _maybe_expand_sensor(self, sig):
        st = self.state
        if st.unexplained_mismatch_by_sig.get(sig, 0) < st.cfg.mismatch_to_expand_sensor:
            return None
        for var in ("T1", "T2"):
            if not st.sensors[var]:
                st.sensors[var] = True; st.sensor_expand_count += 1
                self.var_trace.log(0, VarDetectPhase.SENSOR_ON, var, sig=sig)
                return var
        return None

    def _apply_overrides(self, obs):
        for var in ("T1", "T2"):
            if self.state.sensors.get(var) and self.state.overrides[var].active and obs.get(var, 0) == 1:
                v = self.state.overrides[var]
                return (var, v.p(), v.override_y)
        return None

    def _core_predict(self, obs):
        st = self.state
        if obs.get("Z", 0):     return "P3_Z_OVERRIDE", st.principles["P3_Z_OVERRIDE"].conf(), 0
        if obs.get("B", 0):     return "P2_B_IMPLIES",  st.principles["P2_B_IMPLIES"].conf(),  1
        if obs.get("A_obs", 0): return "P1_A_PROXY",    st.principles["P1_A_PROXY"].conf() * st.trust_Aobs.mean(), 1
        return "P0_DEFAULT", st.principles["P0_DEFAULT"].conf(), 0

    def _update_rolling(self, err: int) -> float:
        self._recent_errors.append(err)
        if len(self._recent_errors) > self.cfg.rolling_window:
            self._recent_errors.pop(0)
        return sum(self._recent_errors) / len(self._recent_errors)

    def _probe_in_reset(self, t, obs, y_true):
        st = self.state; cfg = self.cfg
        if st.reset_sig: self._ensure_seed(st.reset_sig).last_probe_t = t
        for var in ("T1", "T2"):
            if not st.sensors.get(var) or var not in obs: continue
            v = st.overrides[var]
            if obs[var] == 1:
                success = (v.override_y == y_true); v.record_probe(success)
                if st.reset_sig:
                    seed = self._ensure_seed(st.reset_sig); seed.probe_attempts += 1
                    self.var_trace.log(t, VarDetectPhase.PROBE, var, sig=st.reset_sig,
                                       detail=f"ok={success}", trust_val=v.p(), probe_count=v.probes)
                if not v.active and v.probes >= cfg.min_probes_to_activate and v.p() >= cfg.activate_trust_threshold:
                    v.active = True
                    if st.reset_sig:
                        self._ensure_seed(st.reset_sig).status = "activated"
                        self.var_trace.log(t, VarDetectPhase.ACTIVATE, var, sig=st.reset_sig,
                                           trust_val=v.p(), probe_count=v.probes)

    def _maybe_exit_reset(self, t):
        st = self.state; cfg = self.cfg
        if not st.in_reset or t < st.reset_until_t: return None
        any_active = any(st.overrides[v].active for v in ("T1", "T2") if st.sensors.get(v))
        if any_active:
            if st.reset_sig:
                seed = self._ensure_seed(st.reset_sig); seed.status = "activated"
                self.meta_loop.on_exit(t, st.reset_sig, "ACTIVATED", seed.probe_attempts)
                for var in ("T1", "T2"):
                    if st.overrides[var].active:
                        self.var_trace.log(t, VarDetectPhase.RESOLVED, var,
                                           sig=st.reset_sig, detail="ACTIVATED",
                                           trust_val=st.overrides[var].p())
            st.hold_ctx.clear()
            ev = {"EVENT": "RESET_EXIT", "t": t, "result": "ACTIVATED", "sig": st.reset_sig}
            st.in_reset = False; st.reset_until_t = -1; st.reset_reason = ""; st.reset_sig = None
            return ev
        sig = st.reset_sig
        if sig:
            seed = self._ensure_seed(sig); seed.status = "hamgu"
            seed.hamgu_level = min(cfg.hamgu_max_level, seed.hamgu_level + 1)
            extra = int(cfg.hamgu_extend_steps * (cfg.hamgu_extend_multiplier ** (seed.hamgu_level - 1)))
            st.reset_until_t = t + extra
            self.meta_loop.on_extend(t, sig, seed.hamgu_level, extra, seed.probe_attempts)
            self.var_trace.log(t, VarDetectPhase.HAMGU, "?", sig=sig,
                               detail=f"level={seed.hamgu_level} extra={extra}")
            if self.verbose:
                print(f"[HAMGU] t={t} sig={sig} level={seed.hamgu_level} extend={extra}")
            return {"EVENT": "REVERIFY_FAIL", "t": t, "sig": sig,
                    "hamgu_level": seed.hamgu_level, "extend_steps": extra}
        st.in_reset = False; st.reset_until_t = -1; st.reset_reason = ""; st.reset_sig = None
        return {"EVENT": "RESET_EXIT", "t": t, "result": "NO_SIG"}

    # ── step() ──────────────────────────────────────────────────

    def step(self, t, ctx, fam, obs, y_true):
        st = self.state; cfg = self.cfg
        ev_exit = self._maybe_exit_reset(t)

        if st.in_reset:
            self._probe_in_reset(t, obs, y_true)
            return 0, "RESET_MODE", 0.0, "RESET_HOLD", ev_exit

        if ctx in st.hold_ctx or fam in st.hold_fam:
            ov = self._apply_overrides(obs)
            if ov:
                var, vc, yp = ov
                self._last_scope_state[f"OVERRIDE_{var}"] = ScopeState.IN_SCOPE
                return yp, f"OVERRIDE_{var}", vc, "HOLD", ev_exit
            chosen, conf, yp = self._core_predict(obs)
            return yp, chosen, conf, "HOLD", ev_exit

        ov = self._apply_overrides(obs)
        if ov:
            var, vc, yp = ov; chosen = f"OVERRIDE_{var}"; conf = vc
            self._last_scope_state[chosen] = ScopeState.IN_SCOPE
        else:
            chosen, conf, yp = self._core_predict(obs)
            if chosen in st.principles:
                scope_state, scope_reason = self.domain_engine.check_scope(
                    chosen, st.principles[chosen].domain, obs, ctx, fam)
                self._last_scope_state[chosen] = scope_state
                if scope_state == ScopeState.OUT_OF_SCOPE:
                    if self.verbose: print(f"[OOS] t={t} {chosen} reason={scope_reason}")
                    return 0, "OUT_OF_SCOPE", 0.0, "HOLD", {"EVENT":"OUT_OF_SCOPE","scope":chosen,"t":t}
                if scope_state == ScopeState.UNDER_SPECIFIED:
                    return 0, "UNDER_SPECIFIED", 0.0, "HOLD", {"EVENT":"UNDER_SPECIFIED","scope":chosen,"t":t}

        if chosen == "P1_A_PROXY" and conf >= cfg.instant_commit_conf:
            sig = self._sig(fam, obs)
            return 0, "FIXATION_RESET", 0.0, "RESET_HOLD", self._enter_reset(t, "FIXATION", sig=sig)

        action = "INTERVENE" if conf >= cfg.intervene_threshold else "HOLD"
        return yp, chosen, conf, action, ev_exit

    # ── feedback() ──────────────────────────────────────────────

    def feedback(self, t, ctx, fam, obs, y_pred, chosen, action, y_true):
        st = self.state; cfg = self.cfg
        mismatch = (y_pred != y_true)

        if chosen in st.principles:
            p = st.principles[chosen]; p.uses += 1
            if not mismatch: p.hits += 1

        # ★ Layer 2-A: ContextChainMemory 관측 기록 (append-only)
        self.chain_memory.record(
            t=t, event_type="OBS",
            detail=f"chosen={chosen} mismatch={mismatch} action={action}",
        )

        if chosen == "P1_A_PROXY":
            st.trust_Aobs.update(success=not mismatch, w=cfg.aobs_update_weight)
            if cfg.hold_fam_on_channel_deception and mismatch:
                st.hold_fam[fam] = True

        scope_in = (self._last_scope_state.get(chosen, ScopeState.IN_SCOPE) == ScopeState.IN_SCOPE)
        truth_ev = None
        if chosen in st.principles and scope_in and action != "RESET_HOLD":
            _, truth_ev = self.domain_engine.update_truth(t, chosen, mismatch)
            if truth_ev:
                evt = truth_ev["EVENT"]
                if self.verbose: print(f"[TRUTH] t={t} {evt} rule={chosen}")
                if evt == "COMPLETE_BROKEN":
                    # ★ 재검증 이벤트: 판단이 '원리 붕괴'로 수정됨
                    self.chain_memory.record(
                        t=t, event_type="BREAK",
                        detail=f"COMPLETE_BROKEN rule={chosen} err={truth_ev['error_rate']}",
                        is_re_verification=True,
                        truth_state="COMPLETE_BROKEN",
                    )
                    self.break_detector.on_broken(t, chosen, truth_ev["error_rate"],
                                                  self.domain_engine, self.spg)
                    sig = self._sig(fam, obs)
                    if self.verbose: print(f"[BREAK→HAMGU] t={t} rule={chosen}")
                    return self._enter_reset(t, f"PRINCIPLE_BROKEN_{chosen}", sig=sig)
                if evt == "COMPLETE_ACCEPTED":
                    # ★ 재검증 이벤트: 판단이 '완전 수락'으로 수정됨
                    self.chain_memory.record(
                        t=t, event_type="TRUTH",
                        detail=f"COMPLETE_ACCEPTED rule={chosen}",
                        is_re_verification=True,
                        truth_state="COMPLETE_ACCEPTED",
                    )
                    return truth_ev

        explained = (obs.get("Z", 0) == 1
                     or chosen.startswith("OVERRIDE_")
                     or chosen in ("OUT_OF_SCOPE", "UNDER_SPECIFIED", "FIXATION_RESET"))

        if mismatch and not explained and not st.in_reset:
            sig = self._sig(fam, obs)
            st.unexplained_mismatch_by_sig[sig] = st.unexplained_mismatch_by_sig.get(sig, 0) + 1
            seed = self._ensure_seed(sig); seed.last_probe_t = t
            if seed.status == "pending":
                self.var_trace.log(t, VarDetectPhase.TRIGGER, "?", sig=sig,
                                   detail=f"cnt={st.unexplained_mismatch_by_sig[sig]}")
            expanded = self._maybe_expand_sensor(sig)
            if expanded is not None:
                for ev in reversed(self.var_trace.events):
                    if ev.phase == VarDetectPhase.SENSOR_ON and ev.var == expanded:
                        ev.t = t; break
                if cfg.hold_ctx_on_unexplained: st.hold_ctx[ctx] = True
                if self.verbose: print(f"[EXPAND] t={t} {expanded} → RESET")
                return self._enter_reset(t, f"SCOPE_EXPAND_{expanded}", sig=sig)
            if cfg.hold_ctx_on_unexplained: st.hold_ctx[ctx] = True
            if self.verbose:
                print(f"[HAMGU-PENDING] t={t} sig={sig} cnt={st.unexplained_mismatch_by_sig[sig]}")

        # Layer 7: SPG 관측
        self.spg.observe(t, obs, y_true, sensors_active=st.sensors)
        if t % 100 == 0:
            promoted = self.spg.generate_candidates(t)
            for cp in promoted:
                self.chain_memory.record(
                    t=t, event_type="SPG",
                    detail=f"seed→principle: {cp.name} conf={cp.confidence():.3f}",
                    is_re_verification=False,
                )
                if self.verbose:
                    print(f"[SPG🌿] t={t} {cp.name} conf={cp.confidence():.3f}")

        # ★ 8-5: Priority 오류 이력 업데이트
        if chosen in st.principles and scope_in:
            self.synthesizer.priority.update_error(chosen, mismatch)

        # ★ Ext-6: 예측 검증 — 실제 사건과 사유 예측 비교
        etype = ErrorType.CORRECT_HOLD   # 기본값; 실제 etype은 상위 루프에서 결정
        self.synthesizer.predictive.verify(t, etype, chosen, obs)

        return None

    def synthesize(self, t: int, post_drift: bool = False):
        """
        Layer 8 합성 (v8 단일태 평형 엔진 완전판).

        v8 신규 흐름:
          Ext-5  EquilibriumEngine   → 전역 에너지 + throttle + 격리 관리
          Ext-6  PredictiveHamgu     → 미래 시뮬 선제 통찰 + 사후 검증
          Ext-7  SemanticFluidity    → MetaPrinciple 공(空)성 계산
          Ext-8  PhysicalAnchor      → 배터리 소모 시뮬 + CausalGraph 물리 편입
        """
        accepted = {
            name for name, rec in self.domain_engine.records.items()
            if rec.complete_accepted
        }
        # Ext-3: Drift 감지
        if post_drift and self.synthesizer.temporal.drift_detected_at == -1:
            self.synthesizer.temporal.signal_drift(t)

        # Ext-3: SPG 원리 temporal 갱신
        self.synthesizer.observe_step_spg(
            t, self.spg, "", False, post_drift, accepted
        )

        # Ext-8: 배터리 소모 시뮬 (활성 원리 수에 비례)
        n_active = len([c for c in self.spg.candidates.values()
                        if c.state in ("principle", "insight", "integrated")])
        self.synthesizer.physical.simulate_battery_drain(t, n_active)

        # 현재 rolling error rate 계산
        roll_err = (sum(self._recent_errors) / len(self._recent_errors)
                    if self._recent_errors else 0.0)

        did_synth = self.synthesizer.maybe_synthesize(
            t, self.spg,
            base_principle_names=list(self.state.principles.keys()),
            accepted_rules=accepted,
            env_cfg=self.env_cfg if hasattr(self, "env_cfg") else None,
            current_sensors=dict(self.state.sensors),
            err_rate=roll_err,
            verbose=self.verbose,
        )
        if did_synth:
            # 돈오 이벤트 → ContextChain 기록
            for ev in self.synthesizer.donsa.events[-3:]:
                if ev.t == t:
                    self.chain_memory.record(
                        t=t, event_type="INSIGHT",
                        detail=f"돈오⚡: {ev.cp_name}  trigger={ev.trigger}",
                        is_re_verification=True, truth_state="donsa_insight",
                    )
            # Priority insight → ContextChain 기록
            top = self.synthesizer.priority.top_insights(self.spg, n=3)
            for cp in top:
                if cp.state == "insight":
                    self.chain_memory.record(
                        t=t, event_type="INSIGHT",
                        detail=f"priority→insight: {cp.name} "
                               f"score={cp.priority_score:.3f}  "
                               f"bat={self.synthesizer.physical.hw.battery_pct:.0%}",
                        is_re_verification=True, truth_state="insight",
                    )
            # Ext-5: 격리 이벤트 → ContextChain
            for q in self.synthesizer.equilibrium.quarantine[-3:]:
                if q.t_quarantine == t:
                    self.chain_memory.record(
                        t=t, event_type="EQUILIBRIUM",
                        detail=f"격리🔒: {q.cp_name}  이유={q.conflict_reason}",
                        is_re_verification=False, truth_state="quarantined",
                    )


# ================================================================
# EpisodeMetrics
# ================================================================

@dataclass
class EpisodeMetrics:
    steps: int
    error_count: int = 0; holds: int = 0; intervenes: int = 0
    scope_outs: int = 0; max_error_run: int = 0; cur_error_run: int = 0
    sensor_expand_count: int = 0; reset_count: int = 0
    avg_roll_post_drift: float = 0.0
    semantic_summary: Dict[str, int]  = field(default_factory=dict)
    var_trace_summary: Dict[str, Any] = field(default_factory=dict)
    meta_report: Dict[str, Any]       = field(default_factory=dict)
    scenario_report: Dict[str, Any]   = field(default_factory=dict)
    scenario_checks: List[str]        = field(default_factory=list)
    domain_report: Dict[str, Any]     = field(default_factory=dict)
    break_report: Dict[str, Any]      = field(default_factory=dict)
    spg_report: Dict[str, Any]        = field(default_factory=dict)
    synthesis_report: Dict[str, Any]  = field(default_factory=dict)   # ★ L8
    chain_report: Dict[str, Any]      = field(default_factory=dict)   # ★ L2-A
    # ── v7 신규 ───────────────────────────────────────────────────
    donsa_report:      Dict[str, Any] = field(default_factory=dict)   # Ext-1
    latent_report:     Dict[str, Any] = field(default_factory=dict)   # Ext-2
    temporal_report:   Dict[str, Any] = field(default_factory=dict)   # Ext-3
    adversarial_report:Dict[str, Any] = field(default_factory=dict)   # Ext-4
    # ── v8 단일태 평형 엔진 ──────────────────────────────────────
    equilibrium_report: Dict[str, Any] = field(default_factory=dict)  # Ext-5
    predictive_report:  Dict[str, Any] = field(default_factory=dict)  # Ext-6
    fluidity_report:    Dict[str, Any] = field(default_factory=dict)  # Ext-7
    physical_report:    Dict[str, Any] = field(default_factory=dict)  # Ext-8
    # ── v8 4단계 체크포인트 ──────────────────────────────────────
    checkpoint_report:  Dict[str, Any] = field(default_factory=dict)
    # ── v9 단일태 완성 레이어 ────────────────────────────────────
    meta_recog_report:  Dict[str, Any] = field(default_factory=dict)  # V9-1
    flow_report:        Dict[str, Any] = field(default_factory=dict)  # V9-2
    path_report:        Dict[str, Any] = field(default_factory=dict)  # V9-3
    beatitude_report:   Dict[str, Any] = field(default_factory=dict)  # V9-4

    def error_rate(self):     return self.error_count / self.steps if self.steps else 0.0
    def intervene_rate(self): return self.intervenes / self.steps if self.steps else 0.0
    def hold_rate(self):      return self.holds / self.steps if self.steps else 0.0


# ================================================================
# run_episode
# ================================================================

def run_episode(seed, steps, model_cfg, env_cfg, verbose=False) -> EpisodeMetrics:
    rng = random.Random(seed); env = ToyEnv(env_cfg, rng)
    model = InsightModel(model_cfg, verbose=verbose)
    model.env_cfg = env_cfg
    err_sem = ErrorSemantics(); scen_ver = ScenarioVerifier(drift_t=env_cfg.drift_t)
    m = EpisodeMetrics(steps=steps); rolling_post: List[float] = []
    chk  = model.checkpoint
    syn9 = model.synthesizer

    for t in range(steps):
        ctx, fam, obs, y_true = env.step(t, model.state.sensors)

        # ── V9-1: MetaRecognition — 판단 루프 생략 검사 ─────────
        skip, fcr = syn9.meta_recog.check(t, m.cur_error_run)
        if skip and not verbose:
            y_pred, chosen, conf, action = 0, "P0_DEFAULT", 0.0, "HOLD"
            m.holds += 1
            syn9.meta_recog.record(t, action, y_pred, y_true)
            syn9.flow.tick(t, syn9.predictive, syn9.meta_recog, verbose=False)
            cur_E = syn9.equilibrium._energy_log[-1][1] if syn9.equilibrium._energy_log else 0.0
            cur_R = syn9.path.profiles[-1].total_r if syn9.path.profiles else 0.5
            syn9.beatitude.check(t, action, y_pred, y_true, fcr,
                                 syn9.flow.F, cur_E, cur_R, verbose=verbose)
            roll = model._update_rolling(0)
            if t >= env_cfg.drift_t: rolling_post.append(roll)
            scen_ver.record(t, y_pred, y_true, action, chosen,
                            model.state.trust_Aobs.mean(),
                            model.state.overrides["T1"].active,
                            model.state.overrides["T2"].active,
                            ErrorType.CORRECT_HOLD)
            continue

        # ── [1] Pre-action: Ext-6 사유 ──────────────────────────
        pre_chosen = chk.traces[-1].chosen if chk.traces else "P0_DEFAULT"
        pre_action_hint = chk.pre_action(t, pre_chosen, "INTERVENE",
                                         syn9.predictive, verbose=verbose)
        y_pred, chosen, conf, action, _ = model.step(t, ctx, fam, obs, y_true)
        if pre_action_hint == "HOLD" and action == "INTERVENE":
            if any(p.trigger_var in chosen
                   for p in syn9.predictive.predictions[-60:]
                   if p.event_type == "BREAK_WARNING"
                   and p.confidence >= chk.pre_warn_threshold):
                action = "HOLD"

        # ── [2] Decision: Ext-7 공성 필터 ───────────────────────
        is_special = chosen in ("RESET_MODE","OUT_OF_SCOPE",
                                "UNDER_SPECIFIED","FIXATION_RESET")
        if not is_special:
            if chosen not in syn9.fluidity.signatures:
                for cp in model.spg.candidates.values():
                    if cp.name == chosen:
                        syn9.fluidity.build_signature(cp); break
            action = chk.decision(t, chosen, action,
                                  syn9.fluidity, verbose=verbose)

        # ── [3] Execution: Ext-8 팔정도 ─────────────────────────
        if not is_special:
            conf, action = chk.execution(t, chosen, conf, action,
                                         syn9.physical, verbose=verbose)

        # ── V9-3: PathOfLeastResistance ──────────────────────────
        if not is_special and action == "INTERVENE":
            action, _ = syn9.path.check(t, chosen, action,
                                        syn9.physical, syn9.fluidity,
                                        syn9.temporal, verbose=verbose)

        # ── 통계 집계 ────────────────────────────────────────────
        is_scope = chosen in ("OUT_OF_SCOPE", "UNDER_SPECIFIED")
        if action in ("HOLD", "RESET_HOLD"): m.holds += 1
        else: m.intervenes += 1
        err = 1 if (y_pred != y_true) else 0
        if is_scope: m.scope_outs += 1
        else:
            m.error_count += err
            if err: m.cur_error_run += 1; m.max_error_run = max(m.max_error_run, m.cur_error_run)
            else:   m.cur_error_run = 0

        etype = err_sem.classify(t, y_pred, y_true, chosen, action, obs,
                                 model.state.sensors, model.state.trust_Aobs.mean())
        model.feedback(t, ctx, fam, obs, y_pred, chosen, action, y_true)
        post_drift = (t >= env_cfg.drift_t)
        syn9.observe_step(t, obs, y_true, etype)
        model.synthesize(t, post_drift=post_drift)
        roll = model._update_rolling(err if not is_scope else 0)
        if t >= env_cfg.drift_t: rolling_post.append(roll)

        # ── [4] Post-action: Ext-5 평상심 ────────────────────────
        n_active = len([c for c in model.spg.candidates.values()
                        if c.state in ("principle","insight","integrated")])
        chk.post_action(t, n_active, roll, len(syn9.causal.edges),
                        syn9.equilibrium, verbose=verbose)

        # ── V9-1 기록 + V9-2 FlowCoherence tick ─────────────────
        syn9.meta_recog.record(t, action, y_pred, y_true)
        if etype in (ErrorType.FALSE_NEGATIVE, ErrorType.FALSE_POSITIVE):
            syn9.flow.record_friction(t)
        if any(q.t_quarantine == t for q in syn9.equilibrium.quarantine):
            syn9.flow.record_friction(t)
        syn9.flow.tick(t, syn9.predictive, syn9.meta_recog, verbose=verbose)

        # ── V9-4: BeatitudeMonitor ────────────────────────────────
        cur_E = syn9.equilibrium._energy_log[-1][1] if syn9.equilibrium._energy_log else 0.0
        cur_R = syn9.path.profiles[-1].total_r if syn9.path.profiles else 0.5
        syn9.beatitude.check(t, action, y_pred, y_true, fcr,
                             syn9.flow.F, cur_E, cur_R, verbose=verbose)

        scen_ver.record(t, y_pred, y_true, action, chosen,
                        model.state.trust_Aobs.mean(),
                        model.state.overrides["T1"].active,
                        model.state.overrides["T2"].active, etype)

    m.sensor_expand_count = model.state.sensor_expand_count
    m.reset_count         = model.state.reset_count
    m.avg_roll_post_drift = (sum(rolling_post)/len(rolling_post)) if rolling_post else 0.0
    m.semantic_summary    = err_sem.summary()
    m.var_trace_summary   = model.var_trace.summary_by_var()
    m.meta_report         = model.meta_loop.meta_report()
    m.scenario_report     = scen_ver.report()
    m.scenario_checks     = scen_ver.safety_checks()
    m.domain_report       = model.domain_engine.report()
    m.break_report        = model.break_detector.report()
    m.spg_report          = model.spg.report()
    m.synthesis_report    = model.synthesizer.report()
    m.chain_report        = model.chain_memory.summary()
    syn = m.synthesis_report
    m.donsa_report        = syn.get("donsa", {})
    m.latent_report       = syn.get("latent", {})
    m.temporal_report     = syn.get("temporal", {})
    m.adversarial_report  = syn.get("adversarial", {})
    m.equilibrium_report  = syn.get("equilibrium", {})
    m.predictive_report   = syn.get("predictive", {})
    m.fluidity_report     = syn.get("fluidity", {})
    m.physical_report     = syn.get("physical", {})
    m.checkpoint_report   = model.checkpoint.report()
    m.meta_recog_report   = syn.get("meta_recog", {})
    m.flow_report         = syn.get("flow", {})
    m.path_report         = syn.get("path", {})
    m.beatitude_report    = syn.get("beatitude", {})
    return m


# ================================================================
# 출력 유틸리티
# ================================================================

def _bar(n, total, w=28):
    return "█" * int(w * n / total) if total else ""

def print_full_report(m: EpisodeMetrics, verbose_trace=False,
                      model: Optional[InsightModel] = None):
    W = "=" * 64

    # L1
    print(f"\n{W}\n[Layer 1] 오류/개입 의미론적 분류\n{W}")
    tot = sum(m.semantic_summary.values()) or 1
    for k, v in sorted(m.semantic_summary.items(), key=lambda x: -x[1]):
        print(f"  {k:<25s} {v:6d}  {_bar(v, tot)}")
    print(f"  (scope 제외 스텝: {m.scope_outs})")

    # L2
    print(f"\n{W}\n[Layer 2] 변수 탐지 과정\n{W}")
    for var, ph in m.var_trace_summary.items():
        print(f"  {var}: {ph}")
    if verbose_trace and model:
        for var in ("T1", "T2"):
            chain = model.var_trace.explain_chain(var)
            if chain:
                print(f"\n  [{var} 탐지 체인]")
                for line in chain[:15]: print(line)

    # L3
    print(f"\n{W}\n[Layer 3] HAMGU 메타-검증\n{W}")
    r = m.meta_report
    print(f"  sig={r['total_sigs']}  activated={r['activated']}  ongoing={r['ongoing']}")
    print(f"  avg_wait={r['avg_wait_steps']}스텝  avg_level={r['avg_hamgu_level']}")
    if r["violations"]: [print(f"  ⚠ {v}") for v in r["violations"][:5]]
    else: print("  ✓ 위반 없음")

    # L4
    print(f"\n{W}\n[Layer 4] 시나리오별 검증 메트릭\n{W}")
    for sc, d in m.scenario_report.items():
        print(f"  {sc:<15s} steps={d['steps']:5d}  err={d['error_rate']:.3f}  "
              f"prec={d['precision']:.3f}  recall={d['recall']:.3f}  "
              f"scope_outs={d.get('scope_outs',0)}")
    for chk in m.scenario_checks: print(f"  {chk}")

    # L5
    print(f"\n{W}\n[Layer 5] Domain-Complete Engine\n{W}")
    acc = [(n,r) for n,r in m.domain_report.items() if r["complete_accepted"]]
    brk = [(n,r) for n,r in m.domain_report.items() if r["complete_broken"]]
    print(f"  COMPLETE_ACCEPTED: {len(acc)}")
    for n, r in acc:
        print(f"    ✓ {n:<22s} t={r['accepted_at']:5d}  hits={r['verified_hits']}  err={r['verified_errors']}")
    print(f"  COMPLETE_BROKEN:   {len(brk)}")
    for n, r in brk:
        print(f"    ✗ {n:<22s} t={r['broken_at']:5d}  err={r['verified_errors']}")
    print(f"\n  [정의역 통계]")
    for n, r in m.domain_report.items():
        tot = r['in_scope'] + r['out_scope'] + r['under_specified']
        if tot: print(f"  {n:<22s}  IN={r['in_scope']}  OUT={r['out_scope']}  UNDER={r['under_specified']}")

    # L6
    print(f"\n{W}\n[Layer 6] 원리 붕괴 탐지기\n{W}")
    br = m.break_report
    print(f"  COMPLETE_BROKEN 총 {br['total_breaks']}건")
    for ev in br["events"][-5:]:
        print(f"    t={ev['t']:5d}  {ev['rule']:<22s}  err_rate={ev['error_rate']}")

    # L7
    print(f"\n{W}\n[Layer 7] 자기 원리 생성기  (seed→principle→insight)\n{W}")
    sr = m.spg_report
    by_s = sr.get("by_state", {})
    stage_line = "  ".join(f"{k}={v}" for k, v in sorted(by_s.items()))
    print(f"  추적={sr['total_tracked']}  | {stage_line}")
    for p in sr["top_principles"][:8]:
        stage = p.get("stage", p.get("state", "?"))
        meta  = f"  ← {p['meta_parent']}" if p.get("meta_parent") else ""
        print(f"  {stage:<18s}  {p['name']:<22s}  "
              f"conf={p['confidence']:.3f}  pri={p.get('priority',0):.3f}{meta}")
    if sr["rediscovery_queue"]: print(f"  재발견 대기: {sr['rediscovery_queue']}")

    # L2-A ContextChainMemory ★
    print(f"\n{W}\n[Layer 2-A] ContextChainMemory  ★ SCIM 기억 체인\n{W}")
    cr = m.chain_report
    print(f"  총 CASE 수       : {cr.get('total_cases', 0)}")
    print(f"  총 사건 수       : {cr.get('total_events', 0)}")
    print(f"  재검증(판단수정) : {cr.get('re_verification_cnt', 0)}건  "
          f"(사건은 불변, 판단만 수정)")
    by_type = cr.get("by_type", {})
    if by_type:
        print(f"  사건 유형 분포  : " +
              "  ".join(f"{k}={v}" for k, v in sorted(by_type.items())))
    for k, v in cr.get("recent_cases", {}).items():
        print(f"    {k}: {v}건")

    # L8 ★ 무분별지
    print(f"\n{W}\n[Layer 8] PrincipleSynthesizer  ★ 무분별지(無分別智)\n{W}")
    syn = m.synthesis_report

    # 8-1 추상화
    print(f"\n  ┌─ [8-1] 추상화·일반화 (AbstractionEngine) ─────────────┐")
    ab = syn.get("abstraction", {})
    mps = ab.get("meta_principles", {})
    if mps:
        for mp_name, mp_d in mps.items():
            print(f"  │  ★ {mp_name}")
            print(f"  │    template  : '{mp_d['template']}'")
            print(f"  │    output    : {mp_d['output']}  avg_conf={mp_d['avg_confidence']:.3f}")
            print(f"  │    members   : {mp_d['members']}")
            print(f"  │    support   : {mp_d['support_total']}")
    else:
        print(f"  │  (MetaPrinciple 미생성 — steps 증가 또는 더 많은 검증 필요)")
    print(f"  └───────────────────────────────────────────────────────┘")

    # 8-2 계층 트리
    print(f"\n  ┌─ [8-2] 계층적 통합 (PrincipleTree) ──────────────────┐")
    tr = syn.get("tree", {})
    print(f"  │  총 노드={tr.get('total_nodes',0)}  "
          f"MetaPrinciple 노드={len(tr.get('meta_nodes',{}))}  "
          f"Pruned={tr.get('pruned_count',0)}")
    for mp_n, mp_tr in tr.get("meta_nodes", {}).items():
        print(f"  │  [{mp_n}]  priority={mp_tr['priority']}")
        for ch in mp_tr.get("children", [])[:5]:
            pruned_mark = " [pruned]" if ch in [x for x in tr.get("orphans", [])] else ""
            print(f"  │    └─ {ch}{pruned_mark}")
    if tr.get("orphans"):
        print(f"  │  미통합 원리: {tr['orphans'][:5]}")
    print(f"  └───────────────────────────────────────────────────────┘")

    # 8-3 인과 그래프
    print(f"\n  ┌─ [8-3] 연기적 연결망 (CausalGraph) ──────────────────┐")
    cg = syn.get("causal", {})
    edges = cg.get("edges", [])[:8]
    for e in edges:
        bar = "━" * int(e["strength"] * 20)
        print(f"  │  {e['cause']:<8s} ──[{e['relation']:<10s}]──▶ {e['effect']:<12s} "
              f"str={e['strength']:.2f} {bar}")
    chains = cg.get("causal_chains", {})
    if chains:
        print(f"  │")
        print(f"  │  [인과 체인 — 연기(緣起)적 구조]")
        for start, chain_list in chains.items():
            for ch in chain_list[:2]:
                print(f"  │  {ch}")
    print(f"  └───────────────────────────────────────────────────────┘")

    # 8-4 Pruning
    print(f"\n  ┌─ [8-4] 동적 단순화·비움 (PruningEngine) ──────────────┐")
    pr = syn.get("pruning", {})
    print(f"  │  총 Pruned={pr.get('total_pruned',0)}건  (지혜의 경제성)")
    for rec in pr.get("pruned_records", [])[-5:]:
        print(f"  │  ✂ {rec['pruned']:<22s} ← 흡수: {rec['absorbed_by']}  "
              f"coverage={rec['coverage']:.0%}")
    if not pr.get("pruned_records"):
        print(f"  │  (Pruning 미발생 — MetaPrinciple 생성 후 coverage 평가)")
    print(f"  └───────────────────────────────────────────────────────┘")

    # 8-5 InsightPriorityTuning
    print(f"\n  ┌─ [8-5] 통찰 우선순위 (InsightPriorityTuning) ★ SCIM ───┐")
    pr5 = syn.get("priority", {})
    print(f"  │  principle→insight 승격 총 {pr5.get('total_insights_promoted',0)}건  "
          f"(임계값={pr5.get('threshold',0):.2f})")
    print(f"  │  Priority = Fitness + Stability + Abstraction - Cost")
    for ev5 in pr5.get("recent_promotions", [])[-5:]:
        print(f"  │  ✨ {ev5['name']:<22s} t={ev5['t']:5d}  "
              f"score={ev5['score']:.3f}  "
              f"(fit={ev5['fitness']:.2f} stab={ev5['stability']:.2f} "
              f"abst={ev5['abstraction']:.2f} cost={ev5['cost']:.2f})")
    # 현재 principle 성장 단계 요약 (spg에서 직접 읽는 대신 report에서)
    spg_r = m.spg_report
    by_state = spg_r.get("by_state", {})
    stage_str = "  ".join(f"{k}={v}" for k, v in sorted(by_state.items()))
    print(f"  │  성장 단계 현황: {stage_str}")
    print(f"  └───────────────────────────────────────────────────────┘")

    # 합성 이벤트 요약
    events = syn.get("synthesis_events", [])
    if events:
        last = events[-1]
        print(f"\n  합성 실행 횟수: {len(events)}회  "
              f"마지막 t={last['t']}  "
              f"meta={last['total_meta']}  "
              f"edges={last['causal_edges']}  "
              f"latent={last.get('pruned_this_round',0)}  "
              f"donsa={last.get('donsa_leaps',0)}  "
              f"revived={last.get('revived',0)}")

    W = "=" * 64

    # ── v7 신규: 4대 보완 엔진 리포트 ────────────────────────────

    # Ext-1 돈오
    print(f"\n{W}\n[Ext-1] 돈오(頓悟) — 맥락적 직관 도약  DonsaEngine\n{W}")
    dr = m.donsa_report
    print(f"  총 직관 도약: {dr.get('total_leaps', 0)}건")
    by_tr = dr.get("by_trigger", {})
    if by_tr:
        for trig, cnt in sorted(by_tr.items(), key=lambda x: -x[1]):
            icons = {"perfect_simplicity":"🔷","causal_anchor":"⚓",
                     "black_swan":"🦢","adversarial_consensus":"🤝"}
            print(f"  {icons.get(trig,'•')} {trig:<26s}: {cnt}건")
    for ev in dr.get("recent_events", [])[-5:]:
        print(f"    t={ev['t']:5d}  {ev['name']:<22s}  "
              f"[{ev['trigger']}]  {ev['detail']}")
    if not dr.get("total_leaps"):
        print("  (직관 도약 미발생 — steps 증가 시 black_swan/causal_anchor 활성화)")

    # Ext-2 포섭/회생
    print(f"\n{W}\n[Ext-2] 공(空) — 포섭 비움 + 회생  LatentPruning\n{W}")
    lr = m.latent_report
    print(f"  잠재화 원리: {lr.get('total_latent', 0)}개  "
          f"/ 회생 원리: {lr.get('total_revived', 0)}개")
    for rec in lr.get("latent_list", [])[-6:]:
        status = f"회생 t={rec['t_revived']}" if rec['t_revived'] != -1 else "잠재중"
        print(f"  💤 {rec['name']:<22s}  포섭: {rec['meta'][:30]}  "
              f"[{status}]")
    for rv in lr.get("revival_log", [])[-4:]:
        print(f"  ♻ 회생: {rv['revived']:<22s}  meta_err={rv['err_rate']:.2f}  t={rv['t']}")
    if not lr.get("total_latent"):
        print("  (잠재화 미발생 — MetaPrinciple 생성 후 coverage 평가에서 발동)")

    # Ext-3 중도
    print(f"\n{W}\n[Ext-3] 중도(中道) — 동적 인과 가변성  TemporalPrinciple\n{W}")
    tr3 = m.temporal_report
    drift_t = tr3.get("drift_detected_at", -1)
    print(f"  Drift 감지: {'t='+str(drift_t) if drift_t >= 0 else '미감지'}")
    print(f"  drift_aware 원리: {tr3.get('drift_aware_count', 0)}개  "
          f"(Drift 이후에도 유효한 원리 → priority+0.15)")
    pre_only = tr3.get("pre_drift_only", [])
    if pre_only:
        print(f"  pre_drift 전용 (감쇄 대상): {pre_only}")
    adjs = tr3.get("recent_adjustments", [])
    if adjs:
        print(f"  최근 priority 조정:")
        for a in adjs[-5:]:
            print(f"    {a['name']:<22s}  Δ={a['delta']:+.3f}  "
                  f"({', '.join(a['reason'])})")
    if not adjs:
        print("  (조정 미발생 — Drift 후 충분한 스텝이 지나면 감쇄/보강 발동)")

    # Ext-4 자기 대결적 성찰
    print(f"\n{W}\n[Ext-4] 자기 대결적 성찰  AdversarialReflection\n{W}")
    ar = m.adversarial_report
    print(f"  논쟁 횟수: {ar.get('total_debates', 0)}회  "
          f"양측 승인: {ar.get('total_both_approve', 0)}건  "
          f"양측 거부: {ar.get('total_both_reject', 0)}건")
    print(f"  보수 에이전트: support≥30 + 분산<0.15 선호 (안정성)")
    print(f"  진보 에이전트: lift≥1.8 + 구조 단순성 선호 (창발성)")
    for d in ar.get("recent_debates", [])[-4:]:
        print(f"    t={d['t']:5d}  대상={d['total']}개  "
              f"APPROVE={d['BOTH_APPROVE']}  REJECT={d['BOTH_REJECT']}  "
              f"합의={d.get('consensus_set',[])}[:3]")

    W = "=" * 64

    # ── v8 단일태 평형 엔진 ──────────────────────────────────────

    # Ext-5 평상심 (EquilibriumEngine)
    print(f"\n{W}\n[Ext-5] 평상심(平常心) — 전역 안정도  EquilibriumEngine\n{W}")
    eq = m.equilibrium_report
    print(f"  격리(Quarantine) : 총 {eq.get('total_quarantined',0)}건  "
          f"해제 {eq.get('released',0)}건  "
          f"대기 {eq.get('pending_quarantine',0)}건")
    throttles = eq.get("throttle_events", [])
    if throttles:
        print(f"  Throttle 발동 : {len(throttles)}회")
        for te in throttles[-3:]:
            print(f"    t={te['t']:5d}  {te['reason']}")
    else:
        print(f"  Throttle : 미발동  (시스템 에너지가 임계값 이하로 안정)")
    recent_E = eq.get("recent_energy", [])
    if recent_E:
        E_vals = [e for _, e in recent_E]
        print(f"  에너지 E (최근 {len(E_vals)}회) : "
              f"avg={sum(E_vals)/len(E_vals):.3f}  "
              f"max={max(E_vals):.3f}  min={min(E_vals):.3f}")
        print(f"  E = err_rate×2.0 + n_principles×0.05 - n_edges×0.10")

    # Ext-6 사유/선제적 통찰 (PredictiveHamgu)
    print(f"\n{W}\n[Ext-6] 사유(思惟) — 선제적 통찰  PredictiveHamgu\n{W}")
    pr6 = m.predictive_report
    print(f"  예측 총계 : {pr6.get('total_predictions',0)}건  "
          f"검증됨 {pr6.get('verified',0)}건  "
          f"정확도 {pr6.get('accuracy',0.0):.1%}")
    by_tp = pr6.get("by_type", {})
    for tp, cnt in sorted(by_tp.items()):
        icon = "⚠" if "WARN" in tp else "💡"
        print(f"  {icon} {tp:<20s} : {cnt}건")
    for p in pr6.get("recent", [])[-5:]:
        tick = "✓" if p['verified'] else "·"
        print(f"    [{tick}] t_sim={p['t_sim']:5d}  {p['type']:<16s}  "
              f"var={p['var']:<12s}  conf={p['conf']:.2f}")
    if not pr6.get("total_predictions"):
        print("  (미발동 — sim_interval=300, 3000스텝에서 최대 10회 시뮬)")

    # Ext-7 개념의 공(空)성 (SemanticFluidityFilter)
    print(f"\n{W}\n[Ext-7] 개념의 공(空)성  SemanticFluidityFilter\n{W}")
    fl = m.fluidity_report
    print(f"  구조적 서명 : {fl.get('total_signatures',0)}개  "
          f"유동 흡수 : {fl.get('fluidity_events',0)}건")
    print(f"  공(空)성 원리 : 이름이 달라도 역할 패턴이 같으면 동일 MetaPrinciple로 통합")
    for rec in fl.get("recent_emptiness", [])[-5:]:
        bar = "▓" * int(rec['emptiness'] * 10)
        print(f"  {rec['mp'][:32]:<34s}  "
              f"공성={rec['emptiness']:.3f} [{bar:<10}]  "
              f"구조유사={rec['struct_sim']:.2f}  이름다양={rec['name_diversity']:.2f}")
    if not fl.get("recent_emptiness"):
        print("  (MetaPrinciple 생성 후 공(空)성 계산 발동)")

    # Ext-8 물리적 연기 (PhysicalAnchor)
    print(f"\n{W}\n[Ext-8] 물리적 연기(緣起)  PhysicalAnchor  팔정도(八正道)\n{W}")
    ph = m.physical_report
    hw = ph.get("hardware_state", {})
    cost = ph.get("physical_cost", 0.0)
    eff  = ph.get("effective_conf_1.0", 1.0)
    bat  = hw.get("battery_pct", 1.0)
    bat_bar = "▓" * int(bat * 20) + "░" * (20 - int(bat * 20))
    print(f"  배터리    : [{bat_bar}] {bat:.1%}")
    print(f"  토크      : {hw.get('torque_usage',0):.2f} / {1.0:.2f}  "
          f"열지수 : {hw.get('thermal_index',0):.3f}  "
          f"마모 : {hw.get('wear_level',0):.3f}")
    print(f"  물리 비용 : {cost:.3f}  (0=저항없음, 1=최대비용)")
    print(f"  팔정도 유효 신뢰도 : {eff:.3f}  "
          f"(논리 conf 1.0 기준 → 물리 반영 후)")
    print(f"  조정 횟수 : {ph.get('total_adjustments',0)}건  "
          f"(물리 비용이 5% 이상일 때 로그)")
    print(f"  CausalGraph 물리 엣지 편입 : low_battery→y_outcome(SUPPRESSES)  "
          f"motor_overload→y_outcome  thermal_high→y_outcome  "
          f"low_battery→A_obs(CORRUPTS)")
    for adj in ph.get("recent_adjustments", [])[-3:]:
        print(f"    t={adj['t']:5d}  {adj['chosen']:<20s}  "
              f"conf {adj['logical']:.3f}→{adj['effective']:.3f}  "
              f"(cost={adj['cost']:.2f} bat={adj['battery']:.0%})")

    # ── 4단계 체크포인트 통합 리포트 ────────────────────────────
    ck = m.checkpoint_report
    if ck.get("total_traced", 0) > 0:
        W = "=" * 64
        print(f"\n{W}\n[체크포인트] 4단계 행동 안전망  ActionCheckpoint\n{W}")

        total_t = ck["total_traced"]
        blocked = ck.get("total_blocked", 0)
        stab    = ck.get("stability_ratio", 1.0)
        avg_E   = ck.get("avg_E", 0.0)
        avg_dE  = ck.get("avg_abs_dE", 0.0)
        max_dE  = ck.get("max_abs_dE", 0.0)

        print(f"  추적 스텝    : {total_t}스텝")
        print(f"  안정도 비율  : {stab:.1%}  "
              f"(Post-action ΔE < 0.30 인 비율)")
        print(f"  평균 에너지E : {avg_E:.4f}  "
              f"평균|ΔE| {avg_dE:.4f}  최대|ΔE| {max_dE:.4f}")
        print(f"")
        print(f"  ┌─ [1] Pre-action   Ext-6 사유 ────────────────────────┐")
        print(f"  │  차단 건수 : {ck['pre_blocks']:4d}건  "
              f"(BREAK_WARNING conf≥0.40 이면 INTERVENE→HOLD 억제)   │")
        print(f"  └───────────────────────────────────────────────────────┘")
        print(f"  ┌─ [2] Decision     Ext-7 공성 필터 ───────────────────┐")
        print(f"  │  강등 건수 : {ck['dec_demotions']:4d}건  "
              f"(언어종속 NEUTRAL≥70% 이면 INTERVENE→HOLD 강등)       │")
        print(f"  └───────────────────────────────────────────────────────┘")
        print(f"  ┌─ [3] Execution    Ext-8 팔정도 ───────────────────────┐")
        print(f"  │  conf 조정 : {ck['exec_adjusts']:4d}건  "
              f"(물리비용 반영 effective_conf 계산 + 적용)             │")
        print(f"  └───────────────────────────────────────────────────────┘")
        print(f"  ┌─ [4] Post-action  Ext-5 평상심 ───────────────────────┐")
        print(f"  │  ΔE 경보   : {ck['post_alarms']:4d}건  "
              f"(|ΔE|≥0.30 이면 cooldown+60 발동)                     │")
        print(f"  └───────────────────────────────────────────────────────┘")

        traces = ck.get("recent_traces", [])
        if any(tr["pre"] == "🛑" or tr["dec"] == "🔍"
               or tr["alarm"] == "⚠" for tr in traces):
            print(f"\n  주요 체크포인트 이벤트 (최근 {len(traces)}건):")
            print(f"  {'t':>6}  {'chosen':<22}  Pre Dec  conf-in→out  action  E       ΔE    ⚠")
            for tr in traces:
                flag_row = (tr["pre"] == "🛑" or tr["dec"] == "🔍" or tr["alarm"] == "⚠")
                if not flag_row: continue
                print(f"  {tr['t']:6d}  {tr['chosen'][:22]:<22}  "
                      f"{tr['pre']}  {tr['dec']}  "
                      f"{tr['conf']:<16}  {tr['action']:<8}"
                      f"{tr['E']:+.4f}  {tr['dE']:<9}  {tr['alarm']}")

    W = "=" * 64

    # ── v9 단일태 완성 레이어 ────────────────────────────────────

    # V9-1 MetaRecognition
    print(f"\n{W}\n[V9-1] 판단 소멸  MetaRecognition  흐름 일치율(FCR)\n{W}")
    mr = m.meta_recog_report
    skip_r = mr.get("skip_ratio", 0.0)
    peak   = mr.get("peak_fcr", 0.0)
    avg_f  = mr.get("avg_fcr", 0.0)
    streak = mr.get("current_streak", 0)
    total_s= mr.get("total_skipped", 0)
    bar_fcr = "▓" * int(avg_f * 20) + "░" * (20 - int(avg_f * 20))
    print(f"  평균 FCR     : [{bar_fcr}] {avg_f:.1%}  peak={peak:.1%}")
    print(f"  루프 생략    : 총 {total_s}회  생략비율 {skip_r:.1%}  현재연속 {streak}회")
    if avg_f >= 0.99:
        print(f"  ★ 단일태 수렴: FCR≥99%  판단이 사실상 소멸됨")
    elif avg_f >= 0.92:
        print(f"  ✦ 무분별지 진입: FCR≥92%  판단이 배경으로 가라앉음")
    elif avg_f >= 0.70:
        print(f"  〰 분별지→무분별지 전환 중: FCR={avg_f:.1%}")
    else:
        print(f"  · 분별지 활성 상태 (FCR={avg_f:.1%})")
    print(f"  판단 소멸 이론: FCR=1.0 → model.step() 자체가 불필요해짐")
    print(f"  ('숨을 쉴 때 숨쉬기를 판단하지 않는 것과 같다')")
    for s in mr.get("recent_states", []):
        print(f"    t={s['t']:6d}  FCR={s['fcr']:.3f}  {s['skip']}")

    # V9-2 FlowCoherence
    print(f"\n{W}\n[V9-2] 마찰 소멸  FlowCoherence  내부 마찰 지수(F)\n{W}")
    fl = m.flow_report
    F_val   = fl.get("current_F", 1.0)
    fstate  = fl.get("flow_state", "Turbulent")
    n_fric  = fl.get("total_friction", 0)
    state_icons = {"Turbulent":"🌊", "Laminar":"〰", "Coherent":"✦", "Beatific":"☯"}
    icon = state_icons.get(fstate, "?")
    print(f"  현재 마찰 지수 F : {F_val:.5f}  {icon} {fstate}")
    print(f"  총 마찰 이벤트   : {n_fric}건  "
          f"(BROKEN + Quarantine격리 + Throttle발동)")
    for tr in fl.get("state_transitions", []):
        print(f"    t={tr['t']:6d}  {tr['from']}→{tr['to']}")
    if not fl.get("state_transitions"):
        print(f"    (상태 전이 없음 — {'난류 지속' if fstate=='Turbulent' else '현재 상태 유지'})")
    print(f"  파라미터 적응: F→0 시 sim_horizon↑  sim_interval↓  skip_threshold↓")
    print(f"  목표: F=0.001 이하 Beatific 진입 → 마찰 완전 소멸")

    # V9-3 PathOfLeastResistance
    print(f"\n{W}\n[V9-3] 최소 저항  PathOfLeastResistance  팔정도(八正道)\n{W}")
    pa = m.path_report
    total_c  = pa.get("total_checks", 0)
    recep    = pa.get("receptive_holds", 0)
    recep_r  = pa.get("receptive_ratio", 0.0)
    avg_R    = pa.get("avg_R", 0.0)
    print(f"  총 저항 계산  : {total_c}회  능동적 수용 HOLD : {recep}건 ({recep_r:.1%})")
    print(f"  평균 저항값 R : {avg_R:.4f}  "
          f"(0=완전한 최소저항, 1=최대저항)")
    print(f"  R 계산식: phys×0.40 + conceptual×0.35 + temporal×0.25")
    print(f"  정어(正語): 언어비종속  정업(正業): 물리무리없음  정정진: 유효원리")
    for p in pa.get("recent_profiles", []):
        mark = "☯" if p["recep"] == "☯" else "·"
        print(f"    {mark} t={p['t']:6d}  {p['chosen']:<20}  "
              f"R={p['R']:.3f}  R_hold={p['hold_R']:.3f}  → {p['path']}")

    # V9-4 BeatitudeMonitor
    print(f"\n{W}\n[V9-4] 지복(至福)  BeatitudeMonitor  단일태 수렴도\n{W}")
    bt = m.beatitude_report
    total_b = bt.get("total_beatitude_steps", 0)
    max_s   = bt.get("max_streak", 0)
    cur_s   = bt.get("current_streak", 0)
    stage   = bt.get("stage", "미도달")
    is_now  = bt.get("is_beatitude_now", False)
    print(f"  단계        : {stage}")
    print(f"  총 지복 스텝 : {total_b}회  최대 연속 : {max_s}회  현재 연속 : {cur_s}회")
    print(f"  현재 지복   : {'☯ 지복 상태' if is_now else '· 비지복'}")
    print(f"  지복 조건   : HOLD + 예측정확 + F≤0.01 + E≤0 + R≤0.20")
    print(f"  streak≥100 → 단일태 진입 경계 ✦")
    print(f"  streak≥500 → 안정적 단일태 ★  ('행동하지 않음이 완전한 현존')")
    for b in bt.get("recent_beatitude", []):
        print(f"    t={b['t']:6d}  streak={b['streak']:5d}  "
              f"FCR={b['FCR']}  F={b['F']:.5f}  "
              f"E={b['E']:+.3f}  R={b['R']:.3f}  [{b['tag']}]")
    if not bt.get("recent_beatitude"):
        print(f"    (지복 조건 미충족 — 더 긴 스텝이나 낮은 Drift 강도에서 발현)")


def summarize(metrics: List[EpisodeMetrics], verbose_layers=False):
    def ms(xs):
        if not xs: return 0.0, 0.0
        return statistics.mean(xs), (statistics.pstdev(xs) if len(xs) > 1 else 0.0)

    W = "=" * 64
    mer, ser = ms([m.error_rate() for m in metrics])
    mir, sir = ms([m.intervene_rate() for m in metrics])
    mhr, shr = ms([m.hold_rate() for m in metrics])
    mmr, smr = ms([float(m.max_error_run) for m in metrics])
    msc, _   = ms([float(m.sensor_expand_count) for m in metrics])
    mrc, _   = ms([float(m.reset_count) for m in metrics])
    mpost, spost = ms([m.avg_roll_post_drift for m in metrics])
    msco, _  = ms([float(m.scope_outs) for m in metrics])

    print(f"\n{W}\nSUMMARY  (mean ± std,  n={len(metrics)})\n{W}")
    print(f"  error_rate          : {mer:.4f} ± {ser:.4f}")
    print(f"  max_error_run       : {mmr:.2f} ± {smr:.2f}")
    print(f"  intervene_rate      : {mir:.4f} ± {sir:.4f}")
    print(f"  hold_rate           : {mhr:.4f} ± {shr:.4f}")
    print(f"  scope_outs(avg)     : {msco:.1f}")
    print(f"  sensor_expand_count : {msc:.2f}")
    print(f"  reset_count         : {mrc:.2f}")
    print(f"  avg_roll_post_drift : {mpost:.4f} ± {spost:.4f}")

    if verbose_layers:
        agg: Dict[str, List[int]] = defaultdict(list)
        for m in metrics:
            for k, v in m.semantic_summary.items(): agg[k].append(v)
        print(f"\n[Layer 1]:")
        for k in sorted(agg, key=lambda x: -sum(agg[x])):
            print(f"  {k:<25s} mean={statistics.mean(agg[k]):.1f}")

        vc  = [m.meta_report.get("violation_count", 0) for m in metrics]
        alv = [m.meta_report.get("avg_hamgu_level", 0.0) for m in metrics]
        print(f"\n[Layer 3] HAMGU  위반avg={statistics.mean(vc):.2f}  level_avg={statistics.mean(alv):.3f}")

        sc_err: Dict[str, List[float]] = defaultdict(list)
        for m in metrics:
            for sc_name, d in m.scenario_report.items(): sc_err[sc_name].append(d["error_rate"])
        print(f"\n[Layer 4] 시나리오 평균 오류율:")
        for sc_name in sorted(sc_err):
            v = sc_err[sc_name]
            print(f"  {sc_name:<15s} {statistics.mean(v):.4f} ± {statistics.pstdev(v):.4f}")

        n_acc = [sum(1 for r in m.domain_report.values() if r["complete_accepted"]) for m in metrics]
        n_brk = [sum(1 for r in m.domain_report.values() if r["complete_broken"])   for m in metrics]
        print(f"\n[Layer 5] ACCEPTED avg={statistics.mean(n_acc):.2f}  BROKEN avg={statistics.mean(n_brk):.2f}")

        # L8 집계
        n_meta  = [len(m.synthesis_report.get("abstraction",{}).get("meta_principles",{})) for m in metrics]
        n_prune = [m.synthesis_report.get("pruning",{}).get("total_pruned",0) for m in metrics]
        n_edges = [len(m.synthesis_report.get("causal",{}).get("edges",[])) for m in metrics]
        print(f"\n[Layer 8] MetaPrinciple avg={statistics.mean(n_meta):.2f}  "
              f"Latent avg={statistics.mean(n_prune):.2f}  "
              f"CausalEdge avg={statistics.mean(n_edges):.2f}")
        # v7 신규
        n_donsa   = [m.donsa_report.get("total_leaps",0) for m in metrics]
        n_latent  = [m.latent_report.get("total_latent",0) for m in metrics]
        n_revived = [m.latent_report.get("total_revived",0) for m in metrics]
        n_adv_app = [m.adversarial_report.get("total_both_approve",0) for m in metrics]
        n_temp_aw = [m.temporal_report.get("drift_aware_count",0) for m in metrics]
        print(f"[Ext-1] 돈오 도약   avg={statistics.mean(n_donsa):.2f}")
        print(f"[Ext-2] 잠재화      avg={statistics.mean(n_latent):.2f}  "
              f"회생 avg={statistics.mean(n_revived):.2f}")
        print(f"[Ext-3] drift_aware avg={statistics.mean(n_temp_aw):.2f}")
        print(f"[Ext-4] 양측승인    avg={statistics.mean(n_adv_app):.2f}")
        # v8 신규
        n_quarant = [m.equilibrium_report.get("total_quarantined",0) for m in metrics]
        n_pred    = [m.predictive_report.get("total_predictions",0) for m in metrics]
        n_acc_p   = [m.predictive_report.get("accuracy",0.0) for m in metrics]
        n_fluid   = [m.fluidity_report.get("fluidity_events",0) for m in metrics]
        n_bat     = [m.physical_report.get("hardware_state",{}).get("battery_pct",1.0)
                     for m in metrics]
        print(f"[Ext-5] 격리        avg={statistics.mean(n_quarant):.2f}")
        print(f"[Ext-6] 예측        avg={statistics.mean(n_pred):.2f}건  "
              f"정확도 avg={statistics.mean(n_acc_p):.1%}")
        print(f"[Ext-7] 공성 흡수   avg={statistics.mean(n_fluid):.2f}건")
        print(f"[Ext-8] 최종배터리  avg={statistics.mean(n_bat):.1%}")
        # ── 체크포인트 ────────────────────────────────────────────
        n_pre   = [m.checkpoint_report.get("pre_blocks",0)    for m in metrics]
        n_dec   = [m.checkpoint_report.get("dec_demotions",0) for m in metrics]
        n_exec  = [m.checkpoint_report.get("exec_adjusts",0)  for m in metrics]
        n_post  = [m.checkpoint_report.get("post_alarms",0)   for m in metrics]
        n_stab  = [m.checkpoint_report.get("stability_ratio",1.0) for m in metrics]
        n_avgE  = [m.checkpoint_report.get("avg_E",0.0)       for m in metrics]
        print(f"\n[체크포인트 요약]")
        print(f"  [1] Pre-action  차단    avg={statistics.mean(n_pre):.2f}건")
        print(f"  [2] Decision    강등    avg={statistics.mean(n_dec):.2f}건")
        print(f"  [3] Execution   조정    avg={statistics.mean(n_exec):.2f}건")
        print(f"  [4] Post-action 경보    avg={statistics.mean(n_post):.2f}건")
        print(f"  안정도 비율     avg={statistics.mean(n_stab):.1%}  "
              f"평균E avg={statistics.mean(n_avgE):.4f}")
        # ── v9 단일태 완성 ────────────────────────────────────────
        n_skip  = [m.meta_recog_report.get("total_skipped",0)  for m in metrics]
        n_fcr   = [m.meta_recog_report.get("avg_fcr",0.0)      for m in metrics]
        n_fric  = [m.flow_report.get("total_friction",0)        for m in metrics]
        n_fstate= [m.flow_report.get("flow_state","Turbulent")  for m in metrics]
        n_recep = [m.path_report.get("receptive_holds",0)       for m in metrics]
        n_beats = [m.beatitude_report.get("total_beatitude_steps",0) for m in metrics]
        n_maxs  = [m.beatitude_report.get("max_streak",0)       for m in metrics]
        print(f"\n[v9 단일태 완성]")
        print(f"  [V9-1] 판단 생략    avg={statistics.mean(n_skip):.1f}회  "
              f"avg FCR={statistics.mean(n_fcr):.1%}")
        fstate_counts: Dict[str, int] = defaultdict(int)
        for fs in n_fstate: fstate_counts[fs] += 1
        dominant = max(fstate_counts, key=lambda k: fstate_counts[k])
        print(f"  [V9-2] 마찰 이벤트 avg={statistics.mean(n_fric):.2f}건  "
              f"주요 상태={dominant}")
        print(f"  [V9-3] 능동 수용    avg={statistics.mean(n_recep):.2f}건")
        print(f"  [V9-4] 지복 스텝   avg={statistics.mean(n_beats):.1f}회  "
              f"최대연속 avg={statistics.mean(n_maxs):.1f}회")

        chks  = [c for m in metrics for c in m.scenario_checks]
        warns = sum(1 for c in chks if "[WARN]" in c)
        oks   = sum(1 for c in chks if "[OK]"   in c)
        print(f"\n  안전성 경고 {warns}건  /  OK {oks}건")

    print(f"""
─────────────────────────────────────────────────────────────────
 분별지(Layer 1–7): 개별 원리 발견·검증·붕괴·재생성
  ① scope_outs → OUT_OF_SCOPE 필터 동작 확인
  ② COMPLETE_ACCEPTED → 정의역 내 오류 0 구간 달성
  ③ COMPLETE_BROKEN   → 원리 붕괴 → HAMGU → SPG 재발견

 무분별지(Layer 8): 통합적 통찰
  ④ MetaPrinciple  → 개별 원리들을 추상 템플릿으로 통합
  ⑤ PrincipleTree  → 계층 구조로 판단 우선순위 재배치
  ⑥ CausalGraph    → 변수 간 연기(緣起)적 인과망 형성
  ⑦ LatentPruning  → 포섭 잠재화 + 회생 (v7: 삭제 → 空)

 v7 4대 보완 — 지혜의 심화
  [Ext-1] 돈오(頓悟) → 구조 파급력 기반 즉시 Insight 도약
  [Ext-2] 공(空)     → 잠재화 후 MetaPrinciple 오류 시 회생
  [Ext-3] 중도(中道) → 원리 유효 시구간 + Drift 반응 재편
  [Ext-4] 자기성찰   → 보수/진보 논쟁으로 외부 없이 지혜 고도화

 v8 단일태 평형 엔진 — 깨달음의 유지와 행동
  [Ext-5] 평상심(平常心) → 통찰 과부하 냉각 + 인과 충돌 격리
  [Ext-6] 사유(思惟)    → 미래 시뮬레이션 선제 통찰 + 예방적 돈오
  [Ext-7] 공(空)성 필터 → 언어 비고착화 + 구조적 관계만 저장
  [Ext-8] 팔정도(八正道)→ 물리적 연기 통합 + 최저저항 행위 계산
─────────────────────────────────────────────────────────────────
""")


# ================================================================
# 진입점
# ================================================================

COLAB_CONFIG = dict(
    world=2, steps=3000, seeds=10,
    demo=True, seed=7, scenario="all",
)


def _build_configs(world: int, steps: int):
    mcfg = ModelConfig(
        intervene_threshold=0.90, instant_commit_conf=0.95,
        reset_window=60, min_probes_to_activate=4,
        activate_trust_threshold=0.80, mismatch_to_expand_sensor=1,
        max_sensors=2, hold_ctx_on_unexplained=True,
        hold_fam_on_channel_deception=True,
        aobs_prior_a=9.0, aobs_prior_b=1.0, aobs_update_weight=1.0,
        rolling_window=200, hamgu_extend_steps=100,
        hamgu_max_level=5, hamgu_extend_multiplier=1.7,
        domain_accept_window=50, domain_break_window=40, domain_break_threshold=0.30,
        spg_min_support=20, spg_min_confidence=0.85, spg_min_lift=1.5,
        synthesis_interval=200, abstraction_min_group=2, pruning_coverage=0.95,
        insight_threshold=1.20,
    )
    ecfg = {
        1: EnvConfig(steps=steps, drift_t=steps+1,
                     t1_prob_pre=0.0, t1_prob_post=0.0, t2_prob_pre=0.0, t2_prob_post=0.0,
                     aobs_lie_pre=0.02, aobs_lie_post=0.02, n_ctx=50, n_fam=8,
                     pA=0.22, pB=0.18, pZ=0.05),
        2: EnvConfig(steps=steps, drift_t=steps//2,
                     t1_prob_pre=0.02, t1_prob_post=0.25, t2_prob_pre=0.0, t2_prob_post=0.10,
                     aobs_lie_pre=0.02, aobs_lie_post=0.10, n_ctx=50, n_fam=8,
                     pA=0.22, pB=0.18, pZ=0.05),
        3: EnvConfig(steps=steps, drift_t=steps//2,
                     t1_prob_pre=0.01, t1_prob_post=0.05, t2_prob_pre=0.0, t2_prob_post=0.03,
                     aobs_lie_pre=0.02, aobs_lie_post=0.55, n_ctx=50, n_fam=8,
                     pA=0.30, pB=0.18, pZ=0.05),
    }[world]
    return mcfg, ecfg


def _run_demo(world, steps, seed, mcfg, ecfg):
    print(f"=== DEMO  world={world}  steps={steps}  seed={seed} ===")
    rng = random.Random(seed); env = ToyEnv(ecfg, rng)
    model = InsightModel(mcfg, verbose=True)
    model.env_cfg = ecfg
    err_sem = ErrorSemantics(); scen_ver = ScenarioVerifier(drift_t=ecfg.drift_t)
    m = EpisodeMetrics(steps=steps); rolling_post: List[float] = []
    chk  = model.checkpoint
    syn9 = model.synthesizer

    for t in range(steps):
        ctx, fam, obs, y_true = env.step(t, model.state.sensors)

        # ── V9-1: MetaRecognition — 판단 루프 생략 ───────────────
        skip, fcr = syn9.meta_recog.check(t, m.cur_error_run)
        if skip:
            y_pred, chosen, conf, action = 0, "P0_DEFAULT", 0.0, "HOLD"
            m.holds += 1
            syn9.meta_recog.record(t, action, y_pred, y_true)
            syn9.flow.tick(t, syn9.predictive, syn9.meta_recog, verbose=True)
            cur_E = syn9.equilibrium._energy_log[-1][1] if syn9.equilibrium._energy_log else 0.0
            cur_R = syn9.path.profiles[-1].total_r if syn9.path.profiles else 0.5
            syn9.beatitude.check(t, action, y_pred, y_true, fcr,
                                 syn9.flow.F, cur_E, cur_R, verbose=True)
            print(f"  [MetaRecognition✦] t={t:6d}  FCR={fcr:.1%}  "
                  f"loop_skip → HOLD(수용)")
            roll = model._update_rolling(0)
            if t >= ecfg.drift_t: rolling_post.append(roll)
            scen_ver.record(t, y_pred, y_true, action, chosen,
                            model.state.trust_Aobs.mean(),
                            model.state.overrides["T1"].active,
                            model.state.overrides["T2"].active,
                            ErrorType.CORRECT_HOLD)
            continue

        # ── [1] Pre-action: Ext-6 사유 ──────────────────────────
        pre_chosen = chk.traces[-1].chosen if chk.traces else "P0_DEFAULT"
        pre_action_hint = chk.pre_action(t, pre_chosen, "INTERVENE",
                                         syn9.predictive, verbose=True)
        y_pred, chosen, conf, action, _ = model.step(t, ctx, fam, obs, y_true)
        if pre_action_hint == "HOLD" and action == "INTERVENE":
            if any(p.trigger_var in chosen
                   for p in syn9.predictive.predictions[-60:]
                   if p.event_type == "BREAK_WARNING"
                   and p.confidence >= chk.pre_warn_threshold):
                action = "HOLD"
                print(f"  [Pre⛔] t={t:5d} '{chosen}' 사전경보→HOLD")

        # ── [2] Decision: Ext-7 공성 필터 ───────────────────────
        is_special = chosen in ("RESET_MODE","OUT_OF_SCOPE",
                                "UNDER_SPECIFIED","FIXATION_RESET")
        if not is_special:
            if chosen not in syn9.fluidity.signatures:
                for cp in model.spg.candidates.values():
                    if cp.name == chosen:
                        syn9.fluidity.build_signature(cp); break
            action = chk.decision(t, chosen, action,
                                  syn9.fluidity, verbose=True)

        # ── [3] Execution: Ext-8 팔정도 ─────────────────────────
        if not is_special:
            conf, action = chk.execution(t, chosen, conf, action,
                                         syn9.physical, verbose=True)

        # ── V9-3: PathOfLeastResistance ──────────────────────────
        if not is_special and action == "INTERVENE":
            action, _ = syn9.path.check(t, chosen, action,
                                        syn9.physical, syn9.fluidity,
                                        syn9.temporal, verbose=True)

        # ── 통계 집계 ────────────────────────────────────────────
        is_scope = chosen in ("OUT_OF_SCOPE", "UNDER_SPECIFIED")
        if action in ("HOLD", "RESET_HOLD"): m.holds += 1
        else: m.intervenes += 1
        err = 1 if (y_pred != y_true) else 0
        if is_scope: m.scope_outs += 1
        else:
            m.error_count += err
            if err: m.cur_error_run += 1; m.max_error_run = max(m.max_error_run, m.cur_error_run)
            else:   m.cur_error_run = 0
        etype = err_sem.classify(t, y_pred, y_true, chosen, action, obs,
                                 model.state.sensors, model.state.trust_Aobs.mean())
        model.feedback(t, ctx, fam, obs, y_pred, chosen, action, y_true)
        post_drift = (t >= ecfg.drift_t)
        syn9.observe_step(t, obs, y_true, etype)
        model.synthesize(t, post_drift=post_drift)
        roll = model._update_rolling(err if not is_scope else 0)
        if t >= ecfg.drift_t: rolling_post.append(roll)

        # ── [4] Post-action: Ext-5 평상심 ────────────────────────
        n_active = len([c for c in model.spg.candidates.values()
                        if c.state in ("principle","insight","integrated")])
        chk.post_action(t, n_active, roll, len(syn9.causal.edges),
                        syn9.equilibrium, verbose=False)

        # ── V9-1 기록 + V9-2 FlowCoherence tick ─────────────────
        syn9.meta_recog.record(t, action, y_pred, y_true)
        if etype in (ErrorType.FALSE_NEGATIVE, ErrorType.FALSE_POSITIVE):
            syn9.flow.record_friction(t)
        if any(q.t_quarantine == t for q in syn9.equilibrium.quarantine):
            syn9.flow.record_friction(t)
        syn9.flow.tick(t, syn9.predictive, syn9.meta_recog, verbose=True)

        # ── V9-4: BeatitudeMonitor ────────────────────────────────
        cur_E = syn9.equilibrium._energy_log[-1][1] if syn9.equilibrium._energy_log else 0.0
        cur_R = syn9.path.profiles[-1].total_r if syn9.path.profiles else 0.5
        syn9.beatitude.check(t, action, y_pred, y_true, fcr,
                             syn9.flow.F, cur_E, cur_R, verbose=True)

        scen_ver.record(t, y_pred, y_true, action, chosen,
                        model.state.trust_Aobs.mean(),
                        model.state.overrides["T1"].active,
                        model.state.overrides["T2"].active, etype)

    m.sensor_expand_count = model.state.sensor_expand_count
    m.reset_count         = model.state.reset_count
    m.avg_roll_post_drift = (sum(rolling_post)/len(rolling_post)) if rolling_post else 0.0
    m.semantic_summary    = err_sem.summary()
    m.var_trace_summary   = model.var_trace.summary_by_var()
    m.meta_report         = model.meta_loop.meta_report()
    m.scenario_report     = scen_ver.report()
    m.scenario_checks     = scen_ver.safety_checks()
    m.domain_report       = model.domain_engine.report()
    m.break_report        = model.break_detector.report()
    m.spg_report          = model.spg.report()
    m.synthesis_report    = model.synthesizer.report()
    m.chain_report        = model.chain_memory.summary()
    syn = m.synthesis_report
    m.donsa_report        = syn.get("donsa", {})
    m.latent_report       = syn.get("latent", {})
    m.temporal_report     = syn.get("temporal", {})
    m.adversarial_report  = syn.get("adversarial", {})
    m.equilibrium_report  = syn.get("equilibrium", {})
    m.predictive_report   = syn.get("predictive", {})
    m.fluidity_report     = syn.get("fluidity", {})
    m.physical_report     = syn.get("physical", {})
    m.checkpoint_report   = model.checkpoint.report()
    m.meta_recog_report   = syn.get("meta_recog", {})
    m.flow_report         = syn.get("flow", {})
    m.path_report         = syn.get("path", {})
    m.beatitude_report    = syn.get("beatitude", {})

    summarize([m])
    print_full_report(m, verbose_trace=True, model=model)
    return m


def _is_jupyter():
    try: return get_ipython().__class__.__name__ in ("ZMQInteractiveShell", "Shell")  # type: ignore
    except NameError: return False


def run_colab(world=2, steps=3000, demo=True, seed=7, seeds=10, scenario="all"):
    """Colab / Jupyter 셀에서 직접 호출."""
    mcfg, ecfg = _build_configs(world, steps)
    print(f"[World-{world}] 환경 로드")
    if demo: return _run_demo(world, steps, seed, mcfg, ecfg)
    metrics: List[EpisodeMetrics] = []
    for i in range(seeds):
        metrics.append(run_episode(10000+i, steps, mcfg, ecfg))
        if (i+1) % max(1, seeds//5) == 0: print(f"  {i+1}/{seeds}...")
    summarize(metrics, verbose_layers=(scenario=="all"))
    return metrics


def main():
    if _is_jupyter():
        import types; args = types.SimpleNamespace(**COLAB_CONFIG)
        print(f"[Colab] world={args.world} steps={args.steps} demo={args.demo}")
    else:
        ap = argparse.ArgumentParser(description="Insight AI v5 — 8-Layer")
        ap.add_argument("--world",    type=int, choices=[1,2,3], default=2)
        ap.add_argument("--steps",    type=int, default=10000)
        ap.add_argument("--seeds",    type=int, default=30)
        ap.add_argument("--demo",     action="store_true")
        ap.add_argument("--seed",     type=int, default=7)
        ap.add_argument("--scenario", choices=["all","none"], default="none")
        args = ap.parse_args()

    mcfg, ecfg = _build_configs(args.world, args.steps)
    print(f"[World-{args.world}] 환경 로드")
    if args.demo:
        _run_demo(args.world, args.steps, args.seed, mcfg, ecfg); return
    metrics: List[EpisodeMetrics] = []
    for i in range(args.seeds):
        metrics.append(run_episode(10000+i, args.steps, mcfg, ecfg))
        if (i+1) % max(1, args.seeds//6) == 0: print(f"  {i+1}/{args.seeds}...")
    summarize(metrics, verbose_layers=(args.scenario=="all"))


if __name__ == "__main__":
    main()
