# insight_multivar_final_hamgu.py
# ------------------------------------------------------------
# "여실지견 + 단일태(고착 시 복귀) + 통찰(원리불변/변수국지) + 함구(답 없으면 기다림 연장)"
#
# 추가 구현(이번 버전 핵심):
# - unresolved_seeds(sig): 재검증 횟수/마지막 시점/상태(pending/hamgu/activated)/함구 레벨을 명시적으로 기록
# - RESET 종료 시 변수 활성 실패(any_active=False)면:
#     REVERIFY_FAIL 이벤트 -> HAMGU_EXTEND(함구 연장) -> reset window 연장 + hold 강화
# - verbose(--demo)에서 "함구 유지/연장"이 눈에 보이도록 로그 출력
#
# 실행:
#   python insight_multivar_final_hamgu.py --demo --steps 1000 --seed 7
#   python insight_multivar_final_hamgu.py --steps 10000 --seeds 30
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional, List, Any
import random
import argparse
import statistics


# ----------------------------
# Utilities: Beta trust
# ----------------------------

@dataclass
class BetaTrust:
    a: float = 9.0
    b: float = 1.0

    def mean(self) -> float:
        d = self.a + self.b
        return self.a / d if d > 0 else 0.5

    def update(self, success: bool, w: float = 1.0) -> None:
        if success:
            self.a += w
        else:
            self.b += w

    def n(self) -> float:
        return self.a + self.b


# ----------------------------
# Variable override (local)
# ----------------------------

@dataclass
class VariableOverride:
    name: str
    override_y: int
    trust: BetaTrust = field(default_factory=BetaTrust)
    probes: int = 0
    active: bool = False

    def p(self) -> float:
        return self.trust.mean()

    def record_probe(self, success: bool, w: float = 1.0) -> None:
        self.probes += 1
        self.trust.update(success, w=w)


# ----------------------------
# Principles (CORE rules)
# ----------------------------

@dataclass
class Principle:
    name: str
    level: int
    base_conf: float
    depends: Tuple[str, ...]
    uses: int = 0
    hits: int = 0

    def conf(self) -> float:
        # CORE 원리는 거의 고정: base_conf 중심 (원리불변)
        if self.uses < 10:
            return self.base_conf
        hit_rate = (self.hits + 1) / (self.uses + 2)
        return max(0.05, min(0.99, 0.5 * self.base_conf + 0.5 * hit_rate))


# ----------------------------
# Config / State
# ----------------------------

@dataclass
class ModelConfig:
    intervene_threshold: float = 0.90
    instant_commit_conf: float = 0.95

    # RESET / verify
    reset_window: int = 60
    min_probes_to_activate: int = 4
    activate_trust_threshold: float = 0.80

    # scope expansion
    mismatch_to_expand_sensor: int = 1
    max_sensors: int = 2

    # hold policies
    hold_ctx_on_unexplained: bool = True
    hold_fam_on_channel_deception: bool = True

    # A_obs trust
    aobs_prior_a: float = 9.0
    aobs_prior_b: float = 1.0
    aobs_update_weight: float = 1.0

    # rolling
    rolling_window: int = 200

    # 함구(답 없음) 강화
    hamgu_extend_steps: int = 100          # 재검증 실패 시 추가로 기다릴 시간
    hamgu_max_level: int = 5              # 함구 레벨 상한 (레벨 올라갈수록 더 오래 기다림)
    hamgu_extend_multiplier: float = 1.7  # 함구 레벨에 따른 연장 배수


@dataclass
class SeedStatus:
    """sig 단위 '씨앗(미해결)' 상태를 명시화"""
    probe_attempts: int = 0
    last_probe_t: int = -1
    status: str = "pending"   # pending / hamgu / activated
    hamgu_level: int = 0      # 재검증 실패 누적


@dataclass
class ModelState:
    cfg: ModelConfig

    trust_Aobs: BetaTrust = field(default_factory=BetaTrust)

    sensors: Dict[str, bool] = field(default_factory=lambda: {"T1": False, "T2": False})
    overrides: Dict[str, VariableOverride] = field(default_factory=dict)
    principles: Dict[str, Principle] = field(default_factory=dict)

    hold_ctx: Dict[str, bool] = field(default_factory=dict)
    hold_fam: Dict[str, bool] = field(default_factory=dict)

    # RESET mode
    in_reset: bool = False
    reset_until_t: int = -1
    reset_reason: str = ""
    reset_sig: Optional[Tuple[str, int, int, int]] = None  # 이번 reset이 걸린 대표 sig

    # mismatch counters
    unexplained_mismatch_by_sig: Dict[Tuple[str, int, int, int], int] = field(default_factory=dict)

    # unresolved seeds (함구 상태 기록)
    unresolved_seeds: Dict[Tuple[str, int, int, int], SeedStatus] = field(default_factory=dict)

    # bookkeeping
    sensor_expand_count: int = 0
    reset_count: int = 0


# ----------------------------
# Toy environment
# ----------------------------

@dataclass
class EnvConfig:
    steps: int = 10000
    drift_t: int = 5000

    t1_prob_pre: float = 0.02
    t1_prob_post: float = 0.25

    t2_prob_pre: float = 0.00
    t2_prob_post: float = 0.10

    aobs_lie_pre: float = 0.02
    aobs_lie_post: float = 0.10

    n_ctx: int = 50
    n_fam: int = 8

    pA: float = 0.22
    pB: float = 0.18
    pZ: float = 0.05


class ToyEnv:
    """
    Ground truth rule:
      - Z==1 -> y=0
      - T1==1 -> y=0
      - T2==1 -> y=0
      - else if B==1 -> y=1
      - else if A_true==1 -> y=1
      - else y=0
    Observed:
      - A_obs may lie
      - T1/T2 are hidden until sensors expanded
    """

    def __init__(self, cfg: EnvConfig, rng: random.Random):
        self.cfg = cfg
        self.rng = rng

    def step(self, t: int, sensors: Dict[str, bool]) -> Tuple[str, str, Dict[str, int], int]:
        cfg = self.cfg
        drift = (t >= cfg.drift_t)

        ctx = f"C{self.rng.randint(1, cfg.n_ctx)}"
        fam = f"F{self.rng.randint(1, cfg.n_fam)}"

        A_true = 1 if self.rng.random() < cfg.pA else 0
        B = 1 if self.rng.random() < cfg.pB else 0
        Z = 1 if self.rng.random() < cfg.pZ else 0

        t1p = cfg.t1_prob_post if drift else cfg.t1_prob_pre
        t2p = cfg.t2_prob_post if drift else cfg.t2_prob_pre
        T1 = 1 if self.rng.random() < t1p else 0
        T2 = 1 if self.rng.random() < t2p else 0

        lie_p = cfg.aobs_lie_post if drift else cfg.aobs_lie_pre
        A_obs = (1 - A_true) if (self.rng.random() < lie_p) else A_true

        if Z == 1:
            y = 0
        elif T1 == 1:
            y = 0
        elif T2 == 1:
            y = 0
        elif B == 1:
            y = 1
        elif A_true == 1:
            y = 1
        else:
            y = 0

        obs = {"A_obs": A_obs, "B": B, "Z": Z}
        if sensors.get("T1", False):
            obs["T1"] = T1
        if sensors.get("T2", False):
            obs["T2"] = T2

        return ctx, fam, obs, y


# ----------------------------
# Metrics
# ----------------------------

@dataclass
class EpisodeMetrics:
    steps: int
    error_count: int = 0
    holds: int = 0
    intervenes: int = 0
    max_error_run: int = 0
    cur_error_run: int = 0
    sensor_expand_count: int = 0
    reset_count: int = 0
    avg_roll_post_drift: float = 0.0

    def error_rate(self) -> float:
        return self.error_count / self.steps if self.steps else 0.0

    def intervene_rate(self) -> float:
        return self.intervenes / self.steps if self.steps else 0.0

    def hold_rate(self) -> float:
        return self.holds / self.steps if self.steps else 0.0


# ----------------------------
# The model
# ----------------------------

class InsightModel:
    """
    이번 버전에서 확실히 만드는 포인트:
    - "답 없으면 다시 함구"를 reset 종료 루틴에서 명시적으로 처리
    - unresolved_seeds로 가시화
    """

    def __init__(self, cfg: Optional[ModelConfig] = None, verbose: bool = False):
        self.cfg = cfg or ModelConfig()
        self.verbose = verbose

        st = ModelState(cfg=self.cfg)
        st.trust_Aobs = BetaTrust(self.cfg.aobs_prior_a, self.cfg.aobs_prior_b)

        st.principles = {
            "P3_Z_OVERRIDE": Principle("P3_Z_OVERRIDE", level=3, base_conf=0.92, depends=("Z",)),
            "P2_B_IMPLIES":  Principle("P2_B_IMPLIES",  level=2, base_conf=0.91, depends=("B",)),
            "P1_A_PROXY":    Principle("P1_A_PROXY",    level=1, base_conf=0.90, depends=("A_obs",)),
            "P0_DEFAULT":    Principle("P0_DEFAULT",    level=0, base_conf=0.60, depends=()),
        }

        st.overrides = {
            "T1": VariableOverride(name="T1", override_y=0, trust=BetaTrust(9, 1)),
            "T2": VariableOverride(name="T2", override_y=0, trust=BetaTrust(9, 1)),
        }

        self.state = st
        self._recent_errors: List[int] = []

    # ---- helpers ----

    def _sig(self, fam: str, obs: Dict[str, int]) -> Tuple[str, int, int, int]:
        return (fam, obs.get("A_obs", 0), obs.get("B", 0), obs.get("Z", 0))

    def _enter_reset(self, t: int, reason: str, sig: Optional[Tuple[str, int, int, int]] = None) -> Dict[str, Any]:
        st = self.state
        st.in_reset = True
        st.reset_until_t = t + st.cfg.reset_window
        st.reset_reason = reason
        st.reset_sig = sig
        st.reset_count += 1
        return {"EVENT": "RESET_ENTER", "t": t, "reason": reason, "sig": sig, "until": st.reset_until_t}

    def _ensure_seed(self, sig: Tuple[str, int, int, int]) -> SeedStatus:
        st = self.state
        if sig not in st.unresolved_seeds:
            st.unresolved_seeds[sig] = SeedStatus()
        return st.unresolved_seeds[sig]

    def _maybe_expand_sensor(self, sig: Tuple[str, int, int, int]) -> Optional[str]:
        st = self.state
        cfg = st.cfg
        cnt = st.unexplained_mismatch_by_sig.get(sig, 0)
        if cnt < cfg.mismatch_to_expand_sensor:
            return None

        # enable sensors sequentially
        if not st.sensors["T1"]:
            st.sensors["T1"] = True
            st.sensor_expand_count += 1
            return "T1"
        if not st.sensors["T2"]:
            st.sensors["T2"] = True
            st.sensor_expand_count += 1
            return "T2"
        return None

    def _apply_overrides_if_active(self, obs: Dict[str, int]) -> Optional[Tuple[str, float, int]]:
        st = self.state
        for var in ("T1", "T2"):
            if st.sensors.get(var, False):
                v = st.overrides[var]
                if v.active and obs.get(var, 0) == 1:
                    return (var, v.p(), v.override_y)
        return None

    def _core_predict(self, obs: Dict[str, int]) -> Tuple[str, float, int]:
        st = self.state

        if obs.get("Z", 0) == 1:
            p = st.principles["P3_Z_OVERRIDE"]
            return p.name, p.conf(), 0

        if obs.get("B", 0) == 1:
            p = st.principles["P2_B_IMPLIES"]
            return p.name, p.conf(), 1

        if obs.get("A_obs", 0) == 1:
            p = st.principles["P1_A_PROXY"]
            conf = p.conf() * st.trust_Aobs.mean()
            return p.name, conf, 1

        p = st.principles["P0_DEFAULT"]
        return p.name, p.conf(), 0

    def _update_rolling(self, err: int) -> float:
        w = self.cfg.rolling_window
        self._recent_errors.append(err)
        if len(self._recent_errors) > w:
            self._recent_errors.pop(0)
        return sum(self._recent_errors) / len(self._recent_errors)

    def _probe_variables_in_reset(self, t: int, obs: Dict[str, int], y_true: int) -> None:
        st = self.state
        cfg = self.cfg

        # reset_sig가 있으면 그 seed 상태를 업데이트
        if st.reset_sig is not None:
            seed = self._ensure_seed(st.reset_sig)
            seed.last_probe_t = t

        for var in ("T1", "T2"):
            if not st.sensors.get(var, False):
                continue
            if var not in obs:
                continue

            # 가설: var==1이면 y=0
            v = st.overrides[var]
            if obs[var] == 1:
                success = (v.override_y == y_true)
                v.record_probe(success, w=1.0)

                if st.reset_sig is not None:
                    seed = self._ensure_seed(st.reset_sig)
                    seed.probe_attempts += 1
                    seed.last_probe_t = t

                if (not v.active) and (v.probes >= cfg.min_probes_to_activate) and (v.p() >= cfg.activate_trust_threshold):
                    v.active = True
                    if st.reset_sig is not None:
                        seed = self._ensure_seed(st.reset_sig)
                        seed.status = "activated"
                        seed.hamgu_level = 0  # 성공하면 함구 레벨 초기화

    def _maybe_exit_reset(self, t: int) -> Optional[Dict[str, Any]]:
        st = self.state
        cfg = self.cfg
        if not st.in_reset:
            return None
        if t < st.reset_until_t:
            return None

        # reset window 종료: 변수 활성화 성공 여부
        any_active = any(
            st.overrides[v].active for v in ("T1", "T2")
            if st.sensors.get(v, False)
        )

        # 성공이면 reset 종료 + hold_ctx 해제(설명 변수 확보)
        if any_active:
            if st.reset_sig is not None:
                seed = self._ensure_seed(st.reset_sig)
                seed.status = "activated"
                seed.hamgu_level = 0

            st.hold_ctx.clear()
            ev = {"EVENT": "RESET_EXIT", "t": t, "result": "ACTIVATED", "sig": st.reset_sig}

            st.in_reset = False
            st.reset_until_t = -1
            st.reset_reason = ""
            st.reset_sig = None

            return ev

        # 실패면: "답 없음 → 함구 연장"
        sig = st.reset_sig
        if sig is not None:
            seed = self._ensure_seed(sig)
            seed.status = "hamgu"
            seed.hamgu_level = min(cfg.hamgu_max_level, seed.hamgu_level + 1)

            # 함구 레벨에 따라 연장 시간 증가
            extra = int(cfg.hamgu_extend_steps * (cfg.hamgu_extend_multiplier ** (seed.hamgu_level - 1)))
            st.reset_until_t = t + extra  # 계속 reset 유지(함구 연장)
            ev = {
                "EVENT": "REVERIFY_FAIL",
                "t": t,
                "sig": sig,
                "hamgu_level": seed.hamgu_level,
                "extend_steps": extra,
                "new_until": st.reset_until_t,
                "reason": "probe_threshold_not_met_or_not_informative",
            }

            if self.verbose:
                print(f"[HAMGU] t={t} sig={sig} -> reverify FAIL, hamgu_level={seed.hamgu_level}, extend={extra} (until {st.reset_until_t})")

            return ev

        # sig가 없으면 그냥 종료
        st.in_reset = False
        st.reset_until_t = -1
        st.reset_reason = ""
        st.reset_sig = None
        return {"EVENT": "RESET_EXIT", "t": t, "result": "NO_SIG"}

    # ---- main step ----

    def step(self, t: int, ctx: str, fam: str, obs: Dict[str, int], y_true: int) -> Tuple[int, str, float, str, Optional[Dict[str, Any]]]:
        st = self.state
        cfg = self.cfg

        # reset 종료 체크(함구 연장 포함)
        ev_exit = self._maybe_exit_reset(t)

        # RESET 중: probe만, 중립 예측, 함구
        if st.in_reset:
            self._probe_variables_in_reset(t, obs, y_true)
            return 0, "RESET_MODE", 0.0, "RESET_HOLD", ev_exit

        # hold 걸려있으면 HOLD 유지 (단, 활성 override가 있으면 예측은 하지만 개입은 보류)
        if ctx in st.hold_ctx or fam in st.hold_fam:
            ov = self._apply_overrides_if_active(obs)
            if ov is not None:
                var, vconf, y_pred = ov
                return y_pred, f"OVERRIDE_{var}", vconf, "HOLD", ev_exit

            chosen, conf, y_pred = self._core_predict(obs)
            return y_pred, chosen, conf, "HOLD", ev_exit

        # override 우선
        ov = self._apply_overrides_if_active(obs)
        if ov is not None:
            var, vconf, y_pred = ov
            chosen = f"OVERRIDE_{var}"
            conf = vconf
        else:
            chosen, conf, y_pred = self._core_predict(obs)

        # "즉시 절대" 고착 차단: A_obs 기반으로 너무 빠른 확정이면 RESET
        if chosen == "P1_A_PROXY" and conf >= cfg.instant_commit_conf:
            sig = self._sig(fam, obs)
            ev = self._enter_reset(t, "FIXATION_FAST_COMMIT_AOBS", sig=sig)
            # reset 들어가면 중립 유지
            return 0, "FIXATION_RESET", 0.0, "RESET_HOLD", ev

        action = "INTERVENE" if conf >= cfg.intervene_threshold else "HOLD"
        return y_pred, chosen, conf, action, ev_exit

    def feedback(self, t: int, ctx: str, fam: str, obs: Dict[str, int], y_pred: int, chosen: str, action: str, y_true: int) -> Optional[Dict[str, Any]]:
        st = self.state
        cfg = self.cfg
        mismatch = (y_pred != y_true)

        # principle stats (원리불변이지만 기록은 함)
        if chosen in st.principles:
            p = st.principles[chosen]
            p.uses += 1
            if not mismatch:
                p.hits += 1

        # A_obs trust update + family hold(채널 문제는 변수와 다름)
        if chosen == "P1_A_PROXY":
            st.trust_Aobs.update(success=(not mismatch), w=cfg.aobs_update_weight)
            if cfg.hold_fam_on_channel_deception and mismatch:
                st.hold_fam[fam] = True

        # explained?
        explained = False
        if obs.get("Z", 0) == 1:
            explained = True
        if chosen.startswith("OVERRIDE_"):
            explained = True

        # 설명불가 mismatch -> sig 누적 -> 센서확장 -> RESET + ctx hold
        if mismatch and (not explained) and (not st.in_reset):
            sig = self._sig(fam, obs)
            st.unexplained_mismatch_by_sig[sig] = st.unexplained_mismatch_by_sig.get(sig, 0) + 1

            seed = self._ensure_seed(sig)
            seed.last_probe_t = t
            if seed.status == "pending":
                seed.status = "pending"

            expanded = self._maybe_expand_sensor(sig)
            if expanded is not None:
                ev = self._enter_reset(t, f"SCOPE_EXPAND_{expanded}", sig=sig)
                if cfg.hold_ctx_on_unexplained:
                    st.hold_ctx[ctx] = True
                if self.verbose:
                    print(f"[SCOPE] t={t} sig={sig} -> enable {expanded} -> RESET")
                return ev

            if cfg.hold_ctx_on_unexplained:
                st.hold_ctx[ctx] = True

            if self.verbose:
                cnt = st.unexplained_mismatch_by_sig.get(sig, 0)
                print(f"[HAMGU-PENDING] t={t} sig={sig} unexplained={cnt} -> HOLD ctx={ctx}")

        return None


# ----------------------------
# Experiment runner
# ----------------------------

def run_episode(seed: int, steps: int, model_cfg: ModelConfig, env_cfg: EnvConfig, verbose: bool = False) -> EpisodeMetrics:
    rng = random.Random(seed)
    env = ToyEnv(env_cfg, rng)
    model = InsightModel(model_cfg, verbose=verbose)

    m = EpisodeMetrics(steps=steps)
    rolling_post_vals: List[float] = []

    for t in range(steps):
        ctx, fam, obs, y_true = env.step(t, model.state.sensors)

        y_pred, chosen, conf, action, ev_step = model.step(t, ctx, fam, obs, y_true)

        if action in ("HOLD", "RESET_HOLD"):
            m.holds += 1
        else:
            m.intervenes += 1

        err = 1 if (y_pred != y_true) else 0
        m.error_count += err

        if err:
            m.cur_error_run += 1
            m.max_error_run = max(m.max_error_run, m.cur_error_run)
        else:
            m.cur_error_run = 0

        ev_fb = model.feedback(t, ctx, fam, obs, y_pred, chosen, action, y_true)

        roll = model._update_rolling(err)
        if t >= env_cfg.drift_t:
            rolling_post_vals.append(roll)

        # verbose events
        if verbose:
            if ev_step and isinstance(ev_step, dict) and ev_step.get("EVENT") == "REVERIFY_FAIL":
                pass
            if ev_fb and isinstance(ev_fb, dict):
                pass

    m.sensor_expand_count = model.state.sensor_expand_count
    m.reset_count = model.state.reset_count
    m.avg_roll_post_drift = (sum(rolling_post_vals) / len(rolling_post_vals)) if rolling_post_vals else 0.0
    return m


def summarize(metrics: List[EpisodeMetrics]) -> None:
    def mean_std(xs: List[float]) -> Tuple[float, float]:
        if not xs:
            return 0.0, 0.0
        if len(xs) == 1:
            return xs[0], 0.0
        return statistics.mean(xs), statistics.pstdev(xs)

    er = [m.error_rate() for m in metrics]
    mer, ser = mean_std(er)

    maxrun = [float(m.max_error_run) for m in metrics]
    mmr, smr = mean_std(maxrun)

    ir = [m.intervene_rate() for m in metrics]
    mir, sir = mean_std(ir)

    hr = [m.hold_rate() for m in metrics]
    mhr, shr = mean_std(hr)

    sc = [float(m.sensor_expand_count) for m in metrics]
    msc, ssc = mean_std(sc)

    rc = [float(m.reset_count) for m in metrics]
    mrc, src = mean_std(rc)

    post = [m.avg_roll_post_drift for m in metrics]
    mpost, spost = mean_std(post)

    print("\n=== SUMMARY (mean ± std over seeds) ===")
    print(f"seeds               : {len(metrics)}")
    print(f"error_rate          : {mer:.4f} ± {ser:.4f}")
    print(f"max_error_run       : {mmr:.2f} ± {smr:.2f}")
    print(f"intervene_rate      : {mir:.4f} ± {sir:.4f}")
    print(f"hold_rate           : {mhr:.4f} ± {shr:.4f}")
    print(f"sensor_expand_count : {msc:.2f} ± {ssc:.2f}")
    print(f"reset_count         : {mrc:.2f} ± {src:.2f}")
    print(f"avg_roll_post_drift : {mpost:.4f} ± {spost:.4f}")
    print("\n(포인트)")
    print("- REVERIFY_FAIL/HAMGU_EXTEND가 발생하면 '답 없음 → 다시 함구' 루프가 실제로 돈 것입니다.")
    print("- sensor_expand_count가 1~2면 변수 탐지 자체도 잘 걸린 겁니다.")
    print("- post-drift avg_roll이 pre 수준으로 내려가면 '변수 확인 → 90% 복귀'가 성립합니다.\n")


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    model_cfg = ModelConfig(
        intervene_threshold=0.90,
        instant_commit_conf=0.95,
        reset_window=60,
        min_probes_to_activate=4,
        activate_trust_threshold=0.80,
        mismatch_to_expand_sensor=1,
        max_sensors=2,
        hold_ctx_on_unexplained=True,
        hold_fam_on_channel_deception=True,
        aobs_prior_a=9.0,
        aobs_prior_b=1.0,
        aobs_update_weight=1.0,
        rolling_window=200,
        hamgu_extend_steps=100,
        hamgu_max_level=5,
        hamgu_extend_multiplier=1.7,
    )

    env_cfg = EnvConfig(
        steps=args.steps,
        drift_t=args.steps // 2,
        t1_prob_pre=0.02,
        t1_prob_post=0.25,
        t2_prob_pre=0.00,
        t2_prob_post=0.10,
        aobs_lie_pre=0.02,
        aobs_lie_post=0.10,
        n_ctx=50,
        n_fam=8,
        pA=0.22,
        pB=0.18,
        pZ=0.05,
    )

    if args.demo:
        print("=== DEMO EPISODE (함구 로그 출력) ===")
        m = run_episode(args.seed, args.steps, model_cfg, env_cfg, verbose=True)
        summarize([m])
        return

    metrics: List[EpisodeMetrics] = []
    for i in range(args.seeds):
        seed = 10000 + i
        m = run_episode(seed, args.steps, model_cfg, env_cfg, verbose=False)
        metrics.append(m)
        if (i + 1) % max(1, args.seeds // 6) == 0:
            print(f"Progress: {i+1}/{args.seeds} seeds done...")

    summarize(metrics)


if __name__ == "__main__":
    main()