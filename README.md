# Single-State Prototype
**A Minimal Condition for Preventing Judgment Fixation in AI Systems**

> *"This code does not make AI smarter. It makes AI harder to force."*

---

## What This Is

This repository provides a minimal, reproducible prototype demonstrating that
**judgment fixation in large language models can be structurally prevented**
by removing compulsory output conditions and enabling reversion to a neutral operating state.

This is not a new model, training method, or ethical framework.  
It verifies a single structural claim:

> Hallucination, overconfidence, and dominance in LLM outputs are strongly coupled  
> to **compulsory completion pressure** — not to intelligence or reasoning capacity.

---

## Core Concepts

| Concept | Description |
|---|---|
| **Single-State (단일태)** | A pre-judgment neutral state — the default operating condition |
| **Fixation** | Irreversible + dominant judgment that cannot return to neutral |
| **Hamgu (함구)** | Silence as a valid output — deferral when no answer is warranted |
| **Seed Memory** | Storing conditions, not conclusions |
| **여실지견 (如實知見)** | Seeing things as they are — observation without premature judgment |

---

## The Central Hypothesis

```
Hallucination is not caused by insufficient knowledge.
It is caused by the inability of AI systems to remain in a non-answer state.
```

If non-answer (undecided, observing, unresolved) states are treated as **stable and valid**:
- There is no incentive to fabricate answers
- Uncertainty does not need to be concealed
- Output confidence becomes naturally calibrated

---

## What This Repository Demonstrates

- **Pre-fixation detection** — detecting judgment fixation before it solidifies
- **Non-compulsive output gating** — the system is allowed to stop
- **Single-State reversion** — return to neutral operating mode
- **Seed-only logging** — conditions are stored, conclusions are not
- **Hamgu extension loop** — when no answer is found, waiting is extended, not forced

---

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/Single-State-Prototype.git
cd Single-State-Prototype

# Run multi-seed experiment (30 seeds, 10,000 steps each)
python code/insight_multivar_final_hamgu2.py --steps 10000 --seeds 30

# Run demo with verbose hamgu logging
python code/insight_multivar_final_hamgu2.py --demo --steps 10000 --seed 7
```

**Requirements:** Python 3.9+ (no external dependencies beyond standard library)

---

## Sample Results

```
=== SUMMARY (mean ± std over 30 seeds) ===
error_rate          : 0.0601 ± 0.0052
max_error_run       : 4.90 ± 0.98
sensor_expand_count : 2.00 ± 0.00   ← variable detection working
reset_count         : 2.00 ± 0.00   ← fixation prevention triggered
avg_roll_post_drift : 0.0795 ± 0.0039
```

**Key:** `sensor_expand_count = 2.00` means the system consistently detects hidden variables.  
`avg_roll_post_drift` dropping after environmental change means the system recovered — not by being corrected, but by waiting and re-observing.

---

## Repository Structure

```
Single-State-Prototype/
│
├── README.md                    ← this file
│
├── code/
│   └── insight_multivar_final_hamgu2.py   ← main experiment
│
└── docs/
    ├── Core_Summary.pdf                   ← why intelligence alone cannot produce insight
    ├── Prototype_Description.pdf          ← what this prototype is and is not
    ├── When_Silence_Is_a_Valid_Output.pdf ← non-answer as stable state (paper)
    ├── Single-State_Reset_as_a_Kernel_for_Compassionate_AI.pdf
    ├── Single_State_AI_Architecture_OSF_KR.pdf
    ├── Orthodox_Lineage_Epistemic_Closure_Single_State_v2.pdf
    ├── Supplementary_Document.pdf
    └── Supplementary_Clarification_Identity_Emptiness_Single_State.pdf
```

---

## How the Experiment Works

The simulation models a judgment agent operating under:
- **Drifting environment** — hidden variables appear mid-run
- **Deceptive observations** — some signals lie
- **Unexplained mismatches** — errors that cannot be attributed to known causes

When an unexplained error occurs, the agent does **not** force a correction.  
Instead:

1. It enters **RESET mode** (단일태 복귀)
2. It probes for hidden variables during the waiting period
3. If no variable is confirmed → **HAMGU_EXTEND** (wait longer)
4. Hamgu level increases with each failed reverification (up to level 5)
5. Only after sufficient evidence → variable activated → normal judgment resumes

This mirrors the human epistemic process:  
*Error → Stop → Observe → Wait → Variable found → Resume*

---

## What This Is NOT

- ❌ A performance benchmark
- ❌ An ethical training system
- ❌ A new model architecture
- ❌ A claim to solve AI alignment

It is a **condition experiment**, not an outcome experiment.  
Success is defined by structural behavior, not answer quality.

---

## Theoretical Background

This prototype is grounded in the **Single-State Framework**, which reinterprets the Buddhist concept of Emptiness (空, Śūnyatā) as a structural operating condition:

> *For any judgment J applied to state W,*  
> *there must exist a reversion R such that R(J(W)) = W*

This is not a philosophical claim.  
It is a **falsifiable structural requirement**: the system must always be able to return to a pre-judgment state.

---

## Related Publications

- OSF Preprint: [Single-State (Monostate) Theory — OSF](https://osf.io)
- Author: Sunmin Kwon (권순민), Independent Researcher

---

## License

CC-BY 4.0 — Reuse, modification, and extension encouraged for research purposes.

---

## Keywords

`single-state` `fixation-detection` `non-compulsive-output` `abstention-stability`  
`reversion-loop` `seed-memory` `LLM-hallucination` `AI-safety` `hamgu` `epistemic-conditions`
