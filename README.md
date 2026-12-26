# lau-agent-thermodynamics

**The thermodynamics of computation** — Landauer's bound, Carnot engines for learning, Maxwell's demon, Szilard engines, fluctuation theorems, Jarzynski equality, thermodynamic length, and optimal learning schedules, all in pure Rust.

[![Rust](https://img.shields.io/badge/rust-2021-orange.svg)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

---

These are textbook formulas applied to a small model: an "agent" is a list of probabilities, a temperature and some energies. Protocols assume a metric that does not change along the path, so the straight line is the answer. Units are SI (joules, kelvin, J/K); belief entropy is in bits.

---

## Overview

Every computation costs energy. This crate makes that cost precise by applying the full machinery of thermodynamics to agent systems. From the fundamental Landauer bound (erasing one bit costs at least kT ln 2) through Carnot efficiency limits on learning, to the fluctuation theorems that allow transient second-law violations in small systems.

**Core thesis:** an agent's belief state is a thermodynamic system. Belief updates are computations. Computations dissipate heat. The laws of thermodynamics set inviolable bounds on what any agent can achieve with finite energy.

| Law | Agent Interpretation | Module |
|---|---|---|
| First | Energy in = computation + dissipation | `first_law` |
| Second | Entropy of beliefs never decreases without work | `second_law` |
| Third | As T → 0, agent converges to optimal policy | `third_law` |
| Landauer | Erasing 1 bit costs ≥ kT ln 2 | `landauer` |
| Carnot | Learning efficiency ≤ 1 − T_cold/T_hot | `carnot` |
| Maxwell's Demon | Measurement costs resolve the paradox | `maxwell_demon` |
| Szilard Engine | 1 bit of information = kT ln 2 of work | `szilard` |
| Fluctuation | P(σ)/P(−σ) = e^(στ) for small agents | `fluctuation` |
| Jarzynski | ⟨e^(−βW)⟩ = e^(−βΔF) — nonequilibrium equality | `jarzynski` |

---

## Quick Start

```toml
# Cargo.toml
[dependencies]
lau-agent-thermodynamics = "0.2"
nalgebra = "0.33"
```

```rust
use lau_agent_thermodynamics::*;

// --- Landauer's bound at room temperature ---
let cost = LandauerCost::new(300.0);
println!("Erasing 1 bit: {:.3e} J", cost.per_bit());
println!("Erasing 1 byte: {:.3e} J", cost.for_bits(8.0));

// --- Belief state entropy ---
let uniform = BeliefState::uniform(4);    // 4 equally likely states
let peaked = BeliefState::deterministic(4, 0); // certain about state 0
println!("Uniform entropy: {:.2} bits", uniform.shannon_entropy()); // 2.0
println!("Peaked entropy:  {:.2} bits", peaked.shannon_entropy());  // 0.0

// --- Work required to learn (reduce entropy) ---
let work = uniform.work_to_reduce_entropy(&peaked, 300.0);
println!("Work to learn: {:.3e} J", work);

// --- Carnot engine for learning ---
let engine = CarnotEngine::new(600.0, 300.0);
println!("Max learning efficiency: {:.1}%", engine.efficiency() * 100.0);

// --- Szilard engine: extract work from information ---
let mut sz = SzilardEngine::new(300.0);
let work = sz.extract_one_bit(); // kT ln 2 of extractable work
```

---

## Architecture

```text
┌──────────────────────────────────────────────────────────┐
│           Agent as Thermodynamic System                   │
│                                                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐     │
│  │ First Law    │  │ Second Law   │  │ Third Law    │     │
│  │ E_in = E_comp│  │ ΔS ≥ 0      │  │ S → 0 as     │     │
│  │   + E_diss   │  │  (no work)  │  │   T → 0      │     │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘     │
│         │                 │                 │             │
│  ┌──────▼─────────────────▼─────────────────▼──────┐     │
│  │           ThermodynamicState                      │     │
│  │  T, U, S, belief_bits, W, Q                      │     │
│  │  F = U − TS (free energy)                        │     │
│  └──────────────────┬───────────────────────────────┘     │
│                     │                                    │
│  ┌──────────────────▼──────────────────────────────┐     │
│  │  Fundamental Bounds                               │     │
│  │  ┌───────────┐ ┌───────────┐ ┌──────────────┐   │     │
│  │  │ Landauer   │ │ Szilard    │ │ Maxwell's     │   │     │
│  │  │ kT ln(2)   │ │ Engine     │ │ Demon         │   │     │
│  │  │ per bit    │ │ kT ln(2)   │ │ (measurement  │   │     │
│  │  └───────────┘ │ per bit    │ │  cost = erase) │   │     │
│  │                └───────────┘ └──────────────┘   │     │
│  └──────────────────┬──────────────────────────────┘     │
│                     │                                    │
│  ┌──────────────────▼──────────────────────────────┐     │
│  │  Optimization & Nonequilibrium                    │     │
│  │  ┌───────────┐ ┌───────────┐ ┌──────────────┐   │     │
│  │  │ Carnot     │ │ Optimal    │ │ Schedule      │   │     │
│  │  │ Engine     │ │ Protocol   │ │ (annealing)   │   │     │
│  │  │ (learning) │ │ (min diss) │ │               │   │     │
│  │  └───────────┘ └───────────┘ └──────────────┘   │     │
│  │  ┌───────────┐ ┌───────────┐ ┌──────────────┐   │     │
│  │  │ Thermo     │ │ Jarzynski  │ │ Fluctuation   │   │     │
│  │  │ Length     │ │ Equality   │ │ Theorem       │   │     │
│  │  │ (Fisher)   │ │ ⟨e^-βW⟩=...│ │ P(σ)/P(-σ)   │   │     │
│  │  └───────────┘ └───────────┘ └──────────────┘   │     │
│  └──────────────────────────────────────────────────┘     │
└──────────────────────────────────────────────────────────┘
```

---

## Modules in Detail

### Constants (`constants`)

Physical constants and the core `ThermodynamicState` type.

```rust
use lau_agent_thermodynamics::*;
use lau_agent_thermodynamics::{ThermodynamicState, BOLTZMANN};
assert_eq!(BOLTZMANN, 1.380649e-23); // J/K, exact since 2019
let state = ThermodynamicState::new(300.0); // kelvin
state.free_energy();   // F = U - TS, joules
state.landauer_cost(); // k T ln 2 x belief_bits, joules
state.efficiency();    // (W - landauer) / W, or 0 with no work
```

### First Law (`first_law`)

Energy conservation for agent computations: E_input = E_computation + E_dissipation.

```rust
use lau_agent_thermodynamics::*;
let budget = EnergyBudget::new(1e-20, 0.5e-20); // joules in, joules used
assert!(budget.verify_conservation());
assert_eq!(budget.computation_fraction(), 0.5);
EnergyBudget::minimum_energy(8.0, 300.0); // Landauer floor for 8 bits

let mut accounting = FirstLawAccounting::new();
accounting.record(budget);
assert!(accounting.verify_global_conservation());
accounting.overall_efficiency();
```

### Second Law (`second_law`)

Entropy of agent beliefs never decreases without external work.

```rust
use lau_agent_thermodynamics::*;
let uniform = BeliefState::uniform(4);
let peaked = BeliefState::deterministic(4, 0);
assert_eq!(uniform.shannon_entropy(), 2.0); // bits
uniform.thermodynamic_entropy(300.0); // J/K
peaked.kl_divergence(&uniform);       // nats
let posterior = uniform.bayesian_update(&[0.7, 0.1, 0.1, 0.1]);

let work = uniform.work_to_reduce_entropy(&peaked, 300.0); // 2 bits x k T ln 2
let mut tracker = EntropyTracker::new(uniform, 300.0);
tracker.update(peaked, work);
assert!(tracker.check_second_law(1));
tracker.total_entropy_change(); // bits
```

### Third Law (`third_law`)

As temperature approaches absolute zero, the agent converges to its ground state (optimal policy) with zero entropy.

```rust
use lau_agent_thermodynamics::*;
let ground = GroundState::new(0, 4, 1e-20); // state, states, gap in joules
assert!(ground.residual_entropy(1.0) < ground.residual_entropy(1000.0)); // J/K

let agent = CooledAgent::new(ground.clone(), 300.0);
agent.belief();  // Boltzmann distribution
agent.entropy(); // J/K, so pick tolerances near 1e-23

let schedule = CoolingSchedule {
    t_start: 1000.0,
    t_end: 0.1,
    n_steps: 100,
    schedule_type: CoolingType::Exponential,
};
assert_eq!(schedule.all_temperatures().len(), 101);
assert!(schedule.verify_third_law(&ground, 1e-30));
```

### Landauer's Principle (`landauer`)

The fundamental lower bound on computation: erasing one bit of information requires at least kT ln 2 of energy dissipated as heat.

```rust
use lau_agent_thermodynamics::*;
let cost = LandauerCost::new(300.0);
cost.per_bit();               // about 2.87e-21 J
cost.for_bits(8.0);
cost.bits_from_energy(1e-20);

let record = ErasureRecord::new(1.0, cost.per_bit() * 2.0, 300.0);
assert!(record.satisfies_bound());
assert!((record.efficiency() - 0.5).abs() < 1e-12);
LandauerCost::temperature_from_cost(cost.per_bit(), 1.0); // about 300 K
```

### Carnot Engine (`carnot`)

Maximum efficiency for converting energy into learning (analogous to converting heat into work).

```rust
use lau_agent_thermodynamics::*;
let engine = CarnotEngine::new(600.0, 300.0); // kelvin, hot then cold
assert_eq!(engine.efficiency(), 0.5);
engine.max_work(100.0);      // 50 J from 100 J of heat
engine.heat_rejected(100.0); // 50 J
engine.work_for_pump(100.0); // work to lift 100 J out of the cold side
engine.cop();                // refrigerator: T_c / (T_h - T_c)

let learner = LearningEngine::new(600.0, 300.0, 4);
learner.max_info_gain(); // bits, in the one-gap model documented on the method
learner.cost_per_bit();  // joules of hot-side heat
learner.optimal_learning_rate(1e-18, 10.0); // in [0, 1]
```

### Maxwell's Demon (`maxwell_demon`)

Resolution of the Maxwell's demon paradox: erasing the demon's memory costs at least what sorting gained.

```rust
use lau_agent_thermodynamics::*;
let mut demon = MaxwellDemon::new(300.0);
demon.sort_n(8);      // entropy removed, as k T ln 2 per bit, joules
demon.erase_memory(); // the erasure cost, joules
assert!(demon.verify_second_law());

let report = DemonCycleReport::run(300.0, 8);
assert!(report.second_law_ok); // nothing gained after erasure
```

### Szilard Engine (`szilard`)

The Szilard engine extracts kT ln 2 of work from 1 bit of information. With memory reset, net work is zero.

```rust
use lau_agent_thermodynamics::*;
let mut engine = SzilardEngine::new(300.0);
engine.extract_one_bit();     // k T ln 2
engine.extract_bits(5.0);
assert_eq!(engine.net_work(), 0.0); // reset costs what was extracted

let cycle = SzilardCycle::execute(300.0);
assert!(cycle.verify_second_law());

let fuel = InformationFuel::new(300.0);
fuel.fuel_value(8.0);
fuel.bits_for_work(1e-20);
```

### Thermodynamic Length (`thermodynamic_length`)

The Fisher information metric defines a Riemannian manifold over belief distributions. Thermodynamic length bounds the dissipation of a path between two beliefs: at least L²/τ.

```rust
use lau_agent_thermodynamics::*;
use nalgebra::DVector;
let fisher = FisherInformation::categorical(&[0.25, 0.25, 0.25, 0.25]);
fisher.inverse(); // 3 x 3; all NaN if singular
let start = DVector::from_vec(vec![0.25, 0.25, 0.25]);
let end = DVector::from_vec(vec![0.4, 0.2, 0.2]);
let path = ThermodynamicPath::linear(&start, &end, 100);
path.thermodynamic_length(&fisher); // length in the metric fixed at one point
path.dissipation(&fisher, 1.0);     // integral of v^T G v dt
GeodesicDistance::categorical(&[0.5, 0.5], &[0.9, 0.1]).distance; // 2 arccos(sum sqrt(pq))
```

### Optimal Protocol (`optimal_protocol`)

Control protocols for agent learning: a straight line, with time shared by Fisher length. With a fixed metric that means equal steps.

```rust
use lau_agent_thermodynamics::*;
use nalgebra::DVector;
let fisher = FisherInformation::gaussian(2, 1.0);
let builder = OptimalProtocolBuilder::new(fisher, 1.0, 50);
let protocol = builder.build(&DVector::zeros(2), &DVector::from_element(2, 1.0));
assert_eq!(protocol.n_steps(), 50);
```

### Jarzynski Equality (`jarzynski`)

The remarkable nonequilibrium equality: ⟨e^(−βW)⟩ = e^(−βΔF). Allows computing equilibrium free energy differences from nonequilibrium work measurements.

```rust
use lau_agent_thermodynamics::*;
let mut estimator = JarzynskiEstimator::new(300.0);
estimator.add_works(&[4.0e-21, 5.0e-21, 6.0e-21]); // joules
estimator.free_energy_estimate(); // -kT ln <exp(-W/kT)>
estimator.mean_work();
estimator.cumulant_estimate();    // Gaussian-work approximation
```

### Fluctuation Theorem (`fluctuation`)

For small agents, entropy can temporarily decrease — but exponentially rarely. P(σ)/P(−σ) = e^(στ).

```rust
use lau_agent_thermodynamics::*;
let ft = FluctuationTheorem::new(1.0, 300.0);
ft.probability_ratio(1.0); // e, with sigma in units of k_B per second
ft.probability_of_decrease(-1e-22); // exp(dS / k_B) for a total dS in J/K

let mut agent = AgentFluctuation::new(1.0, 300.0);
agent.record(1e-22);
agent.record(-0.5e-23);
agent.negative_fraction();
agent.verify_integral_theorem(); // mean of exp(-dS / k_B)
```

### Learning Schedule (`schedule`)

Optimal annealing schedules for agent learning, respecting energy budgets and thermodynamic constraints.

```rust
use lau_agent_thermodynamics::*;
let config = ScheduleConfig {
    t_start: 600.0,
    t_end: 100.0,
    total_time: 1.0,
    n_steps: 100,
    n_states: 8,
    energy_budget: 1e-17,
};
let schedule = LearningSchedule::design(config.clone());
assert_eq!(schedule.temperatures.len(), 101);
assert!(schedule.within_budget());
schedule.efficiency();
let advice = ScheduleRecommendation::recommend(config);
advice.suggestions;
```

---

## Testing

```bash
cargo test
```

---

## Mathematical Background

### Landauer's Principle

Erasing one bit of information requires dissipating at least:

> E_min = k_B T ln(2) ≈ 2.87 × 10⁻²¹ J at room temperature

This is not a technological limitation — it's a fundamental physical law.

### Carnot Efficiency for Learning

A learning agent is modeled as a heat engine between a "hot" reservoir (prior, high entropy) and a "cold" reservoir (posterior, low entropy):

> η_Carnot = 1 − T_cold / T_hot

Within this model, work is at most that fraction of the heat drawn.

### Jarzynski Equality

For a system driven from equilibrium through a protocol:

> ⟨e^(−βW)⟩ = e^(−βΔF)

This remarkable identity holds for **arbitrary** nonequilibrium processes. It allows computing equilibrium free energy differences from ensembles of nonequilibrium work measurements.

### Fluctuation Theorem

For small systems over short times:

> P(σ) / P(−σ) = e^(στ)

where σ is the entropy production rate and τ is the observation time. This allows transient second-law violations, but they become exponentially rare as τ increases.

### Thermodynamic Length

The Fisher information metric G defines a Riemannian structure on the space of probability distributions. The thermodynamic length between distributions p and q is:

> L(p, q) = min_path ∫ √(dθ^T G(θ) dθ)

Dissipation over a time τ is at least L²/τ, reached at constant speed in the metric.

---

## Dependencies

| Crate | Purpose |
|---|---|
| `nalgebra` | Linear algebra (vectors, matrices) with serde support |
| `serde` / `serde_json` | Serialization of all state types |
| `approx` (dev) | Floating-point assertions in tests |

---

## Version history

See CHANGELOG.md and crates.io.

## License

MIT
