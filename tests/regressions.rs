use lau_agent_thermodynamics::*;
use nalgebra::DVector;

/// Small fixed-seed generator: uniform in (0, 1).
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}
fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs())
}
const KT: f64 = 1.380649e-23 * 300.0;

#[test]
fn joule_scale_ratios_are_not_zero() {
    let mut sz = SzilardEngine::new(300.0);
    sz.extract_one_bit();
    assert!(near(sz.efficiency(), 1.0));
    let mut a = FirstLawAccounting::new();
    a.record(EnergyBudget::new(1e-18, 5e-19));
    assert!(near(a.overall_efficiency(), 0.5));
    assert!(!EnergyBudget::new(1e-20, 2e-20).verify_conservation());
}

#[test]
fn one_bit_costs_kt_ln2() {
    let u = BeliefState::uniform(2);
    let d = BeliefState::deterministic(2, 0);
    assert!(near(u.work_to_reduce_entropy(&d, 300.0), KT * 2.0f64.ln()));
    let mut demon = MaxwellDemon::new(300.0);
    demon.sort_n(3);
    demon.erase_memory();
    assert!(demon.net_entropy_change().abs() < 1e-30);
    assert!(demon.verify_second_law());
    demon.erased_bits = 0.0;
    assert!(!demon.verify_second_law());
}

#[test]
fn jarzynski_matches_direct_sum_and_survives_large_work() {
    let mut r = Rng(3);
    for _ in 0..100 {
        let w: Vec<f64> = (0..5).map(|_| r.f() * 4.0 * KT).collect();
        let mut e = JarzynskiEstimator::new(300.0);
        e.add_works(&w);
        let direct = -KT * (w.iter().map(|w| (-w / KT).exp()).sum::<f64>() / 5.0).ln();
        assert!(near(e.free_energy_estimate(), direct));
    }
    let mut e = JarzynskiEstimator::new(300.0);
    e.add_works(&[1e-17, 1e-17]);
    assert!(near(e.free_energy_estimate(), 1e-17));
}

#[test]
fn pump_work_and_minimum_dissipation() {
    // W = Q_c (T_h - T_c) / T_c = 100 * 100 / 300
    assert!(near(
        CarnotEngine::new(400.0, 300.0).work_for_pump(100.0),
        100.0 / 3.0
    ));
    assert!(CarnotEngine::new(300.0, 400.0).efficiency().is_nan());
    // No path through a constant metric beats L^2 / tau.
    let fisher = FisherInformation::gaussian(1, 1.0);
    let mut r = Rng(4);
    for _ in 0..50 {
        let mid = DVector::from_vec(vec![r.f() * 3.0 - 1.0]);
        let ends = [DVector::from_vec(vec![0.0]), DVector::from_vec(vec![1.0])];
        let path = ThermodynamicPath::new(vec![ends[0].clone(), mid, ends[1].clone()]);
        let l = path.thermodynamic_length(&fisher);
        assert!(path.dissipation(&fisher, 2.0) >= l * l / 2.0 * (1.0 - 1e-12));
    }
}

#[test]
fn schedule_erases_the_bits_once() {
    let config = |t0, t1, n| ScheduleConfig {
        t_start: t0,
        t_end: t1,
        total_time: 1.0,
        n_steps: n,
        n_states: 2,
        energy_budget: 1.0,
    };
    let flat = LearningSchedule::design(config(300.0, 300.0, 1));
    assert!(near(flat.total_cost, KT * 2.0f64.ln()));
    let cooling = LearningSchedule::design(config(400.0, 300.0, 100));
    assert!(cooling.efficiency() > 0.8 && cooling.efficiency() <= 1.0);
    assert!(!LearningSchedule::design(config(400.0, 300.0, 0)).within_budget());
}

#[test]
fn bad_input_does_not_panic() {
    assert!(BeliefState::deterministic(2, 5).shannon_entropy().is_nan());
    assert!(BeliefState::new(vec![-1.0, 2.0]).shannon_entropy().is_nan());
    FisherInformation::categorical(&[]);
    GroundState::new(9, 0, 1.0).residual_entropy(300.0);
    GroundState::new(0, usize::MAX, 1e-20).residual_entropy(300.0);
    CooledAgent::new(GroundState::new(9, 2, 1.0), 300.0).belief();
    assert!(GeodesicDistance::categorical(&[2.0], &[0.5, 0.5])
        .distance
        .is_nan());
    assert!(!AgentFluctuation::new(1.0, 300.0).is_satisfied(1.0));
}

#[test]
fn impossible_input_gives_no_learning_rate() {
    let good = LearningEngine::new(600.0, 300.0, 4);
    let reversed = LearningEngine::new(300.0, 600.0, 4);
    for rate in [
        reversed.optimal_learning_rate(1e-18, 10.0),
        good.optimal_learning_rate(f64::NAN, 10.0),
        good.optimal_learning_rate(1e-18, f64::NAN),
        good.optimal_learning_rate(-1e-18, 10.0),
    ] {
        assert!(rate.is_nan(), "{rate}");
    }
}
