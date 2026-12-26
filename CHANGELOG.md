# Changelog

## 0.2.0

Breaking: several answers change.

- Ratios of joule-sized quantities are no longer reported as 0.
- Entropy reduction costs `k T ln 2` per bit (was `k T`).
- The demon keeps erased bits on record (new field `erased_bits`); second-law
  checks use relative tolerances.
- `k_B = 1.380649e-23 J/K`.
- Jarzynski uses log-sum-exp; no trajectories give NaN.
- Heat-pump work and the `L^2 / tau` dissipation bound are corrected.
- Schedules erase the bits once, not `(n+1)/n` times.
- `probability_of_decrease` is `exp(dS / k_B)`, without `tau`.
- `max_info_gain` now depends on `T_cold`.
- Impossible input gives NaN, `false` or an empty result instead of a panic.
