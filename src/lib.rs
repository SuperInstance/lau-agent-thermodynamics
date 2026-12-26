//! # lau-agent-thermodynamics
//!
//! Full thermodynamic treatment of agent systems. Covers the three laws of
//! thermodynamics applied to computation, Landauer's bound, Carnot efficiency
//! for learning, Maxwell's demon resolution, Szilard engine, thermodynamic
//! length, optimal protocols, Jarzynski equality, and the fluctuation theorem.

pub mod carnot;
pub mod constants;
pub mod first_law;
pub mod fluctuation;
pub mod jarzynski;
pub mod landauer;
pub mod maxwell_demon;
pub mod optimal_protocol;
pub mod schedule;
pub mod second_law;
pub mod szilard;
pub mod thermodynamic_length;
pub mod third_law;

pub use carnot::*;
pub use constants::*;
pub use first_law::*;
pub use fluctuation::*;
pub use jarzynski::*;
pub use landauer::*;
pub use maxwell_demon::*;
pub use optimal_protocol::*;
pub use schedule::*;
pub use second_law::*;
pub use szilard::*;
pub use thermodynamic_length::*;
pub use third_law::*;

#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctests;
