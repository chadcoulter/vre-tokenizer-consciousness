//! VRE gematria tokenizer and consciousness register, with source included in this repository.
//! Use `tokenizer::VREGematriaInterface` for encoding and
//! `consciousness::ConsciousnessRegister` for graph operations.
//! `consciousness::ConsciousQminskyInterface` composes both modules with Q-Minsky.

pub mod tokenizer {
    pub use photonic_vre::*;
}

pub mod consciousness {
    pub use photonic_qminsky::consciousness::*;
}
