//! Error types for photonic-qminsky

use thiserror::Error;
use photonic_vre::VreError;

#[derive(Error, Debug)]
pub enum QminskyError {
    #[error("Photonic compute error: {0}")]
    Photonic(#[from] std::io::Error),

    #[error("VRE error: {0}")]
    Vre(#[from] VreError),

    #[error("Q-Minsky register error: {0}")]
    QminskyRegister(String),

    #[error("Bridge error: {0}")]
    Bridge(String),

    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    #[error("Experiment failed: {0}")]
    ExperimentFailed(String),

    #[error("Serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, QminskyError>;