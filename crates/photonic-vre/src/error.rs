use thiserror::Error;

/// VRE error types
#[derive(Error, Debug)]
pub enum VreError {
    #[error("MCP error: {0}")]
    McpError(String),

    #[error("Tokenization error: {0}")]
    TokenizeError(String),

    #[error("Semantic analysis error: {0}")]
    SemanticError(String),

    #[error("Cache key error: {0}")]
    CacheError(String),

    #[error("Q-Minsky parameter error: {0}")]
    QminskyError(String),

    #[error("Proactive tokenization error: {0}")]
    ProactiveError(String),

    #[error("JSON serialization error: {0}")]
    JsonError(#[from] serde_json::Error),

    #[error("MCP request error: {0}")]
    #[cfg(feature = "mcp")]
    ReqwestError(#[from] reqwest::Error),
}

/// Result type for VRE operations
pub type VreResult<T> = Result<T, VreError>;