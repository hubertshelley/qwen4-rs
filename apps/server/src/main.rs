//! Entry point for the qwen4-rs server.

mod telemetry;

use qwen4_rs_core::VERSION;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    telemetry::init()?;
    tracing::info!(version = VERSION, "server started");
    Ok(())
}
