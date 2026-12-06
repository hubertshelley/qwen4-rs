//! Entry point for the qwen4-rs server.

mod telemetry;

use qwen4_rs_core::VERSION;
use qwen4_rs_mlx_bridge::{RuntimeConfig, init_runtime};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    telemetry::init()?;
    let runtime = init_runtime(&RuntimeConfig::default())?;
    tracing::info!(
        version = VERSION,
        chip = %runtime.nax_report.hardware.chip_brand,
        nax_status = ?runtime.nax_report.status,
        "server started"
    );
    Ok(())
}
