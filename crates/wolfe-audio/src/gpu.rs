//! Checks made before burn touches the GPU.

use anyhow::{Result, ensure};
use cubecl_environment::config::RuntimeConfig;
use cubecl_runtime::config::{CubeClRuntimeConfig, cache::CacheConfig};

/// Make sure there is a real GPU, and set burn up to use it.
pub(crate) fn prepare() -> Result<()> {
    ensure!(crate::speech::catch(has_gpu)?, "no Vulkan GPU found");
    // By default compiled kernels are cached in the `target` directory of whatever Cargo project
    // the user happens to be in. Use their cache directory instead.
    let mut config = CubeClRuntimeConfig::default();
    config.environment.path = CacheConfig::Global;
    if !CacheConfig::Global.root().exists() {
        eprintln!(
            "speech recognition: preparing the GPU, which takes a few minutes the first time \
             (kept in {})",
            CacheConfig::Global.root().display()
        );
    }
    CubeClRuntimeConfig::try_set(config.override_from_env());
    Ok(())
}

/// burn keeps the memory of dropped tensors for later use. Return it to the driver.
pub(crate) fn release_memory() {
    let released = crate::speech::catch(|| {
        let device = burn::tensor::Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
        device.memory_cleanup();
        device.sync()
    });
    if let Err(e) | Ok(Err(e)) = released.map(|r| r.map_err(anyhow::Error::from)) {
        eprintln!("speech recognition: could not free GPU memory: {e:#}");
    }
}

/// A software renderer (llvmpipe) also shows up as a Vulkan device, but is much slower than burn's
/// own CPU backend.
fn has_gpu() -> bool {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
        .iter()
        .any(|adapter| {
            matches!(
                adapter.get_info().device_type,
                wgpu::DeviceType::DiscreteGpu
                    | wgpu::DeviceType::IntegratedGpu
                    | wgpu::DeviceType::VirtualGpu
            )
        })
}

/// Listing adapters never actually waits on native platforms.
fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
        std::thread::yield_now();
    }
}
