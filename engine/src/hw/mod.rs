pub mod cpu;
pub mod gpu;
pub mod ram;

use crate::json::Json;

const IGPU_RAM_RESERVE_BYTES: u64 = 8u64 << 30;

#[derive(Clone)]
pub struct HwReport {
    pub cpu: cpu::CpuInfo,
    pub ram: ram::RamInfo,
    pub gpus: Vec<gpu::GpuInfo>,
    pub gpu_error: Option<String>,
}

impl HwReport {
    pub fn primary_gpu(&self) -> Option<&gpu::GpuInfo> {
        self.gpus.iter().find(|g| g.discrete).or_else(|| self.gpus.first())
    }

    pub fn compute_gpu(&self) -> Option<&gpu::GpuInfo> {
        let igpu = std::env::var("LMX_IGPU").ok();
        self.primary_gpu().filter(|g| {
            // A forced iGPU on a machine without the RAM to back it must not disagree with the
            // tuner, which calls anything under 2.5 GiB usable CPU-only.
            gpu_eligible(g, self.ram.total_bytes, igpu.as_deref()) && (g.discrete || self.gpu_budget_bytes(g) >= (5u64 << 29))
        })
    }

    /// Memory the GPU path may claim. A discrete card has its own pool; an integrated GPU
    /// shares system RAM with Windows and the CPU side of the model, so it is capped at half
    /// of what is left after the usual reserve instead of the whole shared heap.
    pub fn gpu_budget_bytes(&self, g: &gpu::GpuInfo) -> u64 {
        gpu_budget(g.usable_vram_bytes(), self.ram.total_bytes, g.integrated && !cfg!(target_os = "macos"))
    }

    pub fn to_json(&self) -> Json {
        Json::obj()
            .set("cpu", self.cpu.to_json())
            .set("ram", self.ram.to_json())
            .set("gpus", self.gpus.iter().map(|g| g.to_json(if g.integrated { Some(self.gpu_budget_bytes(g)) } else { None })).collect::<Vec<_>>())
            .set("primary_gpu", self.primary_gpu().map(|g| g.index))
            .set("gpu_error", self.gpu_error.clone())
    }
}

#[derive(Clone, Default)]
pub struct BenchReport {
    pub ram_read_gbs: f64,
    pub ram_read_gbs_1t: f64,
    pub ram_threads: usize,
    pub gpu: Option<gpu::GpuBench>,
    pub gpu_error: Option<String>,
}

impl BenchReport {
    pub fn to_json(&self) -> Json {
        Json::obj()
            .set(
                "ram",
                Json::obj()
                    .set("read_gbs", self.ram_read_gbs)
                    .set("read_gbs_1t", self.ram_read_gbs_1t)
                    .set("threads", self.ram_threads),
            )
            .set("gpu", self.gpu.as_ref().map(|g| g.to_json()))
            .set("gpu_error", self.gpu_error.clone())
    }
}

pub fn probe() -> HwReport {
    let cpu = cpu::probe();
    let ram = ram::probe();
    let (gpus, gpu_error) = match gpu::probe() {
        Ok(g) => (g, None),
        Err(e) => (Vec::new(), Some(e)),
    };
    HwReport { cpu, ram, gpus, gpu_error }
}

pub fn bench(hw: &HwReport, mut progress: impl FnMut(&str, f64)) -> BenchReport {
    let mut out = BenchReport::default();
    progress("ram", 0.05);
    let rb = ram::bench(hw.ram.avail_bytes, hw.cpu.topo.physical_cores);
    out.ram_read_gbs = rb.multi_thread_gbs;
    out.ram_read_gbs_1t = rb.single_thread_gbs;
    out.ram_threads = rb.threads;
    progress("gpu", 0.55);
    if let Some(g) = hw.primary_gpu() {
        let usable_mb = g.usable_vram_bytes() >> 20;
        let buf_mb = (usable_mb / 8).clamp(16, 256);
        match gpu::Vk::new().and_then(|vkc| {
            gpu::bench(&vkc, g.index, buf_mb)
        }) {
            Ok(b) => out.gpu = Some(b),
            Err(e) => out.gpu_error = Some(e),
        }
    } else {
        out.gpu_error = Some(hw.gpu_error.clone().unwrap_or_else(|| "no GPU found".into()));
    }
    progress("done", 1.0);
    out
}

fn gpu_budget(usable_vram_bytes: u64, ram_total_bytes: u64, integrated: bool) -> u64 {
    if !integrated {
        return usable_vram_bytes;
    }
    let headroom = ram_total_bytes.saturating_sub(IGPU_RAM_RESERVE_BYTES);
    usable_vram_bytes.min(headroom / 2)
}

fn gpu_eligible(g: &gpu::GpuInfo, ram_total_bytes: u64, igpu_env: Option<&str>) -> bool {
    if g.discrete || cfg!(target_os = "macos") {
        return true;
    }
    if !g.integrated {
        return false;
    }
    match igpu_env.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "false" | "off" | "no") => false,
        Some("1" | "true" | "on" | "yes") => true,
        _ => {
            let usable = g.usable_vram_bytes();
            let capable = g.int8_dot_accel || g.coop_matrix_usable();
            g.api_at_least(1, 3) && usable >= (4u64 << 30) && ram_total_bytes >= (15u64 << 30) && capable
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn igpu(usable_gib: u64, int8_dot: bool, coop: bool) -> gpu::GpuInfo {
        gpu::GpuInfo {
            vendor_id: 0x8086,
            integrated: true,
            api_version: "1.3.280".into(),
            vram_bytes: usable_gib * GIB,
            vram_budget_bytes: Some(usable_gib * GIB),
            int8_dot_accel: int8_dot,
            int8_packed_mixed_accel: coop,
            coop_matrix_ext: coop,
            ..Default::default()
        }
    }

    #[test]
    #[cfg(not(target_os = "macos"))]
    fn capable_igpu_enabled_on_16gb_plus_host() {
        let iris_xe = igpu(8, true, false);
        assert!(gpu_eligible(&iris_xe, 16 * GIB, None));
        assert!(!gpu_eligible(&iris_xe, 16 * GIB, Some("0")));
        assert!(gpu_eligible(&iris_xe, 8 * GIB, Some("1")));
    }

    #[test]
    #[cfg(not(target_os = "macos"))]
    fn weak_or_low_memory_igpu_falls_back_to_cpu() {
        let no_int8 = igpu(8, false, false);
        assert!(!gpu_eligible(&no_int8, 32 * GIB, None));
        assert!(gpu_eligible(&no_int8, 32 * GIB, Some("1")));

        let tiny_vram = igpu(2, true, false);
        assert!(!gpu_eligible(&tiny_vram, 32 * GIB, None));

        let low_ram_laptop = igpu(8, true, false);
        assert!(!gpu_eligible(&low_ram_laptop, 8 * GIB, None));
    }

    #[test]
    #[cfg(not(target_os = "macos"))]
    fn software_vulkan_device_rejected() {
        let sw = gpu::GpuInfo {
            vram_bytes: 16 * GIB,
            vram_budget_bytes: Some(16 * GIB),
            int8_dot_accel: true,
            ..Default::default()
        };
        assert!(!gpu_eligible(&sw, 32 * GIB, Some("1")));
    }

    #[test]
    fn old_vulkan_device_rejected() {
        let mut old_api = igpu(8, true, false);
        old_api.api_version = "1.2.170".into();
        assert!(!gpu_eligible(&old_api, 16 * GIB, None));
    }

    #[test]
    fn discrete_gpu_always_eligible() {
        let dgpu = gpu::GpuInfo { discrete: true, vram_bytes: 8 * GIB, ..Default::default() };
        assert!(gpu_eligible(&dgpu, 8 * GIB, Some("0")));
    }

    #[test]
    fn igpu_budget_is_shared_ram_not_the_whole_heap() {
        assert_eq!(gpu_budget(8 * GIB, 16 * GIB, true), 4 * GIB);
        assert_eq!(gpu_budget(30 * GIB, 64 * GIB, true), 28 * GIB);
        assert_eq!(gpu_budget(8 * GIB, 16 * GIB, false), 8 * GIB);
    }
}
