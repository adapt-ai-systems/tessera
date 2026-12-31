//! Prints detected AX8860P / AXCL runtime and C2C topology capabilities.

use std::path::Path;
use tessera_ax8860_rt::arch::{AxArch, AxModelSpec};
use tessera_ax8860_rt::axcl::{
    AxclDevBuf, AxclHostRuntime, AxclWorker, MEMCPY_D2H, MEMCPY_H2D, MSG_ERROR, MSG_READY,
    ax8860_present, axcl_present, decode_error, encode_error,
};
use tessera_ax8860_rt::bridge::{AxCluster, AxclHostBridge, LocalWorker, StepResult};
use tessera_ax8860_rt::c2c::{
    C2cMap, C2cRing, C2cTopology, MAIXBLADE_RING_DEVS, NLSM_PHYS_BASE, NLSM_USER_FIRST, PoolWindow,
    RankInfo, RouteEntry, bind_module, collect_symbols, decode_rank_info, encode_rank_info,
    to_beats,
};
use tessera_ax8860_rt::cmm::{
    CmmBuf, CmmPool, dsb_sy, encode_addr, write_table, write_table_uncached,
};
use tessera_ax8860_rt::doorbell::{
    CmdLayout, DoorbellConfig, DoorbellSession, MAX_EXPERT_SLOTS, compile_module, compile_neu,
    parse_resident, select_slots,
};
use tessera_ax8860_rt::driver::{Driver, IoSpec, KernelHandle, RemoteMap, SignalBlock};
use tessera_ax8860_rt::pack::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8, fp8_to_f32, max_abs_bf16,
    pack_bf16_nvfp4, pack_experts_tp, pack_f32_nvfp4, pack_modelopt_nvfp4, pack_ocp_mxfp8,
    quant_fp4, split_tp_cols, split_tp_rows, ue8m0_f32, unpack_nvfp4,
};

fn main() {
    let chip = ax8860_present();
    let host = axcl_present();
    let ring = C2cRing::discover(0, 4, Path::new("/proc/ax_proc/c2c_map"));
    println!(
        "ax8860_present={chip} axcl_present={host} local_chip={} ring={:?}",
        ring.local_chip_id(),
        MAIXBLADE_RING_DEVS
    );
    // Keep public symbols linked for workspace surface checks.
    let _ = (
        MEMCPY_H2D,
        MEMCPY_D2H,
        MSG_READY,
        MSG_ERROR,
        NLSM_PHYS_BASE,
        NLSM_USER_FIRST,
        MAX_EXPERT_SLOTS,
        encode_error,
        decode_error,
        encode_addr,
        dsb_sy,
        to_beats,
        collect_symbols,
        bind_module,
        encode_rank_info,
        decode_rank_info,
        parse_resident,
        compile_module,
        compile_neu,
        select_slots,
        bf16_to_f32,
        f32_to_bf16,
        f16_to_f32,
        f32_to_f16,
        fp8_to_f32,
        f32_to_fp8,
        ue8m0_f32,
        quant_fp4,
        max_abs_bf16,
        pack_bf16_nvfp4,
        pack_f32_nvfp4,
        unpack_nvfp4,
        pack_modelopt_nvfp4,
        pack_ocp_mxfp8,
        split_tp_rows,
        split_tp_cols,
        pack_experts_tp,
        write_table,
        write_table_uncached,
        AxclHostRuntime::open,
        AxclWorker::open,
        AxclHostBridge::launch,
        Driver::open,
        CmmBuf::alloc_cached,
        CmmPool::new,
        DoorbellSession::start,
        CmdLayout::find,
        C2cMap::from_dir,
        KernelHandle::synthetic,
        AxclDevBuf::alloc,
    );
    let _ = [
        std::any::type_name::<IoSpec>(),
        std::any::type_name::<SignalBlock>(),
        std::any::type_name::<RemoteMap>(),
        std::any::type_name::<PoolWindow>(),
        std::any::type_name::<RouteEntry>(),
        std::any::type_name::<RankInfo>(),
        std::any::type_name::<C2cTopology>(),
        std::any::type_name::<DoorbellConfig>(),
        std::any::type_name::<StepResult>(),
        std::any::type_name::<LocalWorker<fn(&Driver, u32, usize) -> Result<StepResult, String>>>(),
        std::any::type_name::<dyn AxCluster>(),
        std::any::type_name::<AxArch>(),
        std::any::type_name::<AxModelSpec>(),
    ];
}
