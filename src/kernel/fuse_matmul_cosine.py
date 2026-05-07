import torch
import triton
import triton.language as tl
from torch.library import custom_op
from typing import Tuple, Optional

def _get_compute_dtype(torch_dtype):
    """fp16/bf16 保持原精度做 matmul，fp32 兼容"""
    if torch_dtype == torch.float16:
        return tl.float16
    elif torch_dtype == torch.bfloat16:
        return tl.bfloat16
    return tl.float32


# ============================================================
#  Forward Kernel: fp16 matmul → fp32 累加
# ============================================================
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_N': 64,  'BLOCK_K': 64,  'BLOCK_T': 64},  num_warps=4, num_stages=3),
        triton.Config({'BLOCK_N': 128, 'BLOCK_K': 64,  'BLOCK_T': 64},  num_warps=4, num_stages=3),
        triton.Config({'BLOCK_N': 64,  'BLOCK_K': 128, 'BLOCK_T': 64},  num_warps=4, num_stages=3),
        triton.Config({'BLOCK_N': 128, 'BLOCK_K': 128, 'BLOCK_T': 128}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_N': 256, 'BLOCK_K': 64,  'BLOCK_T': 128}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_N': 128, 'BLOCK_K': 64,  'BLOCK_T': 256}, num_warps=8, num_stages=4),
        triton.Config({'BLOCK_N': 64,  'BLOCK_K': 64,  'BLOCK_T': 256}, num_warps=8, num_stages=4),
    ],
    key=['N', 'Ds', 'Dt'],
)
@triton.jit
def _fused_matmul_cosine_forward_kernel(
    S_ptr, T_ptr, P_ptr, Out_ptr, NormM_ptr, NormT_ptr,
    N, Ds, Dt,
    stride_sn, stride_sd,
    stride_tn, stride_td,
    stride_ps, stride_pt,
    stride_on,
    stride_nm, stride_nt,
    COMPUTE_DTYPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    n_start = pid * BLOCK_N
    n_offs = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    # fp32 累加器
    dot       = tl.zeros([BLOCK_N], dtype=tl.float32)
    norm_m_sq = tl.zeros([BLOCK_N], dtype=tl.float32)
    norm_t_sq = tl.zeros([BLOCK_N], dtype=tl.float32)

    for t_start in range(0, Dt, BLOCK_T):
        t_offs = t_start + tl.arange(0, BLOCK_T)
        t_mask = t_offs < Dt

        M_block = tl.zeros([BLOCK_N, BLOCK_T], dtype=tl.float32)
        for k_start in range(0, Ds, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < Ds

            s_ptrs = S_ptr + n_offs[:, None] * stride_sn + k_offs[None, :] * stride_sd
            S_block = tl.load(s_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(COMPUTE_DTYPE)

            p_ptrs = P_ptr + k_offs[:, None] * stride_ps + t_offs[None, :] * stride_pt
            P_block = tl.load(p_ptrs, mask=k_mask[:, None] & t_mask[None, :], other=0.0).to(COMPUTE_DTYPE)

            # ★ fp16 × fp16 → fp32 累加 (Tensor Core)
            M_block += tl.dot(S_block, P_block)

        t_ptrs = T_ptr + n_offs[:, None] * stride_tn + t_offs[None, :] * stride_td
        T_block = tl.load(t_ptrs, mask=n_mask[:, None] & t_mask[None, :], other=0.0).to(tl.float32)

        dot       += tl.sum(M_block * T_block, axis=1)
        norm_m_sq += tl.sum(M_block * M_block, axis=1)
        norm_t_sq += tl.sum(T_block * T_block, axis=1)

    C = dot / (tl.sqrt(norm_m_sq) * tl.sqrt(norm_t_sq) + 1e-6)
    tl.store(Out_ptr + n_offs * stride_on, C, mask=n_mask)
    tl.store(NormM_ptr + n_offs * stride_nm, norm_m_sq, mask=n_mask)
    tl.store(NormT_ptr + n_offs * stride_nt, norm_t_sq, mask=n_mask)


# ============================================================
#  Backward Kernel: fp16 matmul → fp32 累加
# ============================================================
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_N': 64, 'BLOCK_K': 64, 'BLOCK_T': 64}, num_warps=4),
        triton.Config({'BLOCK_N': 64, 'BLOCK_K': 128, 'BLOCK_T': 64}, num_warps=4),
        triton.Config({'BLOCK_N': 128, 'BLOCK_K': 64, 'BLOCK_T': 64}, num_warps=4),
        triton.Config({'BLOCK_N': 128, 'BLOCK_K': 128, 'BLOCK_T': 64}, num_warps=8),
    ],
    key=['N', 'Ds', 'Dt'],
)
@triton.jit
def _fused_cosine_backward_split_kernel(
    S_ptr, T_ptr, P_ptr, M_ptr, GradOut_ptr, Out_ptr, NormM_ptr, NormT_ptr,
    NablaM_ptr, GradT_ptr,
    N, Ds, Dt,
    stride_sn, stride_sd,
    stride_tn, stride_td,
    stride_ps, stride_pt,
    stride_mn, stride_md,
    stride_go,
    stride_out,
    stride_norm_m,
    stride_norm_t,
    stride_nm_n, stride_nm_d,
    stride_gt_n, stride_gt_d,
    NEED_NABLA_M: tl.constexpr,
    NEED_GRAD_T: tl.constexpr,
    USE_SAVED_M: tl.constexpr,
    USE_PROJ_T: tl.constexpr,      # P2.2: 是否使用 proj.T
    STORE_FP16: tl.constexpr,      # P2.1: 是否以 fp16 存储
    COMPUTE_DTYPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    n_start = pid * BLOCK_N
    n_offs = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    # 加载标量和向量
    g = tl.load(GradOut_ptr + n_offs * stride_go, mask=n_mask, other=0.0).to(tl.float32)
    C = tl.load(Out_ptr + n_offs * stride_out, mask=n_mask, other=0.0).to(tl.float32)
    norm_m_sq = tl.load(NormM_ptr + n_offs * stride_norm_m, mask=n_mask, other=1.0).to(tl.float32)
    norm_t_sq = tl.load(NormT_ptr + n_offs * stride_norm_t, mask=n_mask, other=1.0).to(tl.float32)

    # 计算归一化因子
    nm = tl.sqrt(norm_m_sq)
    nt = tl.sqrt(norm_t_sq)
    eps = 1e-6
    A = g / (nm * nt + eps)

    ratio_t_over_m = nt / (nm + eps)       # [BLOCK_N]
    ratio_m_over_t = nm / (nt + eps)       # [BLOCK_N]
    A_bc = A[:, None]                       # [BLOCK_N, 1]
    C_bc = C[:, None]                       # [BLOCK_N, 1]
    ratio_t_m_bc = ratio_t_over_m[:, None]  # [BLOCK_N, 1]
    ratio_m_t_bc = ratio_m_over_t[:, None]  # [BLOCK_N, 1]


    for t_start in range(0, Dt, BLOCK_T):
        t_offs = t_start + tl.arange(0, BLOCK_T)
        t_mask = t_offs < Dt

        # 加载或计算 M_block
        if USE_SAVED_M:
            m_ptrs = M_ptr + n_offs[:, None] * stride_mn + t_offs[None, :] * stride_md
            M_block = tl.load(m_ptrs, mask=n_mask[:, None] & t_mask[None, :], other=0.0).to(tl.float32)
        else:
            M_block = tl.zeros([BLOCK_N, BLOCK_T], dtype=tl.float32)
            for k_start in range(0, Ds, BLOCK_K):
                k_offs = k_start + tl.arange(0, BLOCK_K)
                k_mask = k_offs < Ds
                

                s_ptrs = S_ptr + n_offs[:, None] * stride_sn + k_offs[None, :] * stride_sd
                S_block = tl.load(s_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(COMPUTE_DTYPE)
                

                if USE_PROJ_T:

                    p_ptrs = P_ptr + t_offs[:, None] * stride_ps + k_offs[None, :] * stride_pt
                    P_block_raw = tl.load(
                        p_ptrs, 
                        mask=t_mask[:, None] & k_mask[None, :], 
                        other=0.0
                    ).to(COMPUTE_DTYPE)
                    P_block = tl.trans(P_block_raw)  # [BLOCK_K, BLOCK_T]
                else:
                    # 原始方式：proj 是 [Ds, Dt]
                    p_ptrs = P_ptr + k_offs[:, None] * stride_ps + t_offs[None, :] * stride_pt
                    P_block = tl.load(
                        p_ptrs, 
                        mask=k_mask[:, None] & t_mask[None, :], 
                        other=0.0
                    ).to(COMPUTE_DTYPE)

                M_block += tl.dot(S_block, P_block)

        # 加载 T_block
        t_ptrs = T_ptr + n_offs[:, None] * stride_tn + t_offs[None, :] * stride_td
        T_block = tl.load(t_ptrs, mask=n_mask[:, None] & t_mask[None, :], other=0.0).to(tl.float32)

        # 计算并存储 nabla_M
        if NEED_NABLA_M:
            # 使用预计算的广播变量
            nabla_M_block = A_bc * (T_block - C_bc * ratio_t_m_bc * M_block)
            nm_ptrs = NablaM_ptr + n_offs[:, None] * stride_nm_n + t_offs[None, :] * stride_nm_d
            

            if STORE_FP16:
                tl.store(nm_ptrs, nabla_M_block.to(tl.float16), mask=n_mask[:, None] & t_mask[None, :])
            else:
                tl.store(nm_ptrs, nabla_M_block, mask=n_mask[:, None] & t_mask[None, :])


        # 计算并存储 grad_T
        if NEED_GRAD_T:
            # 使用预计算的广播变量
            grad_T_block = A_bc * (M_block - C_bc * ratio_m_t_bc * T_block)
            gt_ptrs = GradT_ptr + n_offs[:, None] * stride_gt_n + t_offs[None, :] * stride_gt_d
            
            # P2.1: 同样的存储类型处理
            if STORE_FP16:
                tl.store(gt_ptrs, grad_T_block.to(tl.float16), mask=n_mask[:, None] & t_mask[None, :])
            else:
                tl.store(gt_ptrs, grad_T_block, mask=n_mask[:, None] & t_mask[None, :])

def _launch_fused_matmul_cosine(s_mid, t_mi, proj, save_m: bool = False):
    N, Ds = s_mid.shape
    _, Dt = t_mi.shape
    COMPUTE_DTYPE = _get_compute_dtype(s_mid.dtype)

    out = torch.empty((N,), dtype=torch.float32, device=s_mid.device)
    norm_m = torch.empty((N,), dtype=torch.float32, device=s_mid.device)
    norm_t = torch.empty((N,), dtype=torch.float32, device=s_mid.device)

    grid = lambda meta: (triton.cdiv(N, meta['BLOCK_N']),)

    _fused_matmul_cosine_forward_kernel[grid](
        s_mid, t_mi, proj, out, norm_m, norm_t,
        N, Ds, Dt,
        s_mid.stride(0), s_mid.stride(1),
        t_mi.stride(0), t_mi.stride(1),
        proj.stride(0), proj.stride(1),
        out.stride(0),
        norm_m.stride(0), norm_t.stride(0),
        COMPUTE_DTYPE=COMPUTE_DTYPE,
    )

    if save_m:
        M = torch.matmul(s_mid, proj.to(s_mid.dtype))
        return out, norm_m, norm_t, M
    else:
        return out, norm_m, norm_t, torch.empty(0, device=s_mid.device, dtype=torch.float32)
def _launch_fused_matmul_cosine_backward(
    grad_output, 
    s_mid, 
    t_mi, 
    proj, 
    out, 
    norm_m, 
    norm_t,
    saved_m=None,
    grad_norm_m=None, 
    grad_norm_t=None,
    needs_grad_s=True,
    needs_grad_t=True,
    needs_grad_p=True,
    use_fp16_output=True,  # P2.1: 可选参数，控制输出精度
):
    """
    反向传播启动函数
    
    Args:
        use_fp16_output: 是否使用 fp16 存储中间结果 nabla_M 和 grad_T
                        设为 False 可获得更高精度，但显存占用翻倍
    """
    N, Ds = s_mid.shape
    _, Dt = t_mi.shape
    needs_nabla_m = needs_grad_s or needs_grad_p

    if not needs_nabla_m and not needs_grad_t:
        return None, None, None

    COMPUTE_DTYPE = _get_compute_dtype(s_mid.dtype)
    output_dtype = torch.float16 if (use_fp16_output and COMPUTE_DTYPE != torch.float32) else torch.float32
    store_fp16 = (output_dtype == torch.float16)
    
    nabla_M = torch.empty((N, Dt), dtype=output_dtype, device=s_mid.device) if needs_nabla_m else None
    grad_T = torch.empty((N, Dt), dtype=output_dtype, device=t_mi.device) if needs_grad_t else None

    nabla_M_ptr = nabla_M if nabla_M is not None else s_mid
    grad_T_ptr = grad_T if grad_T is not None else t_mi

    has_m = saved_m is not None and saved_m.numel() > 0
    m_ptr = saved_m if has_m else s_mid

    use_proj_t = Dt > Ds
    if use_proj_t:
        proj_for_kernel = proj.T.contiguous()
        stride_ps = proj_for_kernel.stride(0)  # Ds
        stride_pt = proj_for_kernel.stride(1)  # 1
    else:
        proj_for_kernel = proj
        stride_ps = proj_for_kernel.stride(0)  # Dt (假设 row-major)
        stride_pt = proj_for_kernel.stride(1)  # 1

    grid = lambda meta: (triton.cdiv(N, meta['BLOCK_N']),)

    _fused_cosine_backward_split_kernel[grid](
        s_mid, t_mi, proj_for_kernel, m_ptr, grad_output, out, norm_m, norm_t,
        nabla_M_ptr, grad_T_ptr,
        N, Ds, Dt,
        s_mid.stride(0), s_mid.stride(1),
        t_mi.stride(0), t_mi.stride(1),
        stride_ps, stride_pt,
        saved_m.stride(0) if has_m else 0,
        saved_m.stride(1) if has_m else 0,
        grad_output.stride(0) if grad_output is not None else 0,
        out.stride(0),
        norm_m.stride(0),
        norm_t.stride(0),
        nabla_M_ptr.stride(0), nabla_M_ptr.stride(1),
        grad_T_ptr.stride(0), grad_T_ptr.stride(1),
        NEED_NABLA_M=needs_nabla_m,
        NEED_GRAD_T=needs_grad_t,
        USE_SAVED_M=has_m,
        USE_PROJ_T=use_proj_t,
        STORE_FP16=store_fp16,
        COMPUTE_DTYPE=COMPUTE_DTYPE,
    )

    if needs_nabla_m:
        if grad_norm_m is not None:
            M_for_correct = saved_m if has_m else torch.matmul(s_mid, proj.to(s_mid.dtype))
            nabla_M = nabla_M + 2.0 * grad_norm_m[:, None].to(output_dtype) * M_for_correct.to(output_dtype)

        if grad_norm_t is not None:
            nabla_M = nabla_M + 2.0 * grad_norm_t[:, None].to(output_dtype) * t_mi.to(output_dtype)
    grad_S = None
    grad_P = None
    if needs_nabla_m:
        compute_dtype = s_mid.dtype
        if needs_grad_s:
            grad_S = torch.matmul(nabla_M.to(compute_dtype), proj.T.to(compute_dtype))
        if needs_grad_p:
            grad_P = torch.matmul(s_mid.T.to(compute_dtype), nabla_M.to(compute_dtype)).to(proj.dtype)

    if grad_T is not None:
        grad_T = grad_T.to(t_mi.dtype)

    return grad_S, grad_T, grad_P

@custom_op("fused_cosine::matmul_cosine", mutates_args=())
def _matmul_cosine_forward(
    s_mid: torch.Tensor,
    t_mi: torch.Tensor,
    proj: torch.Tensor,
    save_m: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_fused_matmul_cosine(s_mid, t_mi, proj, save_m=save_m)


@_matmul_cosine_forward.register_fake
def _matmul_cosine_forward_fake(
    s_mid, t_mi, proj, save_m=False
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N = s_mid.shape[0]
    M = (
        torch.empty((N, proj.shape[1]), device=s_mid.device, dtype=s_mid.dtype)
        if save_m else torch.empty(0, device=s_mid.device, dtype=torch.float32)
    )
    return (
        torch.empty(N, device=s_mid.device, dtype=torch.float32),
        torch.empty(N, device=s_mid.device, dtype=torch.float32),
        torch.empty(N, device=s_mid.device, dtype=torch.float32),
        M,
    )


@custom_op("fused_cosine::matmul_cosine_backward", mutates_args=())
def _matmul_cosine_backward(
    grad_output: torch.Tensor,
    s_mid: torch.Tensor,
    t_mi: torch.Tensor,
    proj: torch.Tensor,
    out: torch.Tensor,
    norm_m: torch.Tensor,
    norm_t: torch.Tensor,
    saved_m: torch.Tensor,
    grad_norm_m: Optional[torch.Tensor],
    grad_norm_t: Optional[torch.Tensor],
    needs_grad_s: bool,
    needs_grad_t: bool,
    needs_grad_p: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m_to_use = saved_m if saved_m.numel() > 0 else None
    return _launch_fused_matmul_cosine_backward(
        grad_output, s_mid, t_mi, proj, out, norm_m, norm_t,
        saved_m=m_to_use,
        grad_norm_m=grad_norm_m,
        grad_norm_t=grad_norm_t,
        needs_grad_s=needs_grad_s,
        needs_grad_t=needs_grad_t,
        needs_grad_p=needs_grad_p,
    )


@_matmul_cosine_backward.register_fake
def _matmul_cosine_backward_fake(
    grad_output, s_mid, t_mi, proj, out, norm_m, norm_t,
    saved_m, grad_norm_m, grad_norm_t,
    needs_grad_s, needs_grad_t, needs_grad_p,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(s_mid),
        torch.empty_like(t_mi),
        torch.empty_like(proj),
    )


def _setup_context(ctx, inputs, output):
    s_mid, t_mi, proj, save_m = inputs
    out_f32, norm_m, norm_t, M = output
    ctx.save_for_backward(s_mid, t_mi, proj, out_f32, norm_m, norm_t, M)
    ctx.save_m = save_m
    ctx.needs_grad_s = s_mid.requires_grad
    ctx.needs_grad_t = t_mi.requires_grad
    ctx.needs_grad_p = proj.requires_grad


def _backward(ctx, grad_out_f32, grad_norm_m, grad_norm_t, grad_saved_m):
    s_mid, t_mi, proj, out_f32, norm_m, norm_t, saved_m = ctx.saved_tensors
    grad_s, grad_t, grad_p = torch.ops.fused_cosine.matmul_cosine_backward(
        grad_out_f32, s_mid, t_mi, proj, out_f32, norm_m, norm_t, saved_m,
        grad_norm_m, grad_norm_t,
        ctx.needs_grad_s, ctx.needs_grad_t, ctx.needs_grad_p,
    )
    return grad_s, grad_t, grad_p, None


_matmul_cosine_forward.register_autograd(_backward, setup_context=_setup_context)


def fused_matmul_cosine(s_mid, t_mi, proj, save_m=False):
    out_f32, _, _, _ = torch.ops.fused_cosine.matmul_cosine(s_mid, t_mi, proj, save_m=save_m)
    return out_f32.to(s_mid.dtype)
