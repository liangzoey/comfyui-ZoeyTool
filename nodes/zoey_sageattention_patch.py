# -*- coding: utf-8 -*-
"""sageattention 2.2.0 Triton int8 量化内核的 int32 偏移溢出修复。

H3 的 q/k/v 是 qkv 缓冲区拆出来的非连续视图（序列方向 stride = 3*inner），
sageattention 的 quant_per_thread Triton 内核用 int32 算 offs_n * stride_in，
序列 token ≥ 2^31 / stride（stride=21504 时约 99,860）就回绕越界，
表现为 "Error running sage attention: Triton Error [CUDA]: an illegal memory access"。
这里把指针偏移改成 int64（与连续张量结果逐位一致）。幂等；未装 sageattention 时静默跳过。
"""
import importlib
import importlib.util
import logging
import os
import sys

_PATCHES = [
    (
        "    offs_n = off_blk * BLK + tl.arange(0, BLK // 8) * 8 + off_tld\n"
        "    offs_k = tl.arange(0, C)\n"
        "\n"
        "    input_ptrs = Input + off_b * stride_iz + off_h * stride_ih + offs_n[:, None] * stride_in + offs_k[None, :]\n"
        "    output_ptrs = Output + off_b * stride_oz + off_h * stride_oh + offs_n[:, None] * stride_on + offs_k[None, :]\n",
        "    offs_n = (off_blk * BLK + tl.arange(0, BLK // 8) * 8 + off_tld).to(tl.int64)\n"
        "    offs_k = tl.arange(0, C)\n"
        "\n"
        "    input_ptrs = Input + off_b.to(tl.int64) * stride_iz + off_h.to(tl.int64) * stride_ih + offs_n[:, None] * stride_in.to(tl.int64) + offs_k[None, :]\n"
        "    output_ptrs = Output + off_b.to(tl.int64) * stride_oz + off_h.to(tl.int64) * stride_oh + offs_n[:, None] * stride_on.to(tl.int64) + offs_k[None, :]\n",
    ),
    (
        "    offs_n0 = off_blk * BLK + tl.arange(0, BLK // 8) * 8 + off_tld * 2\n"
        "    offs_n1 = off_blk * BLK + tl.arange(0, BLK // 8) * 8 + off_tld * 2 + 1\n"
        "    offs_k = tl.arange(0, C)\n"
        "\n"
        "    input_ptrs0 = Input + off_b * stride_iz + off_h * stride_ih + offs_n0[:, None] * stride_in + offs_k[None, :]\n"
        "    input_ptrs1 = Input + off_b * stride_iz + off_h * stride_ih + offs_n1[:, None] * stride_in + offs_k[None, :]\n"
        "    output_ptrs0 = Output + off_b * stride_oz + off_h * stride_oh + offs_n0[:, None] * stride_on + offs_k[None, :]\n"
        "    output_ptrs1 = Output + off_b * stride_oz + off_h * stride_oh + offs_n1[:, None] * stride_on + offs_k[None, :]\n",
        "    offs_n0 = (off_blk * BLK + tl.arange(0, BLK // 8) * 8 + off_tld * 2).to(tl.int64)\n"
        "    offs_n1 = (off_blk * BLK + tl.arange(0, BLK // 8) * 8 + off_tld * 2 + 1).to(tl.int64)\n"
        "    offs_k = tl.arange(0, C)\n"
        "\n"
        "    input_ptrs0 = Input + off_b.to(tl.int64) * stride_iz + off_h.to(tl.int64) * stride_ih + offs_n0[:, None] * stride_in.to(tl.int64) + offs_k[None, :]\n"
        "    input_ptrs1 = Input + off_b.to(tl.int64) * stride_iz + off_h.to(tl.int64) * stride_ih + offs_n1[:, None] * stride_in.to(tl.int64) + offs_k[None, :]\n"
        "    output_ptrs0 = Output + off_b.to(tl.int64) * stride_oz + off_h.to(tl.int64) * stride_oh + offs_n0[:, None] * stride_on.to(tl.int64) + offs_k[None, :]\n"
        "    output_ptrs1 = Output + off_b.to(tl.int64) * stride_oz + off_h.to(tl.int64) * stride_oh + offs_n1[:, None] * stride_on.to(tl.int64) + offs_k[None, :]\n",
    ),
]


def ensure_sageattention_int64():
    try:
        spec = importlib.util.find_spec("sageattention")
    except Exception:
        spec = None
    if spec is None or not spec.origin:
        return False
    path = os.path.join(os.path.dirname(spec.origin), "triton", "quant_per_thread.py")
    try:
        if not os.path.isfile(path):
            return False
        with open(path, "r", encoding="utf-8") as f:
            src = f.read()
        if "tl.int64" in src:
            return False
        new = src
        for old, rep in _PATCHES:
            new = new.replace(old, rep)
        if new == src:
            return False
        with open(path, "w", encoding="utf-8") as f:
            f.write(new)
        mod_name = "sageattention.triton.quant_per_thread"
        if mod_name in sys.modules:
            importlib.reload(sys.modules[mod_name])
        logging.info("[Zoey] sageattention int64 补丁已应用（修复长序列 Triton 非法访存）")
        return True
    except Exception as e:
        logging.warning(f"[Zoey] sageattention int64 补丁失败（已忽略）: {e}")
        return False
