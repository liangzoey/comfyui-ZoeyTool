"""小脸修复：逐帧追脸 → 方形裁切 → 用 H3 对裁切画面局部重绘 → 羽化贴回。

移植自 ComfyUI-H3-FaceRefine 的思路（追脸裁切 + 二次采样 + 贴回），
但做成单节点内的后处理，不依赖外部节点包。
"""

import os

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_DETECTOR = "face_yolov8n.pt"
_DETECTORS = {}


def detector_names():
    names = []
    try:
        import folder_paths
        for folder in ("ultralytics_bbox", "ultralytics"):
            try:
                names += list(folder_paths.get_filename_list(folder))
            except Exception:
                pass
    except Exception:
        pass
    seen, out = set(), []
    for n in names:
        if n.lower().endswith((".pt", ".onnx")) and n not in seen:
            seen.add(n)
            out.append(n)
    return out or [DEFAULT_DETECTOR]


def _detector_path(name):
    import folder_paths
    candidates = []
    for folder in ("ultralytics_bbox", "ultralytics"):
        try:
            candidates.append(folder_paths.get_full_path(folder, name))
        except Exception:
            pass
    base = getattr(folder_paths, "base_path", None)
    if base:
        candidates.append(os.path.join(base, "models", "ultralytics", "bbox", name))
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(
        f"找不到人脸检测模型 {name}，请放到 models/ultralytics/bbox/ 下")


def _detect(frames, detector, conf=0.35, batch=8):
    """返回每帧 [x1,y1,x2,y2]（取面积最大的脸），无脸为 None。"""
    path = _detector_path(detector)
    model = _DETECTORS.get(path)
    if model is None:
        from ultralytics import YOLO
        model = YOLO(path)
        _DETECTORS[path] = model

    arr = frames[..., :3].clamp(0, 1).mul(255).round().byte().cpu().numpy()
    boxes = []
    for i in range(0, arr.shape[0], batch):
        chunk = [np.ascontiguousarray(f[..., ::-1]) for f in arr[i:i + batch]]
        for r in model.predict(chunk, conf=conf, verbose=False):
            box = None
            if r.boxes is not None and len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
                box = [float(v) for v in xyxy[int(np.argmax(area))]]
            boxes.append(box)
    return boxes


def _smooth(v, win):
    if win <= 1 or v.size == 0:
        return v
    win = min(win if win % 2 == 1 else win + 1, v.size * 2 + 1)
    k = np.ones(win) / win
    pad = win // 2
    return np.convolve(np.pad(v, (pad, pad), mode="edge"), k, mode="valid")


def _track(boxes):
    n = len(boxes)
    valid = np.array([b is not None for b in boxes])
    if not valid.any():
        return None, None
    cx, cy, w, h = (np.zeros(n) for _ in range(4))
    for i, b in enumerate(boxes):
        if b is not None:
            cx[i] = (b[0] + b[2]) / 2
            cy[i] = (b[1] + b[3]) / 2
            w[i] = b[2] - b[0]
            h[i] = b[3] - b[1]
    idx = np.arange(n)
    for arr in (cx, cy, w, h):
        arr[~valid] = np.interp(idx[~valid], idx[valid], arr[valid])
    cx, cy = _smooth(cx, 21), _smooth(cy, 21)
    w, h = _smooth(w, 51), _smooth(h, 51)
    return np.stack([cx, cy, w, h], axis=1), valid


def _crop(frames, track, canvas, crop_factor):
    B, H, W, _ = frames.shape
    patches, crop_rects, face_rects = [], [], []
    for i in range(B):
        cx, cy, fw, fh = track[i]
        side = float(max(fw, fh)) * crop_factor
        side = min(side, min(H, W))
        x1 = min(max(cx - side / 2, 0), W - side)
        y1 = min(max(cy - side / 2, 0), H - side)
        x2, y2 = x1 + side, y1 + side
        ix1, iy1 = int(round(x1)), int(round(y1))
        ix2, iy2 = int(round(x2)), int(round(y2))
        ix2 = min(max(ix2, ix1 + 8), W)
        iy2 = min(max(iy2, iy1 + 8), H)
        patch = frames[i, iy1:iy2, ix1:ix2].permute(2, 0, 1).unsqueeze(0)
        patch = F.interpolate(patch, size=(canvas, canvas), mode="bilinear",
                              align_corners=False, antialias=True)
        patches.append(patch[0])
        crop_rects.append((ix1, iy1, ix2, iy2))
        m = max(fw, fh) * 0.02
        face_rects.append((
            int(round(min(max(cx - fw / 2 - m, ix1), ix2))),
            int(round(min(max(cy - fh / 2 - m, iy1), iy2))),
            int(round(min(max(cx + fw / 2 + m, ix1), ix2))),
            int(round(min(max(cy + fh / 2 + m, iy1), iy2))),
        ))
    return torch.stack(patches).permute(0, 2, 3, 1).contiguous(), crop_rects, face_rects


def _feather(h, w, f, device, dtype):
    """椭圆形羽化蒙版：脸部中心全替换，边缘 f 像素过渡，四角保持原样。"""
    yy = (torch.arange(h, device=device, dtype=dtype) - (h - 1) / 2) / max(h / 2, 1e-6)
    xx = (torch.arange(w, device=device, dtype=dtype) - (w - 1) / 2) / max(w / 2, 1e-6)
    r = torch.sqrt(yy.view(-1, 1) ** 2 + xx.view(1, -1) ** 2)
    band = max(f, 1) / max(min(h, w) / 2, 1e-6)
    return ((1 - r) / band).clamp(0, 1).unsqueeze(-1)


def _structure_score(a, b):
    """两张脸部小图在低分辨率灰度下的相关系数；太低说明重绘把五官抹掉了。"""
    def flat(t):
        t = t.permute(2, 0, 1).unsqueeze(0)
        t = F.interpolate(t, size=(24, 24), mode="area")
        g = t[0, 0] * 0.299 + t[0, 1] * 0.587 + t[0, 2] * 0.114
        return g.reshape(-1)

    x, y = flat(a.float()), flat(b.float())
    x = x - x.mean()
    y = y - y.mean()
    denom = x.norm() * y.norm()
    if denom <= 1e-6:
        return 0.0
    return float((x * y).sum() / denom)


def _stitch(base, refined, crop_rects, face_rects, feather=None, blend=1.0, min_score=0.35):
    out = base.clone()
    skipped = 0
    for i, (cx1, cy1, cx2, cy2) in enumerate(crop_rects):
        fx1, fy1, fx2, fy2 = face_rects[i]
        if fx2 - fx1 < 4 or fy2 - fy1 < 4:
            continue
        ch, cw = cy2 - cy1, cx2 - cx1
        full = F.interpolate(refined[i].permute(2, 0, 1).unsqueeze(0), size=(ch, cw),
                             mode="bilinear", align_corners=False, antialias=True)[0]
        sub = full[:, fy1 - cy1:fy2 - cy1, fx1 - cx1:fx2 - cx1].permute(1, 2, 0)
        region = out[i, fy1:fy2, fx1:fx2]
        if min_score > 0 and _structure_score(sub, region) < min_score:
            skipped += 1
            continue
        fh, fw = fy2 - fy1, fx2 - fx1
        band = feather if feather is not None else max(4, min(fh, fw) // 6)
        mask = _feather(fh, fw, band, base.device, base.dtype) * float(blend)
        out[i, fy1:fy2, fx1:fx2] = region * (1 - mask) + sub * mask
    if skipped:
        print(f"[小脸修复] {skipped} 帧重绘后五官丢失，已保留原脸")
    return out


def _latent_face_mask(face_rects, crop_rects, canvas, latent_hw, device):
    """把每帧的脸部椭圆区域光栅化到 latent 分辨率：1=重绘，0=保持原样。

    只对脸所在 token 去噪，周围头发/背景保持原像素，贴回时就不会出现整张脸错位。
    """
    t = len(face_rects)
    h, w = latent_hw
    scale_x = canvas / max(w, 1)
    scale_y = canvas / max(h, 1)
    yy = torch.arange(h, device=device, dtype=torch.float32) + 0.5
    xx = torch.arange(w, device=device, dtype=torch.float32) + 0.5
    mask = torch.zeros((t, 1, h, w), device=device, dtype=torch.float32)
    for i, (fx1, fy1, fx2, fy2) in enumerate(face_rects):
        cx1, cy1, _, _ = crop_rects[i]
        cx = (0.5 * (fx1 + fx2) - cx1) / scale_x
        cy = (0.5 * (fy1 + fy2) - cy1) / scale_y
        rx = max((fx2 - fx1) * 0.62 / scale_x, 1.0)
        ry = max((fy2 - fy1) * 0.62 / scale_y, 1.0)
        d = ((xx.view(1, -1) - cx) / rx) ** 2 + ((yy.view(-1, 1) - cy) / ry) ** 2
        mask[i, 0] = (d <= 1.0).float()
    return mask


def _crop_conditioning(clip, vae, ref_images, canvas, length):
    from comfy_extras.nodes_minimax_h3 import (
        MiniMaxH3ImageToVideo, MiniMaxH3ReferenceToVideo)

    refs = {k: v for k, v in (ref_images or {}).items()
            if v is not None and isinstance(k, str) and k.startswith("ref_image_")}
    if refs:
        out = MiniMaxH3ReferenceToVideo.execute(
            clip=clip, prompt="", width=canvas, height=canvas, length=length,
            ref_image_size="match", vae=vae, audio_vae=None,
            ref_images=refs, ref_videos={}, ref_video_audios={}, ref_audios={})
    else:
        out = MiniMaxH3ImageToVideo.execute(clip, vae, "", canvas, canvas, length)
    return out.args[0], out.args[1]


def _refine(model, clip, vae, frames, ref_images, canvas, denoise, detector,
            steps, cfg, sampler_name, scheduler, seed, negative, streamed_decode,
            cond=None):
    import comfy.sample as _cs
    import comfy.nested_tensor
    import latent_preview
    from .zoey_minimax_h3 import _decode_av_output
    from comfy.ldm.modules.attention import attention_pytorch

    # 小画布局部重绘走 sage attention 会触发 CUDA illegal memory access，
    # 这里只在修复用的克隆上强制 pytorch attention，不影响主采样。
    model = model.clone()
    model.set_model_optimized_attention(attention_pytorch)

    boxes = _detect(frames, detector)
    track, _valid = _track(boxes)
    if track is None:
        print("[小脸修复] 没有检测到人脸，跳过")
        return frames

    crops, crop_rects, face_rects = _crop(frames, track, canvas, 2.5)
    empty_cond, av_latent = _crop_conditioning(clip, vae, ref_images, canvas, int(frames.shape[0]))
    # 优先沿用主生成的提示词条件：空提示词下小脸会被重绘成没有五官的平滑块
    use_cond = cond if cond is not None else empty_cond

    encoded = vae.encode(crops)
    video_new = encoded["samples"] if isinstance(encoded, dict) else encoded
    streams = av_latent["samples"].unbind()
    if video_new.shape[2:] != streams[0].shape[2:]:
        raise ValueError(
            f"小脸修复：裁切 latent 形状 {tuple(video_new.shape)} 与 H3 期望 "
            f"{tuple(streams[0].shape)} 不一致")
    latent = dict(av_latent)
    latent["samples"] = comfy.nested_tensor.NestedTensor(
        (video_new.to(streams[0].dtype), streams[1]))
    face_mask = _latent_face_mask(face_rects, crop_rects, canvas,
                                 video_new.shape[-2:], video_new.device)
    latent["noise_mask"] = comfy.nested_tensor.NestedTensor(
        (face_mask, torch.ones_like(streams[1])))

    li = _cs.fix_empty_latent_channels(model, latent["samples"], None, None)
    noise = _cs.prepare_noise(li, seed, None)
    samples = _cs.sample(model, noise, steps, cfg, sampler_name, scheduler,
                         use_cond, negative, li, denoise=float(denoise),
                         noise_mask=latent["noise_mask"],
                         callback=latent_preview.prepare_callback(model, steps), seed=seed)
    refined, _audio = _decode_av_output(vae, None, samples, streamed=bool(streamed_decode))
    print(f"[小脸修复] 已重绘 {refined.shape[0]} 帧，画布 {canvas}×{canvas}，denoise {denoise}")
    return _stitch(frames, refined.to(frames.dtype), crop_rects, face_rects)


def refine_frames(model, clip, vae, frames, ref_images=None, detector=DEFAULT_DETECTOR,
                  canvas=768, denoise=0.35, steps=25, cfg=4.0, sampler_name="res_multistep",
                  scheduler="simple", seed=0, negative=None, streamed_decode=True, cond=None):
    """对已解码视频帧做一次小脸修复；失败时保留原帧并打印原因，不中断出片。"""
    try:
        return _refine(model, clip, vae, frames, ref_images, int(canvas), denoise, detector,
                       int(steps), float(cfg), sampler_name, scheduler, int(seed),
                       negative, streamed_decode, cond=cond)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[小脸修复] 失败，已保留原画面：{e}")
        return frames
