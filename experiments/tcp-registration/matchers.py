"""Pluggable Zero-Shot Matchers for Template-to-Query Registration:
1. `loftr`          : Kornia Pretrained LoFTR (Detector-free semi-dense transformer, zero training)
2. `xfeat_star`     : CVPR 2024 XFeat* semi-dense lightweight neural matcher (PyTorch Hub / local repo)
3. `akaze` / `sift` : OpenCV local feature baseline (zero extra dependencies / offline)
4. `edge_template`  : Multi-angle Masked Gradient Correlation coarse search (zero extra dependencies,
                      immune to smooth low-texture surfaces when paired with Stage-3 Edge-ICP)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class MatchOutput:
    pts_ref: np.ndarray        # float64 (N, 2) in template ROI pixel coordinates
    pts_qry: np.ndarray        # float64 (N, 2) in query ROI pixel coordinates
    scores: np.ndarray         # float64 (N,) confidence weights in (0, 1]
    coarse_matrix: Optional[np.ndarray] = None  # optional direct 2x3 matrix from template matcher


def _resize_max_side(gray: np.ndarray, max_side: int, multiple_of: int = 8) -> Tuple[np.ndarray, float, float]:
    h, w = gray.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    new_w = max(multiple_of, int(round(w * scale / multiple_of)) * multiple_of)
    new_h = max(multiple_of, int(round(h * scale / multiple_of)) * multiple_of)
    if (new_h, new_w) == (h, w):
        return gray, 1.0, 1.0
    resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, w / float(new_w), h / float(new_h)


class LoFTRMatcher:
    """Zero-shot detector-free semi-dense matcher via Kornia (`kornia.feature.LoFTR`)."""

    def __init__(self, pretrained: str = "outdoor", ckpt_path: Optional[str] = None,
                 device: Optional[str] = None, max_side: int = 832):
        import torch
        from kornia.feature import LoFTR

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_side = max_side
        if ckpt_path:
            self.model = LoFTR(pretrained=None)
            state = torch.load(ckpt_path, map_location="cpu")
            self.model.load_state_dict(state.get("state_dict", state))
        else:
            self.model = LoFTR(pretrained=pretrained)
        self.model = self.model.to(self.device).eval()

    def match(self, ref_gray: np.ndarray, qry_gray: np.ndarray,
              ref_mask: Optional[np.ndarray] = None) -> MatchOutput:
        torch = self.torch
        r_img, sx_r, sy_r = _resize_max_side(ref_gray, self.max_side, multiple_of=8)
        q_img, sx_q, sy_q = _resize_max_side(qry_gray, self.max_side, multiple_of=8)

        t0 = torch.from_numpy(r_img).float().div(255.0)[None, None].to(self.device)
        t1 = torch.from_numpy(q_img).float().div(255.0)[None, None].to(self.device)
        with torch.inference_mode():
            out = self.model({"image0": t0, "image1": t1})

        pts0 = out["keypoints0"].detach().cpu().numpy().astype(np.float64)
        pts1 = out["keypoints1"].detach().cpu().numpy().astype(np.float64)
        conf = out["confidence"].detach().cpu().numpy().astype(np.float64)

        pts0[:, 0] *= sx_r
        pts0[:, 1] *= sy_r
        pts1[:, 0] *= sx_q
        pts1[:, 1] *= sy_q
        return _filter_by_mask(pts0, pts1, conf, ref_mask, min_conf=0.25)


class XFeatStarMatcher:
    """Zero-shot lightweight semi-dense matcher (`verlab/accelerated_features` XFeat*)."""

    def __init__(self, repo_or_dir: str = "verlab/accelerated_features",
                 source: str = "github", device: Optional[str] = None,
                 max_side: int = 960, top_k: int = 4096):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_side = max_side
        self.top_k = top_k
        self.xfeat = torch.hub.load(
            repo_or_dir, "XFeat", pretrained=True, source=source, trust_repo=True
        )
        self.xfeat = self.xfeat.to(self.device).eval()

    def match(self, ref_gray: np.ndarray, qry_gray: np.ndarray,
              ref_mask: Optional[np.ndarray] = None) -> MatchOutput:
        r_img, sx_r, sy_r = _resize_max_side(ref_gray, self.max_side, multiple_of=32)
        q_img, sx_q, sy_q = _resize_max_side(qry_gray, self.max_side, multiple_of=32)
        r_rgb = cv2.cvtColor(r_img, cv2.COLOR_GRAY2RGB)
        q_rgb = cv2.cvtColor(q_img, cv2.COLOR_GRAY2RGB)

        with self.torch.inference_mode():
            res = self.xfeat.match_xfeat_star(r_rgb, q_rgb, top_k=self.top_k)

        if isinstance(res, dict):
            pts0, pts1 = res["mkpts0"], res["mkpts1"]
            conf = res.get("scores", np.ones(len(pts0), dtype=np.float64))
        elif len(res) == 3:
            pts0, pts1, conf = res
        else:
            pts0, pts1 = res
            conf = np.ones(len(pts0), dtype=np.float64)

        if hasattr(pts0, "detach"):
            pts0 = pts0.detach().cpu().numpy()
        if hasattr(pts1, "detach"):
            pts1 = pts1.detach().cpu().numpy()
        if hasattr(conf, "detach"):
            conf = conf.detach().cpu().numpy()

        pts0 = np.asarray(pts0, dtype=np.float64).copy()
        pts1 = np.asarray(pts1, dtype=np.float64).copy()
        conf = np.asarray(conf, dtype=np.float64).reshape(-1)
        pts0[:, 0] *= sx_r
        pts0[:, 1] *= sy_r
        pts1[:, 0] *= sx_q
        pts1[:, 1] *= sy_q
        return _filter_by_mask(pts0, pts1, conf, ref_mask, min_conf=0.1)


class OpenCVKeypointMatcher:
    """Offline OpenCV local feature matcher (`akaze` or `sift`) with Lowe ratio test."""

    def __init__(self, method: str = "akaze", max_side: int = 1280, ratio: float = 0.78):
        self.method = method.lower()
        self.max_side = max_side
        self.ratio = ratio
        if self.method == "sift":
            self.detector = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.015)
            self.norm = cv2.NORM_L2
        else:
            self.detector = cv2.AKAZE_create(threshold=0.0004)
            self.norm = cv2.NORM_HAMMING

    def match(self, ref_gray: np.ndarray, qry_gray: np.ndarray,
              ref_mask: Optional[np.ndarray] = None) -> MatchOutput:
        r_img, sx_r, sy_r = _resize_max_side(ref_gray, self.max_side, multiple_of=4)
        q_img, sx_q, sy_q = _resize_max_side(qry_gray, self.max_side, multiple_of=4)
        r_mask_scaled = None
        if ref_mask is not None:
            r_mask_scaled = cv2.resize(ref_mask, (r_img.shape[1], r_img.shape[0]), interpolation=cv2.INTER_NEAREST)

        kp0, des0 = self.detector.detectAndCompute(r_img, r_mask_scaled)
        kp1, des1 = self.detector.detectAndCompute(q_img, None)
        if des0 is None or des1 is None or len(kp0) < 4 or len(kp1) < 4:
            return MatchOutput(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,)))

        bf = cv2.BFMatcher(self.norm)
        knn = bf.knnMatch(des0, des1, k=2)
        pts0, pts1, conf = [], [], []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.ratio * n.distance:
                p0 = kp0[m.queryIdx].pt
                p1 = kp1[m.trainIdx].pt
                pts0.append([p0[0] * sx_r, p0[1] * sy_r])
                pts1.append([p1[0] * sx_q, p1[1] * sy_q])
                conf.append(max(0.05, 1.0 - m.distance / max(n.distance, 1e-6)))
        if not pts0:
            return MatchOutput(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,)))
        return MatchOutput(
            np.asarray(pts0, dtype=np.float64),
            np.asarray(pts1, dtype=np.float64),
            np.asarray(conf, dtype=np.float64),
        )


class EdgeTemplateMatcher:
    """Zero-dependency Multi-Angle Masked Gradient-Magnitude Correlation coarse initializer.
    Designed specifically for textureless/reflective industrial metal parts (TCP1/2/3)
    where interior intensity may saturate (255) while structural edges remain crisp."""

    def __init__(self, coarse_max_side: int = 448, angle_range_deg: float = 8.0, angle_step_deg: float = 1.0):
        self.coarse_max_side = coarse_max_side
        self.angles = np.arange(-angle_range_deg, angle_range_deg + 1e-6, angle_step_deg, dtype=np.float64)

    @staticmethod
    def _grad_mag(gray: np.ndarray) -> np.ndarray:
        blur = cv2.GaussianBlur(gray, (3, 3), 0.8)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        p98 = float(np.percentile(mag, 98.5))
        if p98 > 1e-6:
            mag = np.clip(mag / p98, 0.0, 1.0)
        return mag

    def match(self, ref_gray: np.ndarray, qry_gray: np.ndarray,
              ref_mask: Optional[np.ndarray] = None) -> MatchOutput:
        h_r, w_r = ref_gray.shape[:2]
        h_q, w_q = qry_gray.shape[:2]
        scale = min(1.0, float(self.coarse_max_side) / float(max(h_r, w_r, h_q, w_q)))
        rs_r = cv2.resize(ref_gray, (max(16, round(w_r * scale)), max(16, round(h_r * scale))), interpolation=cv2.INTER_AREA)
        rs_q = cv2.resize(qry_gray, (max(16, round(w_q * scale)), max(16, round(h_q * scale))), interpolation=cv2.INTER_AREA)

        if ref_mask is None:
            mask_s = np.full(rs_r.shape, 255, dtype=np.uint8)
        else:
            mask_s = cv2.resize(ref_mask, (rs_r.shape[1], rs_r.shape[0]), interpolation=cv2.INTER_NEAREST)

        ys, xs = np.nonzero(mask_s > 0)
        if len(xs) == 0:
            return MatchOutput(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,)))

        # Tight bounding crop around the active coplanar mask in template
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        g_ref_full = self._grad_mag(rs_r)
        g_qry_full = self._grad_mag(rs_q)
        patch = g_ref_full[y1:y2, x1:x2]
        pmask = (mask_s[y1:y2, x1:x2] > 0).astype(np.float32)

        ph, pw = patch.shape[:2]
        # Pad query gradient image so template can shift even near ROI borders
        pad_x = max(16, pw // 3)
        pad_y = max(16, ph // 3)
        g_qry_pad = cv2.copyMakeBorder(g_qry_full, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)

        best_score = -1e9
        best_angle = 0.0
        best_loc = (pad_x + x1, pad_y + y1)
        center = (pw * 0.5, ph * 0.5)

        for ang in self.angles:
            rot = cv2.getRotationMatrix2D(center, float(-ang), 1.0)
            r_patch = cv2.warpAffine(patch, rot, (pw, ph), flags=cv2.INTER_LINEAR, borderValue=0.0)
            r_mask = cv2.warpAffine(pmask, rot, (pw, ph), flags=cv2.INTER_NEAREST, borderValue=0.0)
            if g_qry_pad.shape[0] < ph or g_qry_pad.shape[1] < pw:
                continue
            res = cv2.matchTemplate(g_qry_pad, r_patch, cv2.TM_CCORR_NORMED, mask=r_mask)
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > best_score:
                best_score = float(max_val)
                best_angle = float(ang)
                best_loc = max_loc

        # Convert coarse patch transform back to original ROI pixel coordinates
        inv_s = 1.0 / scale
        c_full = np.array([(x1 + pw * 0.5) * inv_s, (y1 + ph * 0.5) * inv_s], dtype=np.float64)
        q_center = np.array([
            (best_loc[0] - pad_x + pw * 0.5) * inv_s,
            (best_loc[1] - pad_y + ph * 0.5) * inv_s,
        ], dtype=np.float64)
        rad = np.deg2rad(best_angle)
        cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
        R = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)
        t = q_center - R @ c_full
        M = np.hstack([R, t[:, None]])

        # Synthesize virtual correspondences on high-gradient mask points for unified downstream interface
        edge_ys, edge_xs = np.nonzero((patch > 0.25) & (pmask > 0))
        if len(edge_xs) > 600:
            idx = np.linspace(0, len(edge_xs) - 1, 600, dtype=int)
            edge_xs, edge_ys = edge_xs[idx], edge_ys[idx]
        pts_ref = np.column_stack([(edge_xs + x1) * inv_s, (edge_ys + y1) * inv_s]).astype(np.float64)
        pts_qry = (pts_ref @ R.T) + t[None, :]
        scores = np.full(len(pts_ref), max(0.1, min(1.0, best_score)), dtype=np.float64)
        return MatchOutput(pts_ref=pts_ref, pts_qry=pts_qry, scores=scores, coarse_matrix=M)


def _filter_by_mask(
    pts_ref: np.ndarray,
    pts_qry: np.ndarray,
    conf: np.ndarray,
    ref_mask: Optional[np.ndarray],
    min_conf: float = 0.2,
) -> MatchOutput:
    keep = conf >= min_conf
    if ref_mask is not None and len(pts_ref) > 0:
        h, w = ref_mask.shape[:2]
        ix = np.clip(np.round(pts_ref[:, 0]).astype(int), 0, w - 1)
        iy = np.clip(np.round(pts_ref[:, 1]).astype(int), 0, h - 1)
        keep &= ref_mask[iy, ix] > 0
    return MatchOutput(pts_ref[keep], pts_qry[keep], conf[keep])


def build_matcher(name: str, **kwargs):
    key = name.lower()
    if key == "loftr":
        return LoFTRMatcher(**kwargs)
    if key in {"xfeat", "xfeat_star"}:
        return XFeatStarMatcher(**kwargs)
    if key in {"akaze", "sift"}:
        return OpenCVKeypointMatcher(method=key, **kwargs)
    if key in {"edge_template", "template"}:
        return EdgeTemplateMatcher(**kwargs)
    raise ValueError(f"Unknown matcher '{name}'. Choose from: loftr, xfeat_star, edge_template, akaze, sift")
