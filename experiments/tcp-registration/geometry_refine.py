"""Stage-2 & Stage-3 Geometric Solvers for Sub-pixel TCP Registration:
- Stage 2: Exact Weighted Kabsch 3-DoF Rigid (`SE(2)`) / 4-DoF Similarity (`Sim(2)`) RANSAC + Huber IRLS
           (avoids 8-DoF Homography distortion on narrow gripper strips).
- Stage 3: Full-Resolution (`4024x3036`) Polarity-Aware 2D Normal-Projected Edge-ICP
           (immune to 255 specular saturation inside metal jaws and aperture sliding along edges)
           plus optional Masked ECC photometric refinement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from matchers import MatchOutput
from template_spec import RegistrationTemplate


@dataclass
class RegistrationResult:
    success: bool
    tcp_full: np.ndarray                # float64 (2,) predicted TCP in full raw image coordinates
    tcp_coarse_full: np.ndarray         # float64 (2,) coarse TCP before Stage-3 Edge-ICP/ECC
    matrix_roi_to_roi: np.ndarray       # float64 (2, 3) mapping template ROI -> query ROI
    angle_deg: float
    scale: float
    num_matches: int
    num_inliers: int
    inlier_rmse_px: float
    edge_icp_used: bool
    edge_icp_inliers: int
    edge_icp_residual_px: float
    message: str = "ok"


def fit_kabsch_2d(
    pts_src: np.ndarray,
    pts_dst: np.ndarray,
    weights: Optional[np.ndarray] = None,
    allow_scale: bool = False,
) -> np.ndarray:
    """Weighted closed-form 2D Rigid (`SE(2)`) or Similarity (`Sim(2)`) solver returning 2x3 matrix."""
    n = len(pts_src)
    if n < 2:
        raise ValueError("Need at least 2 point pairs for 2D rigid/similarity fit")
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w_sum = float(w.sum())
        w = w / w_sum if w_sum > 1e-12 else np.full(n, 1.0 / n, dtype=np.float64)

    mu_s = (w[:, None] * pts_src).sum(axis=0)
    mu_d = (w[:, None] * pts_dst).sum(axis=0)
    xs = pts_src - mu_s
    xd = pts_dst - mu_d

    cov = (xs * w[:, None]).T @ xd
    u, singular, vt = np.linalg.svd(cov)
    det_sign = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    d_mat = np.diag([1.0, det_sign])
    rot = vt.T @ d_mat @ u.T

    if allow_scale:
        denom = float((w * (xs ** 2).sum(axis=1)).sum())
        scale = float(np.trace( np.diag(singular) @ d_mat ) / max(denom, 1e-12))
        scale = float(np.clip(scale, 0.85, 1.15))
    else:
        scale = 1.0

    trans = mu_d - scale * (rot @ mu_s)
    return np.hstack([scale * rot, trans[:, None]])


def solve_rigid_ransac(
    pts_src: np.ndarray,
    pts_dst: np.ndarray,
    scores: Optional[np.ndarray] = None,
    allow_scale: bool = False,
    ransac_thresh: float = 2.5,
    max_iters: int = 800,
    seed: int = 42,
) -> Tuple[Optional[np.ndarray], np.ndarray, float]:
    """RANSAC + Huber IRLS solver for 3-DoF Rigid or 4-DoF Similarity 2D transform."""
    n = len(pts_src)
    if n < 3:
        return None, np.zeros(n, dtype=bool), float("inf")

    scores_w = np.ones(n, dtype=np.float64) if scores is None else np.clip(scores, 1e-3, None)
    probs = scores_w / scores_w.sum()
    rng = np.random.default_rng(seed)

    best_mat = None
    best_inliers = np.zeros(n, dtype=bool)
    best_score = -1.0

    iters = min(max_iters, max(80, n * 3))
    for _ in range(iters):
        idx = rng.choice(n, size=2, replace=False, p=probs)
        if np.linalg.norm(pts_src[idx[0]] - pts_src[idx[1]]) < 5.0:
            continue
        mat = fit_kabsch_2d(pts_src[idx], pts_dst[idx], allow_scale=allow_scale)
        pred = (pts_src @ mat[:, :2].T) + mat[:, 2]
        err = np.linalg.norm(pred - pts_dst, axis=1)
        inl = err <= ransac_thresh
        # Truncated MSAC-like weighted score
        msac = float((scores_w[inl] * (1.0 - (err[inl] / ransac_thresh) ** 2)).sum())
        if msac > best_score and int(inl.sum()) >= 3:
            best_score = msac
            best_inliers = inl
            best_mat = mat

    if best_mat is None:
        return None, best_inliers, float("inf")

    # Polish with 5 rounds of Huber IRLS over inliers
    mat = fit_kabsch_2d(pts_src[best_inliers], pts_dst[best_inliers], scores_w[best_inliers], allow_scale=allow_scale)
    huber_delta = max(0.8, ransac_thresh * 0.5)
    for _ in range(5):
        pred = (pts_src @ mat[:, :2].T) + mat[:, 2]
        err = np.linalg.norm(pred - pts_dst, axis=1)
        inl = err <= ransac_thresh * 1.25
        if int(inl.sum()) < 3:
            break
        e_inl = err[inl]
        huber_w = np.where(e_inl <= huber_delta, 1.0, huber_delta / np.maximum(e_inl, 1e-6))
        mat = fit_kabsch_2d(pts_src[inl], pts_dst[inl], scores_w[inl] * huber_w, allow_scale=allow_scale)
        best_inliers = err <= ransac_thresh

    pred_final = (pts_src[best_inliers] @ mat[:, :2].T) + mat[:, 2]
    rmse = float(np.sqrt(np.mean(np.sum((pred_final - pts_dst[best_inliers]) ** 2, axis=1))))
    return mat, best_inliers, rmse


class PolarityEdgeICPRefiner:
    """Full-resolution Polarity-Aware 2D Normal-Projected Edge-ICP.

    Extracts strong contour points + dark-to-bright unit normals strictly inside the template's
    coplanar mask, then iteratively aligns them along normal lines on the query gradient field
    with 3-point parabolic sub-pixel peak interpolation and Huber IRLS.
    """

    def __init__(self, ref_gray: np.ndarray, coplanar_mask: np.ndarray, max_points: int = 1200):
        # Erode mask slightly by 2 px so artificial mask border cuts do not create fake edges
        eroded = cv2.erode(coplanar_mask, np.ones((5, 5), dtype=np.uint8))
        if np.count_nonzero(eroded) < 100:
            eroded = coplanar_mask

        gx, gy, mag = self._compute_gradients(ref_gray)
        active = mag[eroded > 0]
        if len(active) == 0:
            self.points = np.zeros((0, 2), dtype=np.float64)
            self.normals = np.zeros((0, 2), dtype=np.float64)
            return

        thresh = max(12.0, float(np.percentile(active, 82.0)))
        nms = self._directional_nms(gx, gy, mag) & (eroded > 0) & (mag >= thresh)
        ys, xs = np.nonzero(nms)
        if len(xs) == 0:
            self.points = np.zeros((0, 2), dtype=np.float64)
            self.normals = np.zeros((0, 2), dtype=np.float64)
            return

        # Balance horizontal-normal edges (locks X) and vertical-normal edges (locks Y / solves aperture problem!)
        nx_all = gx[ys, xs] / mag[ys, xs]
        ny_all = gy[ys, xs] / mag[ys, xs]
        strength = mag[ys, xs]

        horiz_idx = np.where(np.abs(nx_all) >= np.abs(ny_all))[0]
        vert_idx = np.where(np.abs(ny_all) > np.abs(nx_all))[0]

        half = max_points // 2
        sel_h = horiz_idx[np.argsort(strength[horiz_idx])[::-1][:half]]
        sel_v = vert_idx[np.argsort(strength[vert_idx])[::-1][:half]]
        sel = np.concatenate([sel_h, sel_v])

        self.points = np.column_stack([xs[sel], ys[sel]]).astype(np.float64)
        self.normals = np.column_stack([nx_all[sel], ny_all[sel]]).astype(np.float64)

    @staticmethod
    def _compute_gradients(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        smooth = cv2.GaussianBlur(gray, (5, 5), 1.0)
        gx = cv2.Scharr(smooth, cv2.CV_32F, 1, 0) / 16.0
        gy = cv2.Scharr(smooth, cv2.CV_32F, 0, 1) / 16.0
        mag = cv2.magnitude(gx, gy)
        return gx, gy, mag

    @staticmethod
    def _directional_nms(gx: np.ndarray, gy: np.ndarray, mag: np.ndarray) -> np.ndarray:
        h, w = mag.shape[:2]
        nx = gx / np.maximum(mag, 1e-6)
        ny = gy / np.maximum(mag, 1e-6)
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        m_plus = cv2.remap(mag, grid_x + nx, grid_y + ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        m_minus = cv2.remap(mag, grid_x - nx, grid_y - ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return (mag >= m_plus) & (mag >= m_minus)

    def refine(
        self,
        qry_gray: np.ndarray,
        init_matrix: np.ndarray,
        radii: Tuple[int, ...] = (12, 10, 8, 6, 5, 4, 3, 3, 2),
        min_grad_response: float = 10.0,
        allow_scale: bool = False,
    ) -> Tuple[np.ndarray, int, float]:
        """Refine 2x3 transform on qry_gray. Returns (refined_2x3, num_inliers, median_abs_residual_px)."""
        if len(self.points) < 20:
            return init_matrix, 0, float("inf")

        gx_q, gy_q, _ = self._compute_gradients(qry_gray)
        hq, wq = qry_gray.shape[:2]

        # Extract scale & pure rotation from init_matrix
        lin = init_matrix[:, :2].astype(np.float64)
        scale = float(np.sqrt(0.5 * np.sum(lin ** 2)))
        rot = lin / max(scale, 1e-9)
        trans = init_matrix[:, 2].astype(np.float64).copy()

        last_inliers = 0
        last_res = float("inf")

        for radius in radii:
            q_pts = scale * (self.points @ rot.T) + trans[None, :]
            q_nrm = self.normals @ rot.T

            # Discard points falling near or outside query ROI borders
            inside = (
                (q_pts[:, 0] >= radius + 2)
                & (q_pts[:, 0] < wq - radius - 2)
                & (q_pts[:, 1] >= radius + 2)
                & (q_pts[:, 1] < hq - radius - 2)
            )
            if int(inside.sum()) < 20:
                break

            pts_in = q_pts[inside]
            nrm_in = q_nrm[inside]
            steps = np.arange(-radius, radius + 1, dtype=np.float32)  # (S,)

            # Sample 1D profile along normal line: shape (M, S)
            sample_x = pts_in[:, 0:1].astype(np.float32) + nrm_in[:, 0:1].astype(np.float32) * steps[None, :]
            sample_y = pts_in[:, 1:2].astype(np.float32) + nrm_in[:, 1:2].astype(np.float32) * steps[None, :]
            sgx = cv2.remap(gx_q, sample_x, sample_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            sgy = cv2.remap(gy_q, sample_x, sample_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

            # Polarity-aware directional gradient projection
            prof = sgx * nrm_in[:, 0:1].astype(np.float32) + sgy * nrm_in[:, 1:2].astype(np.float32)
            best_idx = np.argmax(prof, axis=1)
            peak_val = prof[np.arange(len(prof)), best_idx]

            valid = (best_idx > 0) & (best_idx < len(steps) - 1) & (peak_val >= min_grad_response)
            if int(valid.sum()) < 16:
                break

            vi = np.where(valid)[0]
            bi = best_idx[vi]
            f_m1 = prof[vi, bi - 1].astype(np.float64)
            f_0 = prof[vi, bi].astype(np.float64)
            f_p1 = prof[vi, bi + 1].astype(np.float64)
            denom = 2.0 * (f_m1 - 2.0 * f_0 + f_p1)
            sub = np.where(np.abs(denom) > 1e-6, (f_m1 - f_p1) / denom, 0.0)
            sub = np.clip(sub, -0.5, 0.5)
            lam = steps[bi].astype(np.float64) + sub  # sub-pixel signed normal residual

            p_v = pts_in[vi]
            n_v = nrm_in[vi]
            centroid = p_v.mean(axis=0)
            rel = p_v - centroid[None, :]

            if allow_scale:
                # Linearized Sim(2) normal equation: [ -nx*dy + ny*dx, nx, ny, nx*dx + ny*dy ] @ [dtheta, dtx, dty, dlog_s]^T = lam
                a_mat = np.column_stack([
                    -n_v[:, 0] * rel[:, 1] + n_v[:, 1] * rel[:, 0],
                    n_v[:, 0],
                    n_v[:, 1],
                    n_v[:, 0] * rel[:, 0] + n_v[:, 1] * rel[:, 1],
                ])
                reg_diag = np.diag([1e-6, 1e-6, 1e-6, 1e-4])
            else:
                # Linearized SE(2) normal equation: [ -nx*dy + ny*dx, nx, ny ] @ [dtheta, dtx, dty]^T = lam
                a_mat = np.column_stack([
                    -n_v[:, 0] * rel[:, 1] + n_v[:, 1] * rel[:, 0],
                    n_v[:, 0],
                    n_v[:, 1],
                ])
                reg_diag = np.diag([1e-6, 1e-6, 1e-6])

            # 2-pass Huber IRLS to reject occluded/overexposed boundary outliers (e.g. TCP3 bottom-left)
            huber_k = max(0.6, radius * 0.35)
            w = np.clip(f_0 / np.percentile(f_0, 90), 0.2, 1.5)
            delta = np.zeros(a_mat.shape[1], dtype=np.float64)
            for _ in range(2):
                res = lam - a_mat @ delta
                hw = np.where(np.abs(res) <= huber_k, 1.0, huber_k / np.maximum(np.abs(res), 1e-6))
                ww = w * hw
                ata = (a_mat * ww[:, None]).T @ a_mat + reg_diag
                atb = (a_mat * ww[:, None]).T @ lam
                delta = np.linalg.solve(ata, atb)

            dtheta, dtx, dty = float(delta[0]), float(delta[1]), float(delta[2])
            dtheta = float(np.clip(dtheta, np.deg2rad(-3.0), np.deg2rad(3.0)))
            ds = float(np.exp(np.clip(delta[3], -0.05, 0.05))) if allow_scale else 1.0
            c, s = float(np.cos(dtheta)), float(np.sin(dtheta))
            d_rot = np.array([[c, -s], [s, c]], dtype=np.float64)

            scale = float(np.clip(scale * ds, 0.85, 1.15))
            rot = d_rot @ rot
            trans = ds * (d_rot @ (trans - centroid)) + centroid + np.array([dtx, dty], dtype=np.float64)
            final_res = np.abs(lam - a_mat @ delta)
            last_inliers = int((final_res <= 1.5).sum())
            last_res = float(np.median(final_res))
            if abs(dtheta) < 1e-5 and math.hypot(dtx, dty) < 0.01 and abs(ds - 1.0) < 1e-4 and radius <= 3:
                break

        refined = np.hstack([scale * rot, trans[:, None]])
        return refined, last_inliers, last_res


import math


def refine_masked_ecc(
    ref_gray: np.ndarray,
    qry_gray: np.ndarray,
    coplanar_mask: np.ndarray,
    init_matrix_ref_to_qry: np.ndarray,
    max_iters: int = 30,
) -> np.ndarray:
    """Optional photometric Enhanced Correlation Coefficient (ECC) refinement inside coplanar_mask."""
    # cv2.findTransformECC warps inputImage -> templateImage (inverse warp), so invert 2x3 matrix
    m_3x3 = np.vstack([init_matrix_ref_to_qry, [0.0, 0.0, 1.0]])
    warp = m_3x3[:2, :].astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iters, 1e-4)
    try:
        # With WARP_INVERSE_MAP, OpenCV maps template (ref_gray) pixels -> input (qry_gray) via warp!
        cv2.findTransformECC(
            templateImage=ref_gray,
            inputImage=qry_gray,
            warpMatrix=warp,
            motionType=cv2.MOTION_EUCLIDEAN,
            criteria=criteria,
            inputMask=coplanar_mask,
            gaussFiltSize=5,
        )
        return warp.astype(np.float64)
    except cv2.error:
        return init_matrix_ref_to_qry


class TemplateRegistrar:
    """Complete Single-Template Registration Engine (Coarse Matcher -> Rigid RANSAC -> Edge-ICP)."""

    def __init__(
        self,
        template: RegistrationTemplate,
        matcher,
        allow_scale: bool = False,
        ransac_thresh: float = 2.5,
        refine_mode: str = "edge_icp",
        split_jaw_mode: bool = False,
        z_parallax_kappa: Optional[float] = None,
    ):
        self.template = template
        self.matcher = matcher
        self.allow_scale = allow_scale
        self.ransac_thresh = ransac_thresh
        self.refine_mode = refine_mode.lower()
        self.split_jaw_mode = split_jaw_mode and bool(template.split_parts)
        self.z_parallax_kappa = (
            float(z_parallax_kappa) if z_parallax_kappa is not None else float(template.z_parallax_kappa)
        )
        self.edge_refiner = PolarityEdgeICPRefiner(template.roi_gray, template.coplanar_mask_roi)
        self.part_edge_refiners = (
            [PolarityEdgeICPRefiner(template.roi_gray, p.mask_roi, max_points=700) for p in template.split_parts]
            if self.split_jaw_mode and template.split_parts
            else []
        )

    def _project_point_full(
        self,
        mat_roi_to_roi: np.ndarray,
        q_offset: np.ndarray,
        pt_ref_roi: np.ndarray,
        optical_center: np.ndarray,
    ) -> np.ndarray:
        """Map a reference point in template ROI to query full-image coordinates,
        accounting for 3D step-height parallax kappa = dZ / Z_tip when non-zero."""
        kappa = self.z_parallax_kappa
        if abs(kappa) < 1e-9:
            return (mat_roi_to_roi[:, :2] @ pt_ref_roi) + mat_roi_to_roi[:, 2] + q_offset

        ref_offset = np.array(self.template.roi_xyxy[:2], dtype=np.float64)
        p_tip_ref_full = pt_ref_roi + ref_offset
        p_surf_ref_full = optical_center + (p_tip_ref_full - optical_center) / (1.0 + kappa)
        p_surf_ref_roi = p_surf_ref_full - ref_offset
        p_surf_qry_full = (mat_roi_to_roi[:, :2] @ p_surf_ref_roi) + mat_roi_to_roi[:, 2] + q_offset
        return optical_center + (1.0 + kappa) * (p_surf_qry_full - optical_center)

    def _register_single_mask(
        self,
        qry_roi: np.ndarray,
        match_out: MatchOutput,
        mask_roi: np.ndarray,
        edge_refiner: PolarityEdgeICPRefiner,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, float, int, float]:
        # Filter match_out to mask_roi
        pts0, pts1, conf = match_out.pts_ref, match_out.pts_qry, match_out.scores
        if len(pts0) > 0:
            h, w = mask_roi.shape[:2]
            ix = np.clip(np.round(pts0[:, 0]).astype(int), 0, w - 1)
            iy = np.clip(np.round(pts0[:, 1]).astype(int), 0, h - 1)
            keep = mask_roi[iy, ix] > 0
            pts0, pts1, conf = pts0[keep], pts1[keep], conf[keep]

        if match_out.coarse_matrix is not None and len(pts0) < 6:
            coarse_mat = match_out.coarse_matrix.copy()
            n_inl, rmse = len(pts0), 0.0
        else:
            coarse_mat, inl_mask, rmse = solve_rigid_ransac(
                pts0, pts1, conf, allow_scale=self.allow_scale, ransac_thresh=self.ransac_thresh
            )
            n_inl = int(inl_mask.sum())
            if coarse_mat is None and match_out.coarse_matrix is not None:
                coarse_mat = match_out.coarse_matrix.copy()
                rmse = 0.0

        if coarse_mat is None:
            return None, None, 0, float("inf"), 0, float("inf")

        refined_mat = coarse_mat.copy()
        icp_inl, icp_res = 0, float("inf")
        if self.refine_mode == "edge_icp":
            refined_mat, icp_inl, icp_res = edge_refiner.refine(qry_roi, coarse_mat, allow_scale=self.allow_scale)
        elif self.refine_mode == "ecc":
            refined_mat = refine_masked_ecc(self.template.roi_gray, qry_roi, mask_roi, coarse_mat)

        return coarse_mat, refined_mat, n_inl, rmse, icp_inl, icp_res

    def register(
        self,
        qry_full_gray: np.ndarray,
        qry_roi_xyxy: Optional[Tuple[int, int, int, int]] = None,
    ) -> RegistrationResult:
        if qry_roi_xyxy is None:
            qry_roi_xyxy = self.template.roi_xyxy
        ql, qt, qr, qb = qry_roi_xyxy
        ql, qt = max(0, ql), max(0, qt)
        qr, qb = min(qry_full_gray.shape[1], qr), min(qry_full_gray.shape[0], qb)
        qry_roi = qry_full_gray[qt:qb, ql:qr]
        q_offset = np.array([ql, qt], dtype=np.float64)
        opt_center = np.array([qry_full_gray.shape[1] * 0.5, qry_full_gray.shape[0] * 0.5], dtype=np.float64)

        match_out = self.matcher.match(self.template.roi_gray, qry_roi, ref_mask=self.template.coplanar_mask_roi)

        if self.split_jaw_mode and self.template.split_parts and len(self.part_edge_refiners) == 2:
            coarse_anchors, refined_anchors = [], []
            total_inl, max_rmse, total_icp_inl, max_icp_res = 0, 0.0, 0, 0.0
            last_mat = None
            for part, refiner in zip(self.template.split_parts, self.part_edge_refiners):
                c_mat, r_mat, ninl, rmse, icp_inl, icp_res = self._register_single_mask(
                    qry_roi, match_out, part.mask_roi, refiner
                )
                if c_mat is None or r_mat is None:
                    return RegistrationResult(
                        False, np.zeros(2), np.zeros(2), np.eye(2, 3), 0.0, 1.0,
                        len(match_out.pts_ref), total_inl, float("inf"), False, 0, float("inf"),
                        message=f"Failed to register split part {part.name}",
                    )
                coarse_anchors.append(self._project_point_full(c_mat, q_offset, part.anchor_roi, opt_center))
                refined_anchors.append(self._project_point_full(r_mat, q_offset, part.anchor_roi, opt_center))
                total_inl += ninl
                max_rmse = max(max_rmse, rmse)
                total_icp_inl += icp_inl
                max_icp_res = max(max_icp_res, icp_res if np.isfinite(icp_res) else 0.0)
                last_mat = r_mat

            tcp_coarse = 0.5 * (coarse_anchors[0] + coarse_anchors[1])
            tcp_final = 0.5 * (refined_anchors[0] + refined_anchors[1])
            lin = last_mat[:, :2]
            scale = float(np.sqrt(0.5 * np.sum(lin ** 2)))
            ang = float(np.rad2deg(np.arctan2(lin[1, 0], lin[0, 0])))
            return RegistrationResult(
                True, tcp_final, tcp_coarse, last_mat, ang, scale,
                len(match_out.pts_ref), total_inl, max_rmse,
                self.refine_mode == "edge_icp", total_icp_inl, max_icp_res,
            )

        c_mat, r_mat, ninl, rmse, icp_inl, icp_res = self._register_single_mask(
            qry_roi, match_out, self.template.coplanar_mask_roi, self.edge_refiner
        )
        if c_mat is None or r_mat is None:
            return RegistrationResult(
                False, np.zeros(2), np.zeros(2), np.eye(2, 3), 0.0, 1.0,
                len(match_out.pts_ref), 0, float("inf"), False, 0, float("inf"),
                message="Insufficient inliers for rigid transform",
            )

        tcp_coarse = self._project_point_full(c_mat, q_offset, self.template.tcp_roi, opt_center)
        tcp_final = self._project_point_full(r_mat, q_offset, self.template.tcp_roi, opt_center)
        lin = r_mat[:, :2]
        scale = float(np.sqrt(0.5 * np.sum(lin ** 2)))
        ang = float(np.rad2deg(np.arctan2(lin[1, 0], lin[0, 0])))
        return RegistrationResult(
            True, tcp_final, tcp_coarse, r_mat, ang, scale,
            len(match_out.pts_ref), ninl, rmse,
            self.refine_mode == "edge_icp", icp_inl, icp_res,
        )
