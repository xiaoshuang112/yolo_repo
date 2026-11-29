#pragma once
// Single-header C++17 + OpenCV implementation of Zero-Training Single-Template TCP Registration:
//   Stage 1: Multi-Angle Masked Gradient-Magnitude Coarse Search (immune to linear brightness gain)
//   Stage 2: Full-Resolution Polarity-Aware 2D Normal-Projected Edge-ICP (Huber IRLS on SE(2))
//   Stage 3: Exact Pinhole 3D Step-Height Parallax Compensation (kappa = dZ / Z_tip)
//
// Zero external dependencies beyond OpenCV (core + imgproc). Compatible with MSVC (Windows) & GCC/Clang.

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace tcp_reg {

struct TemplateConfig {
    cv::Rect search_roi;                      // Reference search_roi in full camera coordinates
    cv::Point2d tcp_full;                     // Reference TCP (u_ref, v_ref) in full camera coordinates
    std::vector<cv::Rect> coplanar_rects_full;// Coplanar foreground rectangles in full camera coordinates
    cv::Mat custom_mask_roi;                  // Optional custom uint8 mask in search_roi space (overrides rects)
    double z_parallax_kappa = 0.0;            // Step-height parallax factor dZ / Z_tip (e.g. 0.0185 for TCP2)
    bool allow_scale = true;                  // Enable 4-DoF Sim(2) scale refinement for Z-height poses (e.g. P10)
    double angle_range_deg = 6.0;             // Coarse angular search range [-angle_range_deg, +angle_range_deg]
    double angle_step_deg = 1.0;              // Coarse angular step in degrees
    int coarse_max_side = 192;                // Max side for Stage-1 coarse search (Stage-2 refines at 1x full res)
};

struct RegistrationResult {
    bool success = false;
    cv::Point2d tcp_full{0.0, 0.0};
    cv::Point2d tcp_coarse_full{0.0, 0.0};
    cv::Matx23d matrix_roi_to_roi = cv::Matx23d::eye();
    double angle_deg = 0.0;
    double scale = 1.0;
    double coarse_score = 0.0;
    int icp_inliers = 0;
    double icp_median_residual_px = 1e9;
};

class TcpEdgeIcpRegistrar {
public:
    TcpEdgeIcpRegistrar(const cv::Mat& template_full_gray, const TemplateConfig& cfg, int max_edge_points = 1200)
        : cfg_(cfg) {
        CV_Assert(!template_full_gray.empty() && template_full_gray.type() == CV_8UC1);
        cv::Rect img_bounds(0, 0, template_full_gray.cols, template_full_gray.rows);
        roi_ref_ = cfg_.search_roi & img_bounds;
        if (roi_ref_.width <= 16 || roi_ref_.height <= 16) {
            throw std::invalid_argument("Invalid template search_roi");
        }

        ref_roi_gray_ = template_full_gray(roi_ref_).clone();
        tcp_ref_roi_ = cv::Point2d(cfg_.tcp_full.x - roi_ref_.x, cfg_.tcp_full.y - roi_ref_.y);

        if (!cfg_.custom_mask_roi.empty()) {
            CV_Assert(cfg_.custom_mask_roi.size() == ref_roi_gray_.size() && cfg_.custom_mask_roi.type() == CV_8UC1);
            coplanar_mask_roi_ = cfg_.custom_mask_roi.clone();
        } else if (!cfg_.coplanar_rects_full.empty()) {
            coplanar_mask_roi_ = cv::Mat::zeros(ref_roi_gray_.size(), CV_8UC1);
            for (const auto& r_full : cfg_.coplanar_rects_full) {
                cv::Rect r_local(r_full.x - roi_ref_.x, r_full.y - roi_ref_.y, r_full.width, r_full.height);
                r_local &= cv::Rect(0, 0, roi_ref_.width, roi_ref_.height);
                if (r_local.area() > 0) {
                    coplanar_mask_roi_(r_local).setTo(255);
                }
            }
        } else {
            coplanar_mask_roi_ = cv::Mat(ref_roi_gray_.size(), CV_8UC1, cv::Scalar(255));
        }

        buildTemplateEdges(max_edge_points);
        buildCoarsePatch();
    }

    RegistrationResult registerQuery(const cv::Mat& query_full_gray, const cv::Rect& query_search_roi) const {
        CV_Assert(!query_full_gray.empty() && query_full_gray.type() == CV_8UC1);
        RegistrationResult out;

        cv::Rect q_roi = query_search_roi & cv::Rect(0, 0, query_full_gray.cols, query_full_gray.rows);
        if (q_roi.width <= 16 || q_roi.height <= 16 || edge_pts_.size() < 20) {
            return out;
        }

        cv::Mat qry_roi_gray = query_full_gray(q_roi);
        double coarse_score = 0.0;
        cv::Matx23d coarse_mat = matchCoarseGradientTemplate(qry_roi_gray, coarse_score);

        int icp_inliers = 0;
        double icp_med_res = 1e9;
        cv::Matx23d refined_mat = refinePolarityEdgeIcp(qry_roi_gray, coarse_mat, icp_inliers, icp_med_res);

        cv::Point2d q_offset(static_cast<double>(q_roi.x), static_cast<double>(q_roi.y));
        cv::Point2d opt_center(query_full_gray.cols * 0.5, query_full_gray.rows * 0.5);

        out.success = (icp_inliers >= 20);
        out.tcp_coarse_full = projectPointFull(coarse_mat, q_offset, tcp_ref_roi_, opt_center);
        out.tcp_full = projectPointFull(refined_mat, q_offset, tcp_ref_roi_, opt_center);
        out.matrix_roi_to_roi = refined_mat;
        out.scale = std::hypot(refined_mat(0, 0), refined_mat(1, 0));
        out.angle_deg = std::atan2(refined_mat(1, 0), refined_mat(0, 0)) * (180.0 / CV_PI);
        out.coarse_score = coarse_score;
        out.icp_inliers = icp_inliers;
        out.icp_median_residual_px = icp_med_res;
        return out;
    }

private:
    struct EdgeSample {
        double x, y;
        double nx, ny;
        float strength;
    };

    TemplateConfig cfg_;
    cv::Rect roi_ref_;
    cv::Mat ref_roi_gray_;
    cv::Mat coplanar_mask_roi_;
    cv::Point2d tcp_ref_roi_;
    std::vector<EdgeSample> edge_pts_;

    // Precomputed Stage-1 coarse template data
    double coarse_scale_ = 1.0;
    cv::Rect coarse_mask_bbox_;
    cv::Mat coarse_patch_grad_;
    cv::Mat coarse_patch_mask_f32_;

    static void computeScharrGradients(const cv::Mat& gray, cv::Mat& gx, cv::Mat& gy, cv::Mat& mag) {
        cv::Mat smooth;
        cv::GaussianBlur(gray, smooth, cv::Size(5, 5), 1.0);
        cv::Scharr(smooth, gx, CV_32F, 1, 0, 1.0 / 16.0);
        cv::Scharr(smooth, gy, CV_32F, 0, 1, 1.0 / 16.0);
        cv::magnitude(gx, gy, mag);
    }

    static cv::Mat computeNormalizedGradMag(const cv::Mat& gray) {
        cv::Mat blur, gx, gy, mag;
        cv::GaussianBlur(gray, blur, cv::Size(3, 3), 0.8);
        cv::Sobel(blur, gx, CV_32F, 1, 0, 3);
        cv::Sobel(blur, gy, CV_32F, 0, 1, 3);
        cv::magnitude(gx, gy, mag);

        std::vector<float> vals;
        vals.assign(reinterpret_cast<const float*>(mag.datastart), reinterpret_cast<const float*>(mag.dataend));
        if (!vals.empty()) {
            size_t idx = static_cast<size_t>(0.985 * (vals.size() - 1));
            std::nth_element(vals.begin(), vals.begin() + idx, vals.end());
            float p98 = vals[idx];
            if (p98 > 1e-6f) {
                mag /= p98;
                cv::threshold(mag, mag, 1.0, 1.0, cv::THRESH_TRUNC);
            }
        }
        return mag;
    }

    static float sampleBilinear(const cv::Mat& img_f32, float x, float y) {
        int x0 = static_cast<int>(std::floor(x));
        int y0 = static_cast<int>(std::floor(y));
        int x1 = std::min(x0 + 1, img_f32.cols - 1);
        int y1 = std::min(y0 + 1, img_f32.rows - 1);
        x0 = std::clamp(x0, 0, img_f32.cols - 1);
        y0 = std::clamp(y0, 0, img_f32.rows - 1);
        float fx = x - static_cast<float>(x0);
        float fy = y - static_cast<float>(y0);
        const float* r0 = img_f32.ptr<float>(y0);
        const float* r1 = img_f32.ptr<float>(y1);
        float v0 = r0[x0] * (1.0f - fx) + r0[x1] * fx;
        float v1 = r1[x0] * (1.0f - fx) + r1[x1] * fx;
        return v0 * (1.0f - fy) + v1 * fy;
    }

    void buildTemplateEdges(int max_points) {
        cv::Mat eroded;
        cv::erode(coplanar_mask_roi_, eroded, cv::Mat::ones(5, 5, CV_8UC1));
        if (cv::countNonZero(eroded) < 100) {
            eroded = coplanar_mask_roi_;
        }

        cv::Mat gx, gy, mag;
        computeScharrGradients(ref_roi_gray_, gx, gy, mag);

        std::vector<float> active_mags;
        active_mags.reserve(cv::countNonZero(eroded));
        for (int y = 1; y < mag.rows - 1; ++y) {
            const uchar* m_row = eroded.ptr<uchar>(y);
            const float* g_row = mag.ptr<float>(y);
            for (int x = 1; x < mag.cols - 1; ++x) {
                if (m_row[x] > 0) active_mags.push_back(g_row[x]);
            }
        }
        if (active_mags.empty()) return;

        size_t q_idx = static_cast<size_t>(0.82 * (active_mags.size() - 1));
        std::nth_element(active_mags.begin(), active_mags.begin() + q_idx, active_mags.end());
        float thresh = std::max(12.0f, active_mags[q_idx]);

        std::vector<EdgeSample> horiz, vert;
        for (int y = 2; y < mag.rows - 2; ++y) {
            const uchar* m_row = eroded.ptr<uchar>(y);
            const float* gx_row = gx.ptr<float>(y);
            const float* gy_row = gy.ptr<float>(y);
            const float* mg_row = mag.ptr<float>(y);
            for (int x = 2; x < mag.cols - 2; ++x) {
                float m = mg_row[x];
                if (m_row[x] == 0 || m < thresh) continue;
                float nx = gx_row[x] / m;
                float ny = gy_row[x] / m;
                float m_plus = sampleBilinear(mag, x + nx, y + ny);
                float m_minus = sampleBilinear(mag, x - nx, y - ny);
                if (m >= m_plus && m >= m_minus) {
                    EdgeSample s{static_cast<double>(x), static_cast<double>(y), nx, ny, m};
                    if (std::abs(nx) >= std::abs(ny)) horiz.push_back(s);
                    else vert.push_back(s);
                }
            }
        }

        auto by_strength = [](const EdgeSample& a, const EdgeSample& b) { return a.strength > b.strength; };
        std::sort(horiz.begin(), horiz.end(), by_strength);
        std::sort(vert.begin(), vert.end(), by_strength);

        size_t half = static_cast<size_t>(max_points / 2);
        if (horiz.size() > half) horiz.resize(half);
        if (vert.size() > half) vert.resize(half);

        edge_pts_.clear();
        edge_pts_.reserve(horiz.size() + vert.size());
        edge_pts_.insert(edge_pts_.end(), horiz.begin(), horiz.end());
        edge_pts_.insert(edge_pts_.end(), vert.begin(), vert.end());
    }

    void buildCoarsePatch() {
        int max_dim = std::max(ref_roi_gray_.rows, ref_roi_gray_.cols);
        coarse_scale_ = std::min(1.0, static_cast<double>(cfg_.coarse_max_side) / static_cast<double>(max_dim));
        cv::Size sz(std::max(16, static_cast<int>(std::round(ref_roi_gray_.cols * coarse_scale_))),
                    std::max(16, static_cast<int>(std::round(ref_roi_gray_.rows * coarse_scale_))));

        cv::Mat rs_r, mask_s;
        cv::resize(ref_roi_gray_, rs_r, sz, 0, 0, cv::INTER_AREA);
        cv::resize(coplanar_mask_roi_, mask_s, sz, 0, 0, cv::INTER_NEAREST);

        coarse_mask_bbox_ = cv::boundingRect(mask_s);
        cv::Mat g_ref = computeNormalizedGradMag(rs_r);
        coarse_patch_grad_ = g_ref(coarse_mask_bbox_).clone();

        cv::Mat bin_mask = (mask_s(coarse_mask_bbox_) > 0);
        bin_mask.convertTo(coarse_patch_mask_f32_, CV_32F, 1.0 / 255.0);
    }

    cv::Matx23d matchCoarseGradientTemplate(const cv::Mat& qry_roi_gray, double& best_score) const {
        cv::Size sz(std::max(16, static_cast<int>(std::round(qry_roi_gray.cols * coarse_scale_))),
                    std::max(16, static_cast<int>(std::round(qry_roi_gray.rows * coarse_scale_))));
        cv::Mat rs_q;
        cv::resize(qry_roi_gray, rs_q, sz, 0, 0, cv::INTER_AREA);
        cv::Mat g_qry = computeNormalizedGradMag(rs_q);

        int pw = coarse_patch_grad_.cols;
        int ph = coarse_patch_grad_.rows;
        int pad_x = std::max(16, pw / 3);
        int pad_y = std::max(16, ph / 3);
        cv::Mat g_qry_pad, g_qry_sq_pad;
        cv::copyMakeBorder(g_qry, g_qry_pad, pad_y, pad_y, pad_x, pad_x, cv::BORDER_CONSTANT, cv::Scalar(0.0f));
        cv::multiply(g_qry_pad, g_qry_pad, g_qry_sq_pad);

        best_score = -1e9;
        double best_ang = 0.0;
        cv::Point best_loc(pad_x + coarse_mask_bbox_.x, pad_y + coarse_mask_bbox_.y);
        cv::Point2f center(pw * 0.5f, ph * 0.5f);

        for (double ang = -cfg_.angle_range_deg; ang <= cfg_.angle_range_deg + 1e-6; ang += cfg_.angle_step_deg) {
            cv::Mat rot = cv::getRotationMatrix2D(center, -ang, 1.0);
            cv::Mat r_patch, r_mask, pm, num, q_energy;
            cv::warpAffine(coarse_patch_grad_, r_patch, rot, cv::Size(pw, ph), cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0.0);
            cv::warpAffine(coarse_patch_mask_f32_, r_mask, rot, cv::Size(pw, ph), cv::INTER_NEAREST, cv::BORDER_CONSTANT, 0.0);
            if (g_qry_pad.rows < ph || g_qry_pad.cols < pw) continue;

            // Exact FFT-accelerated masked normalized cross-correlation:
            // NCC(x,y) = sum(pm * Q) / sqrt(sum(pm^2) * sum(r_mask * Q^2))
            cv::multiply(r_patch, r_mask, pm);
            double p_norm = cv::norm(pm, cv::NORM_L2);
            if (p_norm < 1e-6) continue;

            cv::matchTemplate(g_qry_pad, pm, num, cv::TM_CCORR);
            cv::matchTemplate(g_qry_sq_pad, r_mask, q_energy, cv::TM_CCORR);
            cv::max(q_energy, 1e-8f, q_energy);
            cv::sqrt(q_energy, q_energy);
            cv::Mat res = num / (static_cast<float>(p_norm) * q_energy);

            double max_val = -1e9;
            cv::Point max_loc;
            cv::patchNaNs(res, -1.0);
            cv::minMaxLoc(res, nullptr, &max_val, nullptr, &max_loc);
            if (max_val > best_score) {
                best_score = max_val;
                best_ang = ang;
                best_loc = max_loc;
            }
        }

        double inv_s = 1.0 / coarse_scale_;
        cv::Point2d c_full((coarse_mask_bbox_.x + pw * 0.5) * inv_s,
                           (coarse_mask_bbox_.y + ph * 0.5) * inv_s);
        cv::Point2d q_center((best_loc.x - pad_x + pw * 0.5) * inv_s,
                             (best_loc.y - pad_y + ph * 0.5) * inv_s);
        double rad = best_ang * (CV_PI / 180.0);
        double ca = std::cos(rad), sa = std::sin(rad);
        double tx = q_center.x - (ca * c_full.x - sa * c_full.y);
        double ty = q_center.y - (sa * c_full.x + ca * c_full.y);
        return cv::Matx23d(ca, -sa, tx, sa, ca, ty);
    }

    cv::Matx23d refinePolarityEdgeIcp(
        const cv::Mat& qry_roi_gray,
        const cv::Matx23d& init_mat,
        int& out_inliers,
        double& out_median_res
    ) const {
        cv::Mat gx_q, gy_q, mag_q;
        computeScharrGradients(qry_roi_gray, gx_q, gy_q, mag_q);
        const int hq = qry_roi_gray.rows;
        const int wq = qry_roi_gray.cols;

        double scale = std::hypot(init_mat(0, 0), init_mat(1, 0));
        if (scale < 1e-6) scale = 1.0;
        cv::Matx22d rot(
            init_mat(0, 0) / scale, init_mat(0, 1) / scale,
            init_mat(1, 0) / scale, init_mat(1, 1) / scale
        );
        cv::Vec2d trans(init_mat(0, 2), init_mat(1, 2));

        const int radii[] = {12, 10, 8, 6, 5, 4, 3, 3, 2};
        const float min_grad = 10.0f;

        out_inliers = 0;
        out_median_res = 1e9;

        struct Obs {
            double px, py, nx, ny, lam, peak;
        };
        std::vector<Obs> obs;
        obs.reserve(edge_pts_.size());
        std::vector<float> profile;

        for (int radius : radii) {
            obs.clear();
            int span = 2 * radius + 1;
            profile.resize(span);

            for (const auto& ep : edge_pts_) {
                double qx = scale * (rot(0, 0) * ep.x + rot(0, 1) * ep.y) + trans[0];
                double qy = scale * (rot(1, 0) * ep.x + rot(1, 1) * ep.y) + trans[1];
                if (qx < radius + 2 || qx >= wq - radius - 2 || qy < radius + 2 || qy >= hq - radius - 2) {
                    continue;
                }
                double nx = rot(0, 0) * ep.nx + rot(0, 1) * ep.ny;
                double ny = rot(1, 0) * ep.nx + rot(1, 1) * ep.ny;

                int best_idx = 0;
                float best_val = -1e9f;
                for (int s = -radius; s <= radius; ++s) {
                    float sx = static_cast<float>(qx + nx * s);
                    float sy = static_cast<float>(qy + ny * s);
                    float sgx = sampleBilinear(gx_q, sx, sy);
                    float sgy = sampleBilinear(gy_q, sx, sy);
                    float val = sgx * static_cast<float>(nx) + sgy * static_cast<float>(ny);
                    profile[s + radius] = val;
                    if (val > best_val) {
                        best_val = val;
                        best_idx = s + radius;
                    }
                }

                if (best_idx > 0 && best_idx < span - 1 && best_val >= min_grad) {
                    double fm1 = profile[best_idx - 1];
                    double f0 = profile[best_idx];
                    double fp1 = profile[best_idx + 1];
                    double denom = 2.0 * (fm1 - 2.0 * f0 + fp1);
                    double sub = (std::abs(denom) > 1e-6) ? std::clamp((fm1 - fp1) / denom, -0.5, 0.5) : 0.0;
                    double lam = static_cast<double>(best_idx - radius) + sub;
                    obs.push_back({qx, qy, nx, ny, lam, best_val});
                }
            }

            if (obs.size() < 16) break;

            double cx = 0.0, cy = 0.0;
            std::vector<double> peaks;
            peaks.reserve(obs.size());
            for (const auto& o : obs) {
                cx += o.px;
                cy += o.py;
                peaks.push_back(o.peak);
            }
            cx /= static_cast<double>(obs.size());
            cy /= static_cast<double>(obs.size());

            size_t p90_idx = static_cast<size_t>(0.90 * (peaks.size() - 1));
            std::nth_element(peaks.begin(), peaks.begin() + p90_idx, peaks.end());
            double p90 = std::max(1.0, peaks[p90_idx]);

            double huber_k = std::max(0.6, radius * 0.35);
            cv::Vec4d delta(0.0, 0.0, 0.0, 0.0);

            if (cfg_.allow_scale) {
                for (int irls = 0; irls < 2; ++irls) {
                    cv::Matx44d ata = cv::Matx44d::diag(cv::Vec4d(1e-6, 1e-6, 1e-6, 1e-4));
                    cv::Vec4d atb(0.0, 0.0, 0.0, 0.0);
                    for (const auto& o : obs) {
                        double rx = o.px - cx;
                        double ry = o.py - cy;
                        cv::Vec4d a(-o.nx * ry + o.ny * rx, o.nx, o.ny, o.nx * rx + o.ny * ry);
                        double res = o.lam - a.dot(delta);
                        double w_grad = std::clamp(o.peak / p90, 0.2, 1.5);
                        double w_hub = (std::abs(res) <= huber_k) ? 1.0 : (huber_k / std::max(std::abs(res), 1e-6));
                        double w = w_grad * w_hub;
                        ata += w * (a * a.t());
                        atb += (w * o.lam) * a;
                    }
                    cv::solve(ata, atb, delta, cv::DECOMP_CHOLESKY);
                }
            } else {
                cv::Vec3d d3(0.0, 0.0, 0.0);
                for (int irls = 0; irls < 2; ++irls) {
                    cv::Matx33d ata = cv::Matx33d::diag(cv::Vec3d(1e-6, 1e-6, 1e-6));
                    cv::Vec3d atb(0.0, 0.0, 0.0);
                    for (const auto& o : obs) {
                        double rx = o.px - cx;
                        double ry = o.py - cy;
                        cv::Vec3d a(-o.nx * ry + o.ny * rx, o.nx, o.ny);
                        double res = o.lam - a.dot(d3);
                        double w_grad = std::clamp(o.peak / p90, 0.2, 1.5);
                        double w_hub = (std::abs(res) <= huber_k) ? 1.0 : (huber_k / std::max(std::abs(res), 1e-6));
                        double w = w_grad * w_hub;
                        ata += w * (a * a.t());
                        atb += (w * o.lam) * a;
                    }
                    cv::solve(ata, atb, d3, cv::DECOMP_CHOLESKY);
                }
                delta = cv::Vec4d(d3[0], d3[1], d3[2], 0.0);
            }

            double dtheta = std::clamp(delta[0], -3.0 * CV_PI / 180.0, 3.0 * CV_PI / 180.0);
            double dtx = delta[1], dty = delta[2];
            double ds = cfg_.allow_scale ? std::exp(std::clamp(delta[3], -0.05, 0.05)) : 1.0;
            double c = std::cos(dtheta), s = std::sin(dtheta);
            cv::Matx22d d_rot(c, -s, s, c);

            scale = std::clamp(scale * ds, 0.85, 1.15);
            rot = d_rot * rot;
            cv::Vec2d cent(cx, cy);
            trans = ds * (d_rot * (trans - cent)) + cent + cv::Vec2d(dtx, dty);

            std::vector<double> abs_res;
            abs_res.reserve(obs.size());
            int inl = 0;
            for (const auto& o : obs) {
                double rx = o.px - cx;
                double ry = o.py - cy;
                cv::Vec4d a(-o.nx * ry + o.ny * rx, o.nx, o.ny, o.nx * rx + o.ny * ry);
                double r_val = std::abs(o.lam - a.dot(delta));
                abs_res.push_back(r_val);
                if (r_val <= 1.5) ++inl;
            }
            out_inliers = inl;
            size_t mid = abs_res.size() / 2;
            std::nth_element(abs_res.begin(), abs_res.begin() + mid, abs_res.end());
            out_median_res = abs_res[mid];

            if (std::abs(dtheta) < 1e-5 && std::hypot(dtx, dty) < 0.01 && std::abs(ds - 1.0) < 1e-4 && radius <= 3) {
                break;
            }
        }

        return cv::Matx23d(
            scale * rot(0, 0), scale * rot(0, 1), trans[0],
            scale * rot(1, 0), scale * rot(1, 1), trans[1]
        );
    }

    cv::Point2d projectPointFull(
        const cv::Matx23d& mat_roi_to_roi,
        const cv::Point2d& q_offset,
        const cv::Point2d& pt_ref_roi,
        const cv::Point2d& optical_center
    ) const {
        const double k = cfg_.z_parallax_kappa;
        if (std::abs(k) < 1e-9) {
            return cv::Point2d(
                mat_roi_to_roi(0, 0) * pt_ref_roi.x + mat_roi_to_roi(0, 1) * pt_ref_roi.y + mat_roi_to_roi(0, 2) + q_offset.x,
                mat_roi_to_roi(1, 0) * pt_ref_roi.x + mat_roi_to_roi(1, 1) * pt_ref_roi.y + mat_roi_to_roi(1, 2) + q_offset.y
            );
        }

        cv::Point2d ref_offset(static_cast<double>(roi_ref_.x), static_cast<double>(roi_ref_.y));
        cv::Point2d p_tip_ref_full = pt_ref_roi + ref_offset;
        cv::Point2d p_surf_ref_full = optical_center + (p_tip_ref_full - optical_center) * (1.0 / (1.0 + k));
        cv::Point2d p_surf_ref_roi = p_surf_ref_full - ref_offset;
        cv::Point2d p_surf_qry_full(
            mat_roi_to_roi(0, 0) * p_surf_ref_roi.x + mat_roi_to_roi(0, 1) * p_surf_ref_roi.y + mat_roi_to_roi(0, 2) + q_offset.x,
            mat_roi_to_roi(1, 0) * p_surf_ref_roi.x + mat_roi_to_roi(1, 1) * p_surf_ref_roi.y + mat_roi_to_roi(1, 2) + q_offset.y
        );
        return optical_center + (p_surf_qry_full - optical_center) * (1.0 + k);
    }
};

}  // namespace tcp_reg
