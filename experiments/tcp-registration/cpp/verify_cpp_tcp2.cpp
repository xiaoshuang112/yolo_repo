// Standalone C++17 verification & integration example for TcpEdgeIcpRegistrar.
// Demonstrates registering all 6 real TCP2 calibration poses from Pose 1 template.

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "tcp_edge_icp_registrar.hpp"

struct PoseSample {
    std::string filename;
    cv::Rect roi_4k;
    cv::Point2d gt_4k;
    bool has_verified_blade_gt;
};

int main(int argc, char** argv) {
    const std::string data_dir = (argc > 1) ? argv[1] : ".";
    const double orig_w = 4024.0;
    const double orig_h = 3036.0;

    const std::vector<PoseSample> samples = {
        {"capture_20261119_192710_796_8b5716bf_fused.png", {1892, 1035, 1700, 2000}, {2769.097, 2123.806}, true},
        {"capture_20261119_192726_466_ef526e6c_fused.png", {1893,  568, 1700, 2000}, {2770.610, 1570.344}, true},
        {"capture_20261119_192741_436_66f3e231_fused.png", {1895,   26, 1700, 2000}, {2774.280, 1018.959}, true},
        {"capture_20261119_192807_308_884a3246_fused.png", {1165, 1035, 1700, 2000}, {2026.836, 2122.760}, true},
        {"capture_20261119_192822_990_26964bb1_fused.png", {1166,  569, 1700, 2000}, {2029.889, 1562.831}, true},
        {"capture_20261119_192838_725_83c2e9d7_fused.png", {1168,   24, 1700, 2000}, {2034.250, 1027.750}, false},
    };

    cv::Mat tmpl_img = cv::imread(data_dir + "/" + samples[0].filename, cv::IMREAD_GRAYSCALE);
    if (tmpl_img.empty()) {
        std::cerr << "Failed to read template image from: " << data_dir << "\n";
        return 1;
    }

    const double sx = static_cast<double>(tmpl_img.cols) / orig_w;
    const double sy = static_cast<double>(tmpl_img.rows) / orig_h;
    auto scale_rect = [&](const cv::Rect& r) {
        return cv::Rect(
            static_cast<int>(std::floor(r.x * sx)),
            static_cast<int>(std::floor(r.y * sy)),
            static_cast<int>(std::ceil(r.width * sx)) + 1,
            static_cast<int>(std::ceil(r.height * sy)) + 1
        );
    };

    tcp_reg::TemplateConfig cfg;
    cfg.search_roi = scale_rect(samples[0].roi_4k);
    cfg.tcp_full = cv::Point2d(samples[0].gt_4k.x * sx, samples[0].gt_4k.y * sy);
    // Coplanar jaw masks on Pose 1 (4K coords scaled to image coords), excluding outer screw ears
    cfg.coplanar_rects_full = {
        scale_rect(cv::Rect(2348, 1373, 210, 1497)),
        scale_rect(cv::Rect(2980, 1381, 190, 1489)),
    };
    cfg.z_parallax_kappa = 0.0185;

    tcp_reg::TcpEdgeIcpRegistrar registrar(tmpl_img, cfg);

    double sum_heldout_err = 0.0;
    int heldout_cnt = 0;
    double sum_ms = 0.0;

    std::cout << std::fixed << std::setprecision(2);
    for (size_t i = 0; i < samples.size(); ++i) {
        cv::Mat qry = cv::imread(data_dir + "/" + samples[i].filename, cv::IMREAD_GRAYSCALE);
        cv::Rect q_roi = scale_rect(samples[i].roi_4k);

        auto t0 = std::chrono::steady_clock::now();
        auto res = registrar.registerQuery(qry, q_roi);
        double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        sum_ms += dt_ms;

        double pred_x_4k = res.tcp_full.x / sx;
        double pred_y_4k = res.tcp_full.y / sy;
        double dx = pred_x_4k - samples[i].gt_4k.x;
        double dy = pred_y_4k - samples[i].gt_4k.y;
        double err_4k = std::hypot(dx, dy);

        if (i > 0 && samples[i].has_verified_blade_gt) {
            sum_heldout_err += err_4k;
            ++heldout_cnt;
        }

        std::cout << "Pose " << (i + 1) << " (" << samples[i].filename.substr(17, 6) << "): "
                  << "Pred=(" << pred_x_4k << ", " << pred_y_4k << ") "
                  << "GT=(" << samples[i].gt_4k.x << ", " << samples[i].gt_4k.y << ") "
                  << "Err_4K=" << err_4k << " px | ICP_inliers=" << res.icp_inliers
                  << " | C++_time=" << dt_ms << " ms\n";
    }

    std::cout << "--> Held-out 4-pose Mean Error (4K space): " << (sum_heldout_err / std::max(1, heldout_cnt))
              << " px | Mean C++ CPU Latency: " << (sum_ms / samples.size()) << " ms/frame\n";
    return 0;
}
