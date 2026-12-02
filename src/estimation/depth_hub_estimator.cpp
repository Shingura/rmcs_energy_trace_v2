#include "estimation/depth_hub_estimator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <eigen3/Eigen/Eigenvalues>
#include <eigen3/Eigen/SVD>
#include <opencv2/imgproc.hpp>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "geometry/mesh.hpp"

namespace rmcs_energy_trace_v2::estimation {

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kRadToDeg = 180. / kPi;

using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;
using XyzCloud = pcl::PointCloud<pcl::PointXYZ>;

bool ray_hits(
    const Eigen::Vector3f& origin, const Eigen::Vector3f& direction,
    const geometry::Mesh::Triangle& triangle, float epsilon) noexcept {
    const Eigen::Vector3f edge1 = triangle[1] - triangle[0];
    const Eigen::Vector3f edge2 = triangle[2] - triangle[0];
    const Eigen::Vector3f h = direction.cross(edge2);
    const auto det = edge1.dot(h);
    if (std::abs(det) < 1e-12f)
        return false;
    const auto inverse = 1.f / det;
    const Eigen::Vector3f s = origin - triangle[0];
    const auto u = inverse * s.dot(h);
    if (u < 0.f || u > 1.f)
        return false;
    const Eigen::Vector3f q = s.cross(edge1);
    const auto v = inverse * direction.dot(q);
    if (v < 0.f || u + v > 1.f)
        return false;
    return inverse * edge2.dot(q) > epsilon;
}

pcl::PointCloud<pcl::PointNormal>::Ptr
    exterior_only(const geometry::Mesh& mesh, const pcl::PointCloud<pcl::PointNormal>& cloud) {
    constexpr auto kEpsilon = 1e-4f;
    auto keep = std::vector<std::uint8_t>(cloud.size(), 1);
#pragma omp parallel for default(none) shared(mesh, cloud, keep, kEpsilon) schedule(dynamic, 64)
    for (std::size_t i = 0; i < cloud.size(); i++) {
        const Eigen::Vector3f normal = cloud[i].getNormalVector3fMap();
        const Eigen::Vector3f origin = cloud[i].getVector3fMap() + kEpsilon * normal;
        for (const auto& triangle : mesh.triangles) {
            if (ray_hits(origin, normal, triangle, kEpsilon)) {
                keep[i] = 0;
                break;
            }
        }
    }
    auto output = std::make_shared<pcl::PointCloud<pcl::PointNormal>>();
    for (std::size_t i = 0; i < cloud.size(); i++) {
        if (keep[i] != 0)
            output->push_back(cloud[i]);
    }
    return output;
}

Eigen::Vector3d unproject(int u, int v, double z_m, const geometry::Camera& camera) noexcept {
    return {
        (static_cast<double>(u) - camera.cx) * z_m / camera.fx,
        (static_cast<double>(v) - camera.cy) * z_m / camera.fy, z_m};
}

double quantile_inplace(std::vector<double>& values, double q) noexcept {
    const auto pos = static_cast<std::size_t>(q * static_cast<double>(values.size() - 1));
    std::ranges::nth_element(values, values.begin() + static_cast<std::ptrdiff_t>(pos));
    return values[pos];
}

struct ForegroundComponent {
    cv::Mat mask;
    std::vector<cv::Point2i> pixels;
    std::vector<Eigen::Vector3d> points_cam;
    std::vector<double> depths_m;
};

std::optional<ForegroundComponent>
    extract_nearest_component(const cv::Mat& depth, const DepthHubEstimator::Config& config) {
    const int rows = depth.rows;
    const int cols = depth.cols;
    cv::Mat fg_mask = cv::Mat::zeros(rows, cols, CV_8UC1);
    int fg_count = 0;

    for (int v = 0; v < rows; v++) {
        const auto* row = depth.ptr<std::uint16_t>(v);
        auto* dst = fg_mask.ptr<std::uint8_t>(v);
        for (int u = 0; u < cols; u++) {
            const auto raw = row[u];
            if (raw == 0)
                continue;
            const double z_m = static_cast<double>(raw) * config.camera.depth_scale;
            if (z_m >= config.min_depth_m && z_m <= config.max_depth_m) {
                dst[u] = 1;
                fg_count++;
            }
        }
    }
    if (fg_count < config.min_fg_pixels)
        return std::nullopt;

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int num_labels =
        cv::connectedComponentsWithStats(fg_mask, labels, stats, centroids, 8, CV_32S);
    if (num_labels <= 1)
        return std::nullopt;

    auto label_depths = std::vector<std::vector<double>>(static_cast<std::size_t>(num_labels));
    for (int lbl = 1; lbl < num_labels; lbl++) {
        const int area = stats.at<int>(lbl, cv::CC_STAT_AREA);
        if (area >= config.min_fg_pixels)
            label_depths[static_cast<std::size_t>(lbl)].reserve(static_cast<std::size_t>(area));
    }

    for (int v = 0; v < rows; v++) {
        const auto* lbl_row = labels.ptr<std::int32_t>(v);
        const auto* d_row = depth.ptr<std::uint16_t>(v);
        for (int u = 0; u < cols; u++) {
            const int lbl = lbl_row[u];
            if (lbl > 0 && label_depths[static_cast<std::size_t>(lbl)].capacity() > 0) {
                label_depths[static_cast<std::size_t>(lbl)].push_back(
                    static_cast<double>(d_row[u]) * config.camera.depth_scale);
            }
        }
    }

    int best_label = -1;
    double best_p5 = 1e9;
    for (int lbl = 1; lbl < num_labels; lbl++) {
        auto& vec = label_depths[static_cast<std::size_t>(lbl)];
        if (static_cast<int>(vec.size()) < config.min_fg_pixels)
            continue;
        const double p5 = quantile_inplace(vec, 0.05);
        if (p5 < best_p5) {
            best_p5 = p5;
            best_label = lbl;
        }
    }
    if (best_label < 0)
        return std::nullopt;

    ForegroundComponent out;
    out.mask = cv::Mat::zeros(rows, cols, CV_8UC1);
    const auto best_area = static_cast<std::size_t>(stats.at<int>(best_label, cv::CC_STAT_AREA));
    out.pixels.reserve(best_area);
    out.points_cam.reserve(best_area);
    out.depths_m.reserve(best_area);

    for (int v = 0; v < rows; v++) {
        const auto* lbl_row = labels.ptr<std::int32_t>(v);
        const auto* d_row = depth.ptr<std::uint16_t>(v);
        auto* out_row = out.mask.ptr<std::uint8_t>(v);
        for (int u = 0; u < cols; u++) {
            if (lbl_row[u] != best_label)
                continue;
            out_row[u] = 1;
            const double z_m = static_cast<double>(d_row[u]) * config.camera.depth_scale;
            out.pixels.emplace_back(u, v);
            out.depths_m.push_back(z_m);
            out.points_cam.push_back(unproject(u, v, z_m, config.camera));
        }
    }
    return out;
}

cv::Mat largest_cc_mask(const cv::Mat& binary_mask, int min_area) {
    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int n_cc =
        cv::connectedComponentsWithStats(binary_mask, labels, stats, centroids, 8, CV_32S);
    if (n_cc <= 1)
        return {};

    int largest_lbl = -1;
    int largest_area = min_area - 1;
    for (int lbl = 1; lbl < n_cc; lbl++) {
        const int area = stats.at<int>(lbl, cv::CC_STAT_AREA);
        if (area > largest_area) {
            largest_area = area;
            largest_lbl = lbl;
        }
    }
    if (largest_lbl < 0)
        return {};

    cv::Mat out = cv::Mat::zeros(binary_mask.rows, binary_mask.cols, CV_8UC1);
    for (int v = 0; v < labels.rows; v++) {
        const auto* lbl_row = labels.ptr<std::int32_t>(v);
        auto* out_row = out.ptr<std::uint8_t>(v);
        for (int u = 0; u < labels.cols; u++) {
            if (lbl_row[u] == largest_lbl)
                out_row[u] = 1;
        }
    }
    return out;
}

cv::Mat fit_coarse_front_plane(const ForegroundComponent& comp, std::uint32_t ransac_seed) {
    auto depths_copy = comp.depths_m;
    const double z_min_m = quantile_inplace(depths_copy, 0.02);

    std::vector<Eigen::Vector3d> pts_band;
    pts_band.reserve(comp.points_cam.size() / 2);
    for (std::size_t i = 0; i < comp.points_cam.size(); i++) {
        if (comp.depths_m[i] <= z_min_m + 0.070)
            pts_band.push_back(comp.points_cam[i]);
    }
    if (pts_band.size() < 200)
        return {};

    const std::size_t step_c = std::max<std::size_t>(1, comp.points_cam.size() / 3000);
    std::vector<Eigen::Vector3d> pts_comp_sub;
    pts_comp_sub.reserve(3001);
    for (std::size_t i = 0; i < comp.points_cam.size(); i += step_c)
        pts_comp_sub.push_back(comp.points_cam[i]);

    const std::size_t step_b = std::max<std::size_t>(1, pts_band.size() / 2500);
    std::vector<Eigen::Vector3d> pts_sub;
    pts_sub.reserve(2501);
    for (std::size_t i = 0; i < pts_band.size(); i += step_b)
        pts_sub.push_back(pts_band[i]);

    if (pts_sub.size() < 3)
        return {};

    std::mt19937 rng{ransac_seed};
    std::uniform_int_distribution<std::size_t> dist{0, pts_sub.size() - 1};

    int best_score = -1;
    Eigen::Vector3d best_n = Eigen::Vector3d::Zero();
    Eigen::Vector3d best_p0 = Eigen::Vector3d::Zero();

    for (int iter = 0; iter < 200; iter++) {
        const std::size_t i0 = dist(rng);
        const std::size_t i1 = dist(rng);
        const std::size_t i2 = dist(rng);
        if (i0 == i1 || i1 == i2 || i0 == i2)
            continue;

        const Eigen::Vector3d& p0 = pts_sub[i0];
        Eigen::Vector3d n = (pts_sub[i1] - p0).cross(pts_sub[i2] - p0);
        const double norm = n.norm();
        if (norm < 1e-6)
            continue;
        n /= norm;
        if (n.z() > 0.)
            n = -n;
        if (-n.z() < 0.65)
            continue;

        std::size_t in_front = 0;
        for (const auto& p : pts_comp_sub) {
            if ((p - p0).dot(n) > 0.012)
                in_front++;
        }
        if (static_cast<double>(in_front) / static_cast<double>(pts_comp_sub.size()) > 0.05)
            continue;

        int score = 0;
        for (const auto& p : pts_sub) {
            if (std::abs((p - p0).dot(n)) <= 0.005)
                score++;
        }
        if (score > best_score) {
            best_score = score;
            best_n = n;
            best_p0 = p0;
        }
    }
    if (best_score < 50)
        return {};

    cv::Mat inlier_mask = cv::Mat::zeros(comp.mask.rows, comp.mask.cols, CV_8UC1);
    for (std::size_t i = 0; i < comp.points_cam.size(); i++) {
        if (std::abs((comp.points_cam[i] - best_p0).dot(best_n)) <= 0.006)
            inlier_mask.at<std::uint8_t>(comp.pixels[i].y, comp.pixels[i].x) = 1;
    }
    return largest_cc_mask(inlier_mask, 1000);
}

struct HexFit2D {
    Eigen::Vector2d center = Eigen::Vector2d::Zero();
    double apothem_m = 0.070;
};

std::optional<HexFit2D> fit_flat_top_hex_2d(const std::vector<Eigen::Vector2d>& pts_2d) {
    std::array<Eigen::Vector2d, 6> edge_normals{};
    for (int j = 0; j < 6; j++) {
        const double angle = static_cast<double>(j) * (kPi / 3.);
        edge_normals[static_cast<std::size_t>(j)] = {std::sin(angle), std::cos(angle)};
    }

    Eigen::Vector2d c = Eigen::Vector2d::Zero();
    double h = 0.070;

    for (int outer = 0; outer < 4; outer++) {
        std::vector<Eigen::Vector2d> kept_pts;
        std::vector<int> edge_idx;
        kept_pts.reserve(pts_2d.size());
        edge_idx.reserve(pts_2d.size());
        std::array<bool, 6> edge_seen{};

        for (const auto& pt : pts_2d) {
            const Eigen::Vector2d rel = pt - c;
            double best1 = -1e18;
            double best2 = -1e18;
            int argmax = 0;
            for (int j = 0; j < 6; j++) {
                const double p = edge_normals[static_cast<std::size_t>(j)].dot(rel);
                if (p > best1) {
                    best2 = best1;
                    best1 = p;
                    argmax = j;
                } else if (p > best2) {
                    best2 = p;
                }
            }
            if (best1 - best2 >= 0.006) {
                kept_pts.push_back(pt);
                edge_idx.push_back(argmax);
                edge_seen[static_cast<std::size_t>(argmax)] = true;
            }
        }

        const int distinct_edges = static_cast<int>(std::ranges::count(edge_seen, true));
        if (kept_pts.size() < 30 || distinct_edges < 3)
            return std::nullopt;

        Eigen::Matrix3d ata_unweighted = Eigen::Matrix3d::Zero();
        for (std::size_t i = 0; i < kept_pts.size(); i++) {
            const auto& m = edge_normals[static_cast<std::size_t>(edge_idx[i])];
            const Eigen::Vector3d a{m.x(), m.y(), 1.};
            ata_unweighted += a * a.transpose();
        }
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> cond_solver{ata_unweighted};
        if (cond_solver.info() != Eigen::Success)
            return std::nullopt;
        const auto& eigs = cond_solver.eigenvalues();
        if (eigs(0) <= 0. || eigs(2) / eigs(0) > 1e6)
            return std::nullopt;

        std::vector<double> weights(kept_pts.size(), 1.);
        constexpr double kDelta = 0.002;
        Eigen::Vector3d sol{c.x(), c.y(), h};

        for (int irls = 0; irls < 3; irls++) {
            Eigen::Matrix3d ata = Eigen::Matrix3d::Zero();
            Eigen::Vector3d atb = Eigen::Vector3d::Zero();
            for (std::size_t i = 0; i < kept_pts.size(); i++) {
                const auto& m = edge_normals[static_cast<std::size_t>(edge_idx[i])];
                const Eigen::Vector3d a{m.x(), m.y(), 1.};
                const double b = m.dot(kept_pts[i]);
                ata += weights[i] * (a * a.transpose());
                atb += weights[i] * b * a;
            }
            const Eigen::LDLT<Eigen::Matrix3d> ldlt{ata};
            if (ldlt.info() != Eigen::Success)
                return std::nullopt;
            sol = ldlt.solve(atb);
            if (!sol.allFinite())
                return std::nullopt;

            for (std::size_t i = 0; i < kept_pts.size(); i++) {
                const auto& m = edge_normals[static_cast<std::size_t>(edge_idx[i])];
                const Eigen::Vector3d a{m.x(), m.y(), 1.};
                const double res = std::abs(a.dot(sol) - m.dot(kept_pts[i]));
                weights[i] = res <= kDelta ? 1. : kDelta / std::max(res, 1e-12);
            }
        }

        c = sol.head<2>();
        h = sol(2);
        if (h < 0.040 || h > 0.110)
            return std::nullopt;
    }

    return HexFit2D{.center = c, .apothem_m = h};
}

struct FrontHubPlane {
    Eigen::Vector3d p0_cam = Eigen::Vector3d::Zero();
    Eigen::Vector3d n_cam = Eigen::Vector3d::Zero();
    Eigen::Vector3d c_front_base = Eigen::Vector3d::Zero();
    Eigen::Vector3d n_base = Eigen::Vector3d::Zero();
    Eigen::Vector3d e_right = Eigen::Vector3d::Zero();
    Eigen::Vector3d e_up = Eigen::Vector3d::Zero();
    std::array<Eigen::Vector3d, 6> hex_corners_base{};
};

std::optional<FrontHubPlane> fit_hub_front_m2(
    const cv::Mat& depth, const ForegroundComponent& comp, const cv::Mat& coarse_plane_mask,
    const geometry::Camera& camera, const Eigen::Isometry3d& camera_to_base) {
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size{9, 9});
    cv::Mat eroded_mask;
    cv::erode(coarse_plane_mask, eroded_mask, kernel);

    std::vector<Eigen::Vector3d> pts_eroded;
    pts_eroded.reserve(static_cast<std::size_t>(cv::countNonZero(eroded_mask)));
    for (int v = 0; v < eroded_mask.rows; v++) {
        const auto* m_row = eroded_mask.ptr<std::uint8_t>(v);
        const auto* d_row = depth.ptr<std::uint16_t>(v);
        for (int u = 0; u < eroded_mask.cols; u++) {
            if (m_row[u] == 0 || d_row[u] == 0)
                continue;
            const double z_m = static_cast<double>(d_row[u]) * camera.depth_scale;
            pts_eroded.push_back(unproject(u, v, z_m, camera));
        }
    }
    if (pts_eroded.size() < 500)
        return std::nullopt;

    Eigen::Vector3d p0 = Eigen::Vector3d::Zero();
    for (const auto& p : pts_eroded)
        p0 += p;
    p0 /= static_cast<double>(pts_eroded.size());

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (const auto& p : pts_eroded) {
        const Eigen::Vector3d rel = p - p0;
        cov += rel * rel.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig{cov};
    Eigen::Vector3d n_cam = eig.eigenvectors().col(0);
    if (n_cam.z() > 0.)
        n_cam = -n_cam;

    constexpr double kDelta = 0.0015;
    std::vector<double> weights(pts_eroded.size(), 1.);
    for (int iter = 0; iter < 5; iter++) {
        double w_sum = 0.;
        for (std::size_t i = 0; i < pts_eroded.size(); i++) {
            const double abs_r = std::abs((pts_eroded[i] - p0).dot(n_cam));
            const double w = abs_r <= kDelta ? 1. : kDelta / std::max(abs_r, 1e-12);
            weights[i] = w;
            w_sum += w;
        }
        if (w_sum <= 1e-12)
            return std::nullopt;

        Eigen::Vector3d next_p0 = Eigen::Vector3d::Zero();
        for (std::size_t i = 0; i < pts_eroded.size(); i++)
            next_p0 += (weights[i] / w_sum) * pts_eroded[i];
        p0 = next_p0;

        cov.setZero();
        for (std::size_t i = 0; i < pts_eroded.size(); i++) {
            const Eigen::Vector3d rel = pts_eroded[i] - p0;
            cov += (weights[i] / w_sum) * (rel * rel.transpose());
        }
        eig.compute(cov);
        n_cam = eig.eigenvectors().col(0);
        if (n_cam.z() > 0.)
            n_cam = -n_cam;
    }

    cv::Mat clean_raw = cv::Mat::zeros(comp.mask.rows, comp.mask.cols, CV_8UC1);
    for (std::size_t i = 0; i < comp.points_cam.size(); i++) {
        if (std::abs((comp.points_cam[i] - p0).dot(n_cam)) <= 0.0045)
            clean_raw.at<std::uint8_t>(comp.pixels[i].y, comp.pixels[i].x) = 1;
    }
    const cv::Mat clean_mask = largest_cc_mask(clean_raw, 1000);
    if (clean_mask.empty())
        return std::nullopt;

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(clean_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if (contours.empty())
        return std::nullopt;

    const auto largest_it = std::ranges::max_element(contours, [](const auto& a, const auto& b) {
        return cv::contourArea(a) < cv::contourArea(b);
    });

    const Eigen::Matrix3d r_c2b = camera_to_base.linear();
    const Eigen::Matrix3d r_b2c = r_c2b.transpose();
    const Eigen::Vector3d n_base = (r_c2b * n_cam).normalized();
    Eigen::Vector3d e_up = Eigen::Vector3d::UnitZ() - Eigen::Vector3d::UnitZ().dot(n_base) * n_base;
    if (e_up.norm() < 1e-6)
        return std::nullopt;
    e_up.normalize();
    const Eigen::Vector3d e_right = e_up.cross(n_base).normalized();
    const Eigen::Vector3d e_right_cam = r_b2c * e_right;
    const Eigen::Vector3d e_up_cam = r_b2c * e_up;

    const double plane_d = p0.dot(n_cam);
    std::vector<Eigen::Vector2d> pts_2d;
    pts_2d.reserve(largest_it->size());
    for (const auto& pt : *largest_it) {
        if (pt.x <= 3 || pt.x >= camera.width - 4 || pt.y <= 3 || pt.y >= camera.height - 4)
            continue;
        const Eigen::Vector3d ray{
            (static_cast<double>(pt.x) - camera.cx) / camera.fx,
            (static_cast<double>(pt.y) - camera.cy) / camera.fy, 1.};
        const double denom = ray.dot(n_cam);
        if (std::abs(denom) <= 1e-6)
            continue;
        const Eigen::Vector3d p_cnt = (plane_d / denom) * ray;
        const Eigen::Vector3d rel = p_cnt - p0;
        pts_2d.emplace_back(rel.dot(e_right_cam), rel.dot(e_up_cam));
    }
    if (pts_2d.size() < 60)
        return std::nullopt;

    const auto hex = fit_flat_top_hex_2d(pts_2d);
    if (!hex)
        return std::nullopt;

    FrontHubPlane out;
    out.p0_cam = p0;
    out.n_cam = n_cam;
    out.n_base = n_base;
    out.e_right = e_right;
    out.e_up = e_up;
    out.c_front_base = camera_to_base * p0 + hex->center.x() * e_right + hex->center.y() * e_up;

    const double r_vert = hex->apothem_m / std::cos(kPi / 6.);
    for (int j = 0; j < 6; j++) {
        const double ang = kPi / 6. + static_cast<double>(j) * (kPi / 3.);
        out.hex_corners_base[static_cast<std::size_t>(j)] =
            out.c_front_base + r_vert * (std::sin(ang) * e_right + std::cos(ang) * e_up);
    }
    return out;
}

Eigen::Isometry3d compute_hub_pose_base(
    const FrontHubPlane& hub, const DepthHubEstimator::Config& config) noexcept {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear().col(0) = -hub.e_right;
    pose.linear().col(1) = hub.n_base;
    pose.linear().col(2) = hub.e_up;
    pose.translation() = hub.c_front_base - config.hub_front_offset_m * hub.n_base;
    return pose;
}

Eigen::Isometry3d compute_slot_pose_base(
    const FrontHubPlane& hub, const DepthHubEstimator::Config& config, int target_slot) noexcept {
    const Eigen::Vector3d c_hub_base = hub.c_front_base - config.hub_front_offset_m * hub.n_base;
    const double theta = static_cast<double>(target_slot) * (kPi / 3.);
    const Eigen::Vector3d z_k =
        (std::cos(theta) * hub.e_up + std::sin(theta) * hub.e_right).normalized();
    const Eigen::Vector3d x_k = hub.n_base.cross(z_k).normalized();
    const Eigen::Vector3d y_k = z_k.cross(x_k).normalized();

    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear().col(0) = x_k;
    pose.linear().col(1) = y_k;
    pose.linear().col(2) = z_k;
    pose.translation() = c_hub_base + config.unit_radial_offset_m * z_k;
    return pose;
}

std::vector<Eigen::Vector3d> crop_slot_scene_points(
    const cv::Mat& depth, const cv::Mat& comp_mask, const FrontHubPlane& hub,
    const Eigen::Isometry3d& slot_init_base, const geometry::Camera& camera,
    const Eigen::Isometry3d& camera_to_base) {
    constexpr double kRadiusM = 0.068;
    constexpr double kZMinM = -0.078;
    constexpr double kZMaxM = 0.095;
    constexpr std::size_t kMaxPoints = 600;

    const Eigen::Isometry3d t_init_cam = camera_to_base.inverse() * slot_init_base;
    const Eigen::Isometry3d t_cam_to_local = t_init_cam.inverse();

    int u_min = camera.width;
    int u_max = -1;
    int v_min = camera.height;
    int v_max = -1;
    for (double x : {-kRadiusM, kRadiusM}) {
        for (double y : {-kRadiusM, kRadiusM}) {
            for (double z : {kZMinM, kZMaxM}) {
                const Eigen::Vector3d p_cam = t_init_cam * Eigen::Vector3d{x, y, z};
                const double z_safe = std::max(p_cam.z(), 1e-4);
                const double u = p_cam.x() * camera.fx / z_safe + camera.cx;
                const double v = p_cam.y() * camera.fy / z_safe + camera.cy;
                u_min = std::min(u_min, static_cast<int>(std::floor(u)));
                u_max = std::max(u_max, static_cast<int>(std::ceil(u)));
                v_min = std::min(v_min, static_cast<int>(std::floor(v)));
                v_max = std::max(v_max, static_cast<int>(std::ceil(v)));
            }
        }
    }

    const int u0 = std::max(0, u_min - 4);
    const int u1 = std::min(camera.width, u_max + 5);
    const int v0 = std::max(0, v_min - 4);
    const int v1 = std::min(camera.height, v_max + 5);
    if (u1 <= u0 || v1 <= v0)
        return {};

    std::vector<Eigen::Vector3d> pts;
    pts.reserve(static_cast<std::size_t>((u1 - u0) * (v1 - v0)) / 2);
    for (int v = v0; v < v1; v++) {
        const auto* m_row = comp_mask.ptr<std::uint8_t>(v);
        const auto* d_row = depth.ptr<std::uint16_t>(v);
        for (int u = u0; u < u1; u++) {
            if (m_row[u] == 0 || d_row[u] == 0)
                continue;
            const double z_m = static_cast<double>(d_row[u]) * camera.depth_scale;
            const Eigen::Vector3d p_cam = unproject(u, v, z_m, camera);
            if ((p_cam - hub.p0_cam).dot(hub.n_cam) > -0.030)
                continue;
            const Eigen::Vector3d p_loc = t_cam_to_local * p_cam;
            if (p_loc.x() * p_loc.x() + p_loc.y() * p_loc.y() <= kRadiusM * kRadiusM
                && p_loc.z() >= kZMinM && p_loc.z() <= kZMaxM) {
                pts.push_back(p_cam);
            }
        }
    }
    if (pts.size() < 120)
        return {};

    if (pts.size() > kMaxPoints) {
        std::vector<Eigen::Vector3d> sub;
        sub.reserve(kMaxPoints);
        const std::size_t n = pts.size();
        for (std::size_t i = 0; i < kMaxPoints; i++)
            sub.push_back(pts[i * (n - 1) / (kMaxPoints - 1)]);
        return sub;
    }
    return pts;
}

Eigen::Matrix3d rodrigues(const Eigen::Vector3d& rotvec) noexcept {
    const double angle = rotvec.norm();
    if (angle < 1e-12)
        return Eigen::Matrix3d::Identity();
    return Eigen::AngleAxisd{angle, rotvec / angle}.toRotationMatrix();
}

} // namespace

struct DepthHubEstimator::Impl {
    Config config;
    bool initialized = false;
    std::vector<Eigen::Vector3d> model_points;
    std::vector<Eigen::Vector3d> model_normals;
    XyzCloud::Ptr model_cloud;
    pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;

    std::expected<void, std::string>
        initialize(const std::string& mesh_path, const Config& new_config) {
        model_points.clear();
        model_normals.clear();
        model_cloud.reset();

        if (!new_config.use_icp) {
            config = new_config;
            initialized = true;
            return {};
        }

        const auto mesh = geometry::load_binary_stl(mesh_path);
        if (!mesh)
            return std::unexpected{mesh.error()};

        const auto sampled = geometry::sample_surface(
            *mesh, new_config.surface_sample_count, new_config.sample_seed);
        const auto exterior = exterior_only(*mesh, *sampled);
        if (exterior->empty())
            return std::unexpected{"Exterior model cloud is empty"};

        model_points.reserve(exterior->size());
        model_normals.reserve(exterior->size());
        model_cloud = std::make_shared<XyzCloud>();
        model_cloud->reserve(exterior->size());

        for (const auto& pt : *exterior) {
            model_points.emplace_back(pt.getVector3fMap().cast<double>());
            model_normals.emplace_back(pt.getNormalVector3fMap().cast<double>());
            model_cloud->emplace_back(pt.x, pt.y, pt.z);
        }
        kdtree.setInputCloud(model_cloud);
        config = new_config;
        initialized = true;
        return {};
    }

    std::optional<FrameResult> estimate(
        const cv::Mat& depth, const Eigen::Isometry3d& camera_to_base, int target_slot) const {
        if (!initialized || depth.empty() || depth.type() != CV_16UC1
            || depth.cols != config.camera.width || depth.rows != config.camera.height
            || target_slot < 0 || target_slot >= 6) {
            return std::nullopt;
        }

        const auto comp = extract_nearest_component(depth, config);
        if (!comp)
            return std::nullopt;

        const cv::Mat coarse_mask = fit_coarse_front_plane(*comp, config.ransac_seed);
        if (coarse_mask.empty())
            return std::nullopt;

        const auto hub = fit_hub_front_m2(depth, *comp, coarse_mask, config.camera, camera_to_base);
        if (!hub)
            return std::nullopt;

        const Eigen::Isometry3d init_pose_base = compute_slot_pose_base(*hub, config, target_slot);

        FrameResult result;
        result.hub_pose_base = compute_hub_pose_base(*hub, config);
        result.unit_pose_base = init_pose_base;
        result.icp_fallback = true;
        result.hub_hex_corners_base = hub->hex_corners_base;
        result.has_hub_hex = true;

        if (!config.use_icp)
            return result;

        const auto pts_scene = crop_slot_scene_points(
            depth, comp->mask, *hub, init_pose_base, config.camera, camera_to_base);
        if (pts_scene.empty())
            return result;

        const Eigen::Isometry3d t_c2m_init = (camera_to_base.inverse() * init_pose_base).inverse();
        Eigen::Matrix3d r_c2m = t_c2m_init.linear();
        Eigen::Vector3d t_c2m = t_c2m_init.translation();

        struct Stage {
            double max_dist;
            bool use_huber;
        };
        constexpr std::array<Stage, 3> kStages{{{0.025, false}, {0.012, true}, {0.006, true}}};
        std::vector<int> nn_idx(1);
        std::vector<float> nn_dist_sq(1);

        for (const auto& stage : kStages) {
            const float max_dist_sq = static_cast<float>(stage.max_dist * stage.max_dist);
            for (int iter = 0; iter < 12; iter++) {
                Matrix6d ata = Matrix6d::Zero();
                Vector6d atb = Vector6d::Zero();
                int valid_count = 0;

                for (const auto& p : pts_scene) {
                    const Eigen::Vector3d s = r_c2m * p + t_c2m;
                    const pcl::PointXYZ query{
                        static_cast<float>(s.x()), static_cast<float>(s.y()),
                        static_cast<float>(s.z())};
                    if (kdtree.nearestKSearch(query, 1, nn_idx, nn_dist_sq) == 0)
                        continue;
                    if (nn_dist_sq[0] > max_dist_sq)
                        continue;

                    const auto idx = static_cast<std::size_t>(nn_idx[0]);
                    const Eigen::Vector3d& d = model_points[idx];
                    const Eigen::Vector3d& n = model_normals[idx];
                    const double r = (d - s).dot(n);
                    double w = 1.;
                    if (stage.use_huber) {
                        constexpr double kHuberDelta = 0.004;
                        const double abs_r = std::abs(r);
                        w = abs_r <= kHuberDelta ? 1. : kHuberDelta / std::max(abs_r, 1e-12);
                    }

                    Vector6d row;
                    row << s.cross(n), n;
                    ata += w * (row * row.transpose());
                    atb += w * r * row;
                    valid_count++;
                }

                if (valid_count < 50)
                    break;

                Eigen::JacobiSVD<Matrix6d> svd{ata, Eigen::ComputeFullU | Eigen::ComputeFullV};
                svd.setThreshold(1e-12);
                const Vector6d x = svd.solve(atb);
                if (!x.allFinite())
                    break;

                const Eigen::Vector3d rotvec = x.head<3>();
                const Eigen::Vector3d dtrans = x.tail<3>();
                const Eigen::Matrix3d dr = rodrigues(rotvec);
                r_c2m = dr * r_c2m;
                t_c2m = dr * t_c2m + dtrans;

                if (dtrans.norm() < 1e-5 && rotvec.norm() < 1e-4)
                    break;
            }
        }

        const Eigen::Matrix3d r_m2c =
            Eigen::Quaterniond{r_c2m.transpose()}.normalized().toRotationMatrix();
        const Eigen::Vector3d p_cam_ref = -r_m2c * t_c2m;
        Eigen::Isometry3d t_ref_cam = Eigen::Isometry3d::Identity();
        t_ref_cam.linear() = r_m2c;
        t_ref_cam.translation() = p_cam_ref;

        Eigen::Isometry3d t_ref_base = camera_to_base * t_ref_cam;
        t_ref_base.linear() =
            Eigen::Quaterniond{t_ref_base.linear()}.normalized().toRotationMatrix();

        std::size_t inliers_5mm = 0;
        constexpr float kInlier5mmSq = 0.005f * 0.005f;
        for (const auto& p : pts_scene) {
            const Eigen::Vector3d s = r_c2m * p + t_c2m;
            const pcl::PointXYZ query{
                static_cast<float>(s.x()), static_cast<float>(s.y()), static_cast<float>(s.z())};
            if (kdtree.nearestKSearch(query, 1, nn_idx, nn_dist_sq) > 0
                && nn_dist_sq[0] <= kInlier5mmSq) {
                inliers_5mm++;
            }
        }
        const double inlier_ratio =
            static_cast<double>(inliers_5mm) / static_cast<double>(pts_scene.size());
        const double dp = (t_ref_base.translation() - init_pose_base.translation()).norm();
        const double axis_dot =
            std::clamp(t_ref_base.linear().col(2).dot(init_pose_base.linear().col(2)), -1., 1.);
        const double daxis_deg = std::acos(axis_dot) * kRadToDeg;

        if (inlier_ratio >= 0.50 && dp <= 0.025 && daxis_deg <= 10.0) {
            result.unit_pose_base = t_ref_base;
            result.icp_fallback = false;
        }
        return result;
    }
};

std::expected<void, std::string>
    DepthHubEstimator::initialize(const std::string& mesh_path, const Config& config) noexcept try {
    return pimpl_->initialize(mesh_path, config);
} catch (const std::exception& e) {
    return std::unexpected{
        std::string{"Failed to initialize the depth hub estimator: "} + e.what()};
}

std::optional<DepthHubEstimator::FrameResult> DepthHubEstimator::estimate(
    const cv::Mat& depth, const Eigen::Isometry3d& camera_to_base, int target_slot) const noexcept
    try {
    return pimpl_->estimate(depth, camera_to_base, target_slot);
} catch (const std::exception&) {
    return std::nullopt;
}

DepthHubEstimator::DepthHubEstimator() noexcept
    : pimpl_{std::make_unique<Impl>()} {}

DepthHubEstimator::~DepthHubEstimator() noexcept = default;

} // namespace rmcs_energy_trace_v2::estimation
