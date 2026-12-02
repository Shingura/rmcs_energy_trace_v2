#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>

#include <eigen3/Eigen/Geometry>
#include <opencv2/core/mat.hpp>

#include "geometry/camera.hpp"
#include "utility/pimpl.hpp"

namespace rmcs_energy_trace_v2::estimation {

// 纯深度矿站前平面拟合与单槽位局部点到面 ICP 精修。
class DepthHubEstimator {
    RMCS_PIMPL_DEFINITION(DepthHubEstimator)

public:
    struct Config {
        geometry::Camera camera;
        double min_depth_m = 0.25;
        double max_depth_m = 0.85;
        int min_fg_pixels = 5000;
        double hub_front_offset_m = 0.102;
        double unit_radial_offset_m = 0.150;
        std::size_t surface_sample_count = 6000;
        std::uint32_t sample_seed = 42;
        std::uint32_t ransac_seed = 2026;
        bool use_icp = false;
    };

    struct FrameResult {
        Eigen::Isometry3d hub_pose_base = Eigen::Isometry3d::Identity();
        Eigen::Isometry3d unit_pose_base = Eigen::Isometry3d::Identity();
        bool icp_fallback = false;
        std::array<Eigen::Vector3d, 6> hub_hex_corners_base{};
        bool has_hub_hex = false;
    };

    std::expected<void, std::string>
        initialize(const std::string& mesh_path, const Config& config) noexcept;

    [[nodiscard]] std::optional<FrameResult> estimate(
        const cv::Mat& depth, const Eigen::Isometry3d& camera_to_base,
        int target_slot) const noexcept;
};

} // namespace rmcs_energy_trace_v2::estimation
