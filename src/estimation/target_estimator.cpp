#include "estimation/target_estimator.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include <eigen3/Eigen/Eigenvalues>
#include <omp.h>
#include <opencv2/core/types.hpp>

#include "geometry/mesh.hpp"

namespace rmcs_energy_trace_v2::estimation {

namespace {

constexpr double kRadToDeg = 180. / std::numbers::pi;

auto to_roi(const cv::Rect2f& box, const geometry::Camera& camera) -> cv::Rect2i {
    const auto rect = cv::Rect2i{
        cv::Point2i{static_cast<int>(std::floor(box.x)), static_cast<int>(std::floor(box.y))},
        cv::Size{static_cast<int>(std::ceil(box.width)), static_cast<int>(std::ceil(box.height))}};
    return rect & cv::Rect2i{cv::Point2i{0, 0}, cv::Size{camera.width, camera.height}};
}

// 选离画面中心最近的检测。操作手按键前已用准心对准目标，每次按键都按同一条规则选
auto pick_nearest_center(
    const detection::Detector::Detections& detections, const geometry::Camera& camera)
    -> std::optional<detection::Detector::Detection> {
    const auto center = cv::Point2f{
        static_cast<float>(camera.width) / 2.f, static_cast<float>(camera.height) / 2.f};
    std::optional<detection::Detector::Detection> best;
    auto best_distance = 0.;
    for (const auto& detection : detections) {
        const auto box_center = cv::Point2f{
            detection.box.x + detection.box.width / 2.f,
            detection.box.y + detection.box.height / 2.f};
        const auto distance = cv::norm(box_center - center);
        if (!best || distance < best_distance) {
            best = detection;
            best_distance = distance;
        }
    }
    return best;
}

Eigen::Isometry3d fuse_poses(const std::vector<Eigen::Isometry3d>& poses) {
    Eigen::Vector3d mean_translation = Eigen::Vector3d::Zero();
    Eigen::Matrix4d scatter = Eigen::Matrix4d::Zero();
    for (const auto& pose : poses) {
        mean_translation += pose.translation();
        const Eigen::Quaterniond q{pose.linear()};
        const Eigen::Vector4d v{q.w(), q.x(), q.y(), q.z()};
        scatter += v * v.transpose();
    }
    mean_translation /= static_cast<double>(poses.size());

    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> eig{scatter};
    const Eigen::Vector4d avg = eig.eigenvectors().col(3);
    const Eigen::Quaterniond mean_quat =
        Eigen::Quaterniond{avg(0), avg(1), avg(2), avg(3)}.normalized();

    Eigen::Isometry3d out = Eigen::Isometry3d::Identity();
    out.linear() = mean_quat.toRotationMatrix();
    out.translation() = mean_translation;
    return out;
}

bool within_depth_window(
    const Eigen::Isometry3d& anchor, const Eigen::Isometry3d& candidate,
    const TargetEstimator::DepthConfirmationConfig& cfg) {
    const double center_diff = (candidate.translation() - anchor.translation()).norm();
    const double dot = std::clamp(anchor.linear().col(2).dot(candidate.linear().col(2)), -1., 1.);
    const double axis_diff_deg = std::acos(dot) * kRadToDeg;
    return center_diff <= cfg.max_center_deviation && axis_diff_deg <= cfg.max_axis_deviation_deg;
}

} // namespace

struct TargetEstimator::Impl {
    Config config;
    detection::Detector detector;
    registration::Registration registration;
    tracking::Tracker tracker;
    verification::DepthCheck depth_check;
    Initialization initialization;
    bool tracker_started = false;
    // 最近一次得到的位姿（底座系），本帧没有结果时沿用
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();

    DepthHubEstimator depth_hub;
    Status depth_status = Status::kIdle;
    Initialization::Clock::time_point depth_begin_time{};
    std::vector<Eigen::Isometry3d> depth_window;
    std::vector<Eigen::Isometry3d> depth_hub_window;
    Eigen::Isometry3d depth_reference_pose = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d depth_hub_reference_pose = Eigen::Isometry3d::Identity();
    std::array<Eigen::Vector3d, 6> last_hub_hex_corners{};
    bool last_has_hub_hex = false;
    std::size_t slot_cursor = 0;
    bool advance_slot_on_next_start = false;
    int depth_consecutive_misses = 0;

    [[nodiscard]] Status current_status() const noexcept {
        return config.mode == Mode::kDepth ? depth_status : initialization.status();
    }

    std::expected<void, std::string>
        initialize(const std::string& mesh_path, const Config& new_config) {
        config = new_config;
        if (config.threads > 0)
            omp_set_num_threads(config.threads);

        if (config.mode == Mode::kDepth) {
            if (config.target_slots.empty())
                return std::unexpected{"Parameter 'target_slots' must not be empty"};
            for (int slot : config.target_slots) {
                if (slot < 0 || slot >= 6) {
                    return std::unexpected{
                        "Slot index must be in [0, 5], got " + std::to_string(slot)};
                }
            }
            if (config.depth_confirmation.confirmation_frames <= 0) {
                return std::unexpected{
                    "Parameter 'depth_confirmation_frames' must be positive"};
            }
            if (config.depth_confirmation.timeout_s <= 0.0) {
                return std::unexpected{"Parameter 'depth_timeout_s' must be positive"};
            }
            if (config.depth_confirmation.max_consecutive_misses < 0) {
                return std::unexpected{
                    "Parameter 'depth_max_consecutive_misses' must be non-negative"};
            }
            auto depth_cfg = config.depth_hub;
            depth_cfg.camera = config.camera;
            if (const auto result = depth_hub.initialize(mesh_path, depth_cfg); !result)
                return std::unexpected{
                    "Failed to initialize depth hub estimator: " + result.error()};
            slot_cursor = 0;
            advance_slot_on_next_start = false;
            depth_status = Status::kIdle;
            depth_window.clear();
            depth_hub_window.clear();
            depth_consecutive_misses = 0;
            depth_reference_pose = Eigen::Isometry3d::Identity();
            depth_hub_reference_pose = Eigen::Isometry3d::Identity();
            last_has_hub_hex = false;
            return {};
        }

        auto tracker_config = config.tracker;
        tracker_config.camera = config.camera;
        if (config.threads > 0)
            config.detector.infer_threads = config.threads;

        if (const auto result = detector.initialize(config.detector); !result)
            return std::unexpected{"Failed to initialize the detector: " + result.error()};
        if (const auto result = registration.initialize(mesh_path, config.registration); !result)
            return std::unexpected{"Failed to initialize the registration: " + result.error()};
        if (const auto result = tracker.initialize(tracker_config); !result)
            return std::unexpected{"Failed to initialize the tracker: " + result.error()};

        auto mesh = geometry::load_binary_stl(mesh_path);
        if (!mesh)
            return std::unexpected{"Failed to load the mesh: " + mesh.error()};
        depth_check = verification::DepthCheck{std::move(*mesh), config.depth_check};

        initialization = Initialization{config.initialization};
        return {};
    }

    // 跟踪结果的可信判定：按 v1 的监督器，只取深度检查相关的判据。
    // 位姿相对上一帧的跳变由确认窗口覆盖，检测框 IoU 需要每帧跑检测，两者都不在这里判断
    [[nodiscard]] bool is_trusted(const Eigen::Isometry3d& pose, const cv::Mat& depth) const {
        const auto box = depth_check.projected_box(config.camera, pose);
        if (box.empty())
            return false;
        const auto quality = depth_check.check(depth, config.camera, box, {}, pose);

        // 只看未被遮挡的像素：支持和空闲空间违例
        const auto unoccluded_ratio = quality.support_ratio + quality.free_space_ratio;
        const auto unoccluded = static_cast<double>(quality.valid_pixels) * unoccluded_ratio;
        if (unoccluded < static_cast<double>(config.trust.min_unoccluded_pixels))
            return false;
        if (unoccluded_ratio < config.trust.min_unoccluded_ratio)
            return false;
        if (quality.free_space_ratio / unoccluded_ratio > config.trust.max_free_space_ratio)
            return false;

        const auto closed = depth_check.end_observed_ratios(depth, config.camera, pose).closed;
        return closed >= config.trust.min_closed_end_observed_ratio;
    }

    void start(Initialization::Clock::time_point now) noexcept {
        if (config.mode == Mode::kDepth) {
            if (advance_slot_on_next_start && !config.target_slots.empty()) {
                slot_cursor = (slot_cursor + 1) % config.target_slots.size();
                advance_slot_on_next_start = false;
            }
            depth_status = Status::kInitializing;
            depth_begin_time = now;
            depth_window.clear();
            depth_hub_window.clear();
            depth_consecutive_misses = 0;
            depth_reference_pose = Eigen::Isometry3d::Identity();
            depth_hub_reference_pose = Eigen::Isometry3d::Identity();
            last_has_hub_hex = false;
            pose = Eigen::Isometry3d::Identity();
            return;
        }
        initialization.start(now);
        tracker_started = false;
        pose = Eigen::Isometry3d::Identity();
    }

    void reset() noexcept {
        if (config.mode == Mode::kDepth) {
            depth_status = Status::kIdle;
            slot_cursor = 0;
            advance_slot_on_next_start = false;
            depth_window.clear();
            depth_hub_window.clear();
            depth_consecutive_misses = 0;
            depth_reference_pose = Eigen::Isometry3d::Identity();
            depth_hub_reference_pose = Eigen::Isometry3d::Identity();
            last_has_hub_hex = false;
            pose = Eigen::Isometry3d::Identity();
            return;
        }
        initialization.reset();
        tracker_started = false;
        pose = Eigen::Isometry3d::Identity();
    }

    auto update_depth(
        const cv::Mat& depth, const Eigen::Isometry3d& camera_to_base,
        Initialization::Clock::time_point now) -> Output {
        const int active_slot = config.target_slots[slot_cursor];
        if (depth_status == Status::kIdle || depth_status == Status::kFailed)
            return Output{.status = depth_status, .target_slot = active_slot};

        if (depth_status == Status::kReady) {
            return Output{
                .status = Status::kReady,
                .reference_pose = depth_reference_pose,
                .pose = depth_reference_pose,
                .pose_valid = true,
                .hub_pose = depth_hub_reference_pose,
                .hub_pose_valid = true,
                .target_slot = active_slot,
                .hub_hex_corners_base = last_hub_hex_corners,
                .has_hub_hex = last_has_hub_hex};
        }

        if (now - depth_begin_time
            > std::chrono::duration<double>{config.depth_confirmation.timeout_s}) {
            depth_status = Status::kFailed;
            return Output{.status = Status::kFailed, .target_slot = active_slot};
        }

        const auto frame_res = depth_hub.estimate(depth, camera_to_base, active_slot);
        if (!frame_res) {
            ++depth_consecutive_misses;
            if (depth_consecutive_misses > config.depth_confirmation.max_consecutive_misses) {
                depth_window.clear();
                depth_hub_window.clear();
            }
            return Output{
                .status = Status::kInitializing,
                .pose = pose,
                .pose_valid = false,
                .target_slot = active_slot};
        }

        pose = frame_res->unit_pose_base;
        last_hub_hex_corners = frame_res->hub_hex_corners_base;
        last_has_hub_hex = frame_res->has_hub_hex;

        if (!depth_window.empty()) {
            const Eigen::Isometry3d anchor = fuse_poses(depth_window);
            if (!within_depth_window(anchor, frame_res->unit_pose_base, config.depth_confirmation)) {
                ++depth_consecutive_misses;
                if (depth_consecutive_misses <= config.depth_confirmation.max_consecutive_misses) {
                    return Output{
                        .status = Status::kInitializing,
                        .pose = frame_res->unit_pose_base,
                        .pose_valid = true,
                        .hub_pose = frame_res->hub_pose_base,
                        .hub_pose_valid = true,
                        .target_slot = active_slot,
                        .hub_hex_corners_base = last_hub_hex_corners,
                        .has_hub_hex = last_has_hub_hex};
                }
                depth_window.clear();
                depth_hub_window.clear();
            }
        }
        depth_consecutive_misses = 0;
        depth_window.push_back(frame_res->unit_pose_base);
        depth_hub_window.push_back(frame_res->hub_pose_base);

        if (static_cast<int>(depth_window.size())
            >= config.depth_confirmation.confirmation_frames) {
            const Eigen::Isometry3d fused = fuse_poses(depth_window);
            const Eigen::Isometry3d fused_hub = fuse_poses(depth_hub_window);
            depth_reference_pose = fused;
            depth_hub_reference_pose = fused_hub;
            pose = fused;
            depth_status = Status::kReady;
            advance_slot_on_next_start = true;
            return Output{
                .status = Status::kReady,
                .reference_pose = fused,
                .pose = fused,
                .pose_valid = true,
                .hub_pose = fused_hub,
                .hub_pose_valid = true,
                .target_slot = active_slot,
                .hub_hex_corners_base = last_hub_hex_corners,
                .has_hub_hex = last_has_hub_hex};
        }

        return Output{
            .status = Status::kInitializing,
            .pose = frame_res->unit_pose_base,
            .pose_valid = true,
            .hub_pose = frame_res->hub_pose_base,
            .hub_pose_valid = true,
            .target_slot = active_slot,
            .hub_hex_corners_base = last_hub_hex_corners,
            .has_hub_hex = last_has_hub_hex};
    }

    auto update(
        const cv::Mat& bgr, const cv::Mat& depth, const Eigen::Isometry3d& camera_to_base,
        Initialization::Clock::time_point now) -> Output {
        if (config.mode == Mode::kDepth)
            return update_depth(depth, camera_to_base, now);

        const auto status = initialization.status();
        if (status != Status::kInitializing && status != Status::kReady)
            return Output{.status = status};

        std::optional<Eigen::Isometry3d> registered;
        std::optional<Eigen::Isometry3d> tracked;
        auto pose_valid = false;

        if (tracker_started) {
            if (const auto result = tracker.track(bgr, depth)) {
                tracked = camera_to_base * result->pose;
                pose_valid = is_trusted(result->pose, depth);
            }
        } else {
            // 每帧检测并配准，直到配准通过。通过后启动跟踪，进入确认窗口
            const auto detections = detector.detect(bgr);
            if (const auto detection = pick_nearest_center(detections, config.camera)) {
                const auto result = registration.register_depth(
                    depth, config.camera, to_roi(detection->box, config.camera), detection->mask);
                if (result) {
                    registered = camera_to_base * result->pose;
                    pose_valid = true;
                    // 启动失败时下一帧重新配准
                    if (tracker.start(result->pose, bgr, depth))
                        tracker_started = true;
                }
            }
        }

        if (tracked)
            pose = *tracked;
        else if (registered)
            pose = *registered;

        auto output = Output{
            .status = initialization.update(registered, tracked, now),
            .pose = pose,
            .pose_valid = pose_valid};
        if (const auto& reference = initialization.reference_pose())
            output.reference_pose = *reference;
        return output;
    }
};

auto TargetEstimator::initialize(const std::string& mesh_path, const Config& config) noexcept
    -> std::expected<void, std::string> try {
    return pimpl_->initialize(mesh_path, config);
} catch (const std::exception& e) {
    return std::unexpected{std::string{"Failed to initialize the target estimator: "} + e.what()};
}

void TargetEstimator::start(Clock::time_point now) noexcept { pimpl_->start(now); }

void TargetEstimator::reset() noexcept { pimpl_->reset(); }

auto TargetEstimator::update(
    const cv::Mat& bgr, const cv::Mat& depth, const Eigen::Isometry3d& camera_to_base,
    Clock::time_point now) noexcept -> Output try {
    return pimpl_->update(bgr, depth, camera_to_base, now);
} catch (const std::exception&) {
    return Output{.status = pimpl_->current_status()};
}

TargetEstimator::TargetEstimator() noexcept
    : pimpl_{std::make_unique<Impl>()} {}

TargetEstimator::~TargetEstimator() noexcept = default;

} // namespace rmcs_energy_trace_v2::estimation
