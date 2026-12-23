#include <gtest/gtest.h>

#include <opencv2/opencv.hpp>
#include "nodes/source/replay/decoded_images.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "lidar_core/messages/temporal_map_types.hpp"
#include "nodes/mapping/color/camera_color_projector.h"
#include "nodes/mapping/color/multi_camera_color_projector.h"

namespace {

using lidar_core::core::CameraColorObservation;
using lidar_core::core::CameraProjectorConfig;
using lidar_core::nodes::CameraColorProjector;

class TempDir {
public:
    TempDir() {
        char tmpl[] = "/tmp/opencode/camera_color_test_XXXXXX";
        char* created = mkdtemp(tmpl);
        if (created != nullptr) path_ = created;
    }
    ~TempDir() {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
        }
    }
    bool valid() const { return !path_.empty(); }
    const std::string& path() const { return path_; }
private:
    std::string path_;
};

void writeText(const std::string& path, const std::string& content) {
    std::ofstream out(path);
    out << content;
}

CameraProjectorConfig makeConfig(const TempDir& tmp) {
    CameraProjectorConfig cfg;
    cfg.image_dir = tmp.path() + "/image";
    cfg.calib_velo_to_cam = tmp.path() + "/calib_velo_to_cam.txt";
    cfg.calib_cam_to_cam = tmp.path() + "/calib_cam_to_cam.txt";
    cfg.camera_index = 2;
    cfg.image_digits = 10;
    cfg.min_depth = 0.5f;
    return cfg;
}

void writeSyntheticAssets(const TempDir& tmp) {
    std::filesystem::create_directories(tmp.path() + "/image");
    writeText(tmp.path() + "/calib_velo_to_cam.txt",
              "R: 1 0 0 0 1 0 0 0 1\nT: 0 0 0\n");
    writeText(tmp.path() + "/calib_cam_to_cam.txt",
              "R_rect_00: 1 0 0 0 1 0 0 0 1\n"
              "P_rect_02: 100 0 50 0 0 100 40 0 0 0 1 0\n");

    cv::Mat img(6, 8, CV_8UC3, cv::Scalar(0, 0, 0));
    img.at<cv::Vec3b>(2, 3) = cv::Vec3b(30, 20, 10);  // BGR -> RGB (10,20,30)
    img.at<cv::Vec3b>(0, 0) = cv::Vec3b(1, 2, 3);
    ASSERT_TRUE(cv::imwrite(tmp.path() + "/image/0000000007.png", img));
}

}  // namespace

TEST(CameraColorProjectorTest, LoadsCalibrationAndProjectsPoint) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    writeSyntheticAssets(tmp);

    CameraColorProjector projector(makeConfig(tmp));
    ASSERT_TRUE(projector.loadCalibration());
    EXPECT_TRUE(projector.calibrated());

    cv::FileStorage unused;  // keep OpenCV linked/use in test
    (void)unused;

    CameraColorObservation obs;
    ASSERT_TRUE(projector.loadFrame(7, obs));
    ASSERT_NE(obs.rgb, nullptr);
    EXPECT_EQ(obs.width, 8);
    EXPECT_EQ(obs.height, 6);
    EXPECT_FLOAT_EQ(obs.min_depth, 0.5f);
    EXPECT_FLOAT_EQ(obs.projection[0], 100.0f);
    EXPECT_FLOAT_EQ(obs.projection[2], 50.0f);
    EXPECT_FLOAT_EQ(obs.projection[6], 40.0f);
    EXPECT_FLOAT_EQ(obs.projection[10], 1.0f);

    float u = 0.0f, v = 0.0f, depth = 0.0f;
    ASSERT_TRUE(lidar_core::core::projectLidarPoint(obs.projection, 2.0f, 1.0f, 4.0f,
                                                     u, v, depth));
    EXPECT_NEAR(depth, 4.0f, 1e-5f);
    EXPECT_NEAR(u, 100.0f, 1e-4f);
    EXPECT_NEAR(v, 65.0f, 1e-4f);

    const uint8_t* px = obs.rgb + (2 * obs.width + 3) * 3;
    EXPECT_EQ(px[0], 10);
    EXPECT_EQ(px[1], 20);
    EXPECT_EQ(px[2], 30);
}

TEST(CameraColorProjectorTest, MissingAndMalformedFilesFailSafely) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    CameraColorProjector bad(makeConfig(tmp));
    EXPECT_FALSE(bad.loadCalibration());
    EXPECT_FALSE(bad.calibrated());
    CameraColorObservation obs;
    EXPECT_FALSE(bad.loadFrame(0, obs));

    writeText(tmp.path() + "/calib_velo_to_cam.txt", "R: 1 2 3\nT: 0 0 0\n");
    writeText(tmp.path() + "/calib_cam_to_cam.txt", "P_rect_02: 1 2 3\n");
    CameraColorProjector malformed(makeConfig(tmp));
    EXPECT_FALSE(malformed.loadCalibration());

    TempDir tmp2;
    ASSERT_TRUE(tmp2.valid());
    writeSyntheticAssets(tmp2);
    CameraColorProjector projector(makeConfig(tmp2));
    ASSERT_TRUE(projector.loadCalibration());
    EXPECT_FALSE(projector.loadFrame(99, obs));
}

TEST(CameraColorProjectorTest, ComposesTranslationAndCameraIndex) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    std::filesystem::create_directories(tmp.path() + "/image");
    writeText(tmp.path() + "/calib_velo_to_cam.txt",
              "R: 1 0 0 0 1 0 0 0 1\nT: 1 2 3\n");
    writeText(tmp.path() + "/calib_cam_to_cam.txt",
              "R_rect_00: 1 0 0 0 1 0 0 0 1\n"
              "P_rect_02: 10 0 0 0 0 10 0 0 0 0 1 0\n");
    cv::Mat img(2, 2, CV_8UC3, cv::Scalar(0, 0, 0));
    ASSERT_TRUE(cv::imwrite(tmp.path() + "/image/0000000000.png", img));

    CameraColorProjector projector(makeConfig(tmp));
    ASSERT_TRUE(projector.loadCalibration());
    CameraColorObservation obs;
    ASSERT_TRUE(projector.loadFrame(0, obs));
    float u = 0, v = 0, depth = 0;
    // p_cam = p_lidar + T; s = z + 3; u = 10*(x+1)/(z+3).
    ASSERT_TRUE(lidar_core::core::projectLidarPoint(obs.projection, 1.0f, 2.0f, 1.0f,
                                                     u, v, depth));
    EXPECT_NEAR(depth, 4.0f, 1e-5f);
    EXPECT_NEAR(u, 5.0f, 1e-4f);
    EXPECT_NEAR(v, 10.0f, 1e-4f);
}

TEST(MultiCameraColorProjectorTest, LoadsManifestAndSixStyleFrames) {
    TempDir tmp;
    ASSERT_TRUE(tmp.valid());
    std::filesystem::create_directories(tmp.path() + "/images/CAM_FRONT");
    std::filesystem::create_directories(tmp.path() + "/images/CAM_BACK");
    cv::Mat front(4, 5, CV_8UC3, cv::Scalar(0, 0, 0));
    front.at<cv::Vec3b>(1, 2) = cv::Vec3b(30, 20, 10);  // BGR -> RGB (10,20,30)
    ASSERT_TRUE(cv::imwrite(tmp.path() + "/images/CAM_FRONT/000000.png", front));
    cv::Mat back(4, 5, CV_8UC3, cv::Scalar(0, 0, 0));
    back.at<cv::Vec3b>(0, 0) = cv::Vec3b(1, 2, 3);  // BGR -> RGB (3,2,1)
    ASSERT_TRUE(cv::imwrite(tmp.path() + "/images/CAM_BACK/000000.png", back));

    writeText(tmp.path() + "/cameras.json",
              "{\"scene\":\"scene-test\",\"frames\":["
              "{\"frame_id\":0,\"cameras\":["
              "{\"name\":\"CAM_FRONT\",\"image\":\"images/CAM_FRONT/000000.png\","
              "\"projection\":[100,0,50,0,0,100,40,0,0,0,1,0]},"
              "{\"name\":\"CAM_BACK\",\"image\":\"images/CAM_BACK/000000.png\","
              "\"projection\":[1,0,0,0,0,1,0,0,0,0,1,0]}]}]}");

    lidar_core::core::CameraProjectorConfig mcfg;
    mcfg.manifest_path = tmp.path() + "/cameras.json";
    mcfg.min_depth = 0.2f;
    lidar_core::nodes::MultiCameraColorProjector proj(mcfg);
    ASSERT_TRUE(proj.loadManifest());
    EXPECT_TRUE(proj.loaded());
    EXPECT_EQ(proj.frameCount(), 1u);
    EXPECT_EQ(proj.cameraCount(), 2u);

    std::vector<CameraColorObservation> views;
    ASSERT_TRUE(proj.loadFrame(0, views));
    ASSERT_EQ(views.size(), 2u);
    EXPECT_EQ(views[0].width, 5);
    EXPECT_EQ(views[0].height, 4);
    EXPECT_FLOAT_EQ(views[0].projection[0], 100.0f);
    const uint8_t* px = views[0].rgb + (1 * 5 + 2) * 3;
    EXPECT_EQ(px[0], 10);
    EXPECT_EQ(px[1], 20);
    EXPECT_EQ(px[2], 30);
    const uint8_t* px2 = views[1].rgb;
    EXPECT_EQ(px2[0], 3);
    EXPECT_EQ(px2[1], 2);
    EXPECT_EQ(px2[2], 1);
    EXPECT_FLOAT_EQ(views[1].min_depth, 0.2f);

    lidar_core::core::DecodedImages cache{};
    cache.bgr.emplace(tmp.path()+"/images/CAM_FRONT/000000.png",
                      cv::Mat(4,5,CV_8UC3,cv::Scalar(4,5,6)));
    lidar_core::nodes::MultiCameraColorProjector::ImageBuffers buffers;
    ASSERT_TRUE(proj.loadFrame(0,views,buffers,&cache));
    ASSERT_EQ(views.size(),2u);
    EXPECT_EQ(views[0].rgb[0],6);
    EXPECT_EQ(views[1].rgb[0],3);  // absent from cache, read from file
    cache.frame_id = 1;
    ASSERT_TRUE(proj.loadFrame(0,views,buffers,&cache));
    EXPECT_EQ(views[0].rgb[(1*5+2)*3],10);

    std::vector<CameraColorObservation> missing;
    EXPECT_FALSE(proj.loadFrame(99, missing));

    lidar_core::core::CameraProjectorConfig bad_cfg;
    bad_cfg.manifest_path = tmp.path() + "/missing.json";
    lidar_core::nodes::MultiCameraColorProjector bad(bad_cfg);
    EXPECT_FALSE(bad.loadManifest());
}
