#include "i3system_TE.h"
#include "opencv2/core/core.hpp"
#include "opencv2/highgui/highgui.hpp"
#include "opencv2/imgproc/imgproc.hpp"
#include "opencv2/calib3d/calib3d.hpp"
#include "opencv2/features2d.hpp"
#include <iostream>
#include <vector>
#include <memory>
#include <limits>
#include <thread>
#include <mutex>
#include <atomic>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <ctime>
#include <onnxruntime_cxx_api.h>

using namespace cv;
using namespace std;
using namespace i3;

// ============================================================================
// enums and constants
// ============================================================================

enum class BlendMode {
    Normal = 0,
    Threshold = 1,
    HighDefTexture = 2,
    GuidedFilter = 3
};

// ============================================================================
// Camera Interfaces & Implementations
// ============================================================================

// General camera interface
class ICamera {
public:
    virtual ~ICamera() = default;
    virtual bool connect() = 0;
    virtual void disconnect() = 0;
    virtual bool isConnected() const = 0;
    virtual bool getFrame(Mat& frame) = 0;
};

// Camera implementation for the thermal camera
class ThermalCamera : public ICamera {
public:
    ThermalCamera() = default;
    ~ThermalCamera() override { disconnect(); }

    bool connect() override {
        if (m_device) return true; // already connected

        cout << "[Thermal] Scanning for TE-Q2 device..." << endl;
        TEScanData devices[MAX_USB_NUM];
        if (ScanTE(devices) > 0) {
            for (int i = 0; i < MAX_USB_NUM; ++i) {
                if (devices[i].bDevCon == 1 && devices[i].nProdVer == 0) {
                    cout << "[Thermal] Found compatible device. Connecting..." << endl;
                    m_device = OpenTE_B(I3_TE_Q2, i);
                    if (m_device) {
                        cout << "[Thermal] Successfully connected." << endl;
                        return true;
                    }
                }
            }
        }
        cerr << "[Thermal] Failed to find or connect to a TE-Q2 device." << endl;
        return false;
    }

    void disconnect() override {
        if (m_device) {
            m_device->CloseTE();
            m_device = nullptr;
            cout << "[Thermal] Disconnected." << endl;
        }
    }

    bool isConnected() const override { return m_device != nullptr; }

    bool getFrame(Mat& frame) override {
        if (!isConnected()) return false;

        int width = m_device->GetImageWidth();
        int height = m_device->GetImageHeight();

        m_buffer.resize(width * height);
        if (m_device->RecvImage(m_buffer.data()) == 1) {
            frame = Mat(height, width, CV_16UC1, m_buffer.data()).clone();
            return true;
        }
        return false;
    }

    void doCalibration() {
        if (!isConnected()) {
            cout << "[Thermal] Cannot calibrate: not connected." << endl;
            return;
        }
        if (m_device->ShutterCalibrationOn() == 1) {
            cout << "[Thermal] Calibration successful." << endl;
        } else {
            cerr << "[Thermal] Calibration failed." << endl;
        }
    }

private:
    TE_B* m_device = nullptr;
    vector<unsigned short> m_buffer;
};

// Implementation for the RGB Camera
// Using OpenCV
class RGBCamera : public ICamera {
public:
    explicit RGBCamera(int cameraIndex = 0) : m_cameraIndex(cameraIndex) {}
    ~RGBCamera() override { disconnect(); }

    bool connect() override {
        if (m_cap.isOpened()) return true;

        cout << "[RGB] Opening camera at index " << m_cameraIndex << "..." << endl;
        m_cap.open(m_cameraIndex);
        if (m_cap.isOpened()) {
            cout << "[RGB] Successfully connected." << endl;
            return true;
        }
        cerr << "[RGB] Failed to open camera." << endl;
        return false;
    }

    void disconnect() override {
        if (m_cap.isOpened()) {
            m_cap.release();
            cout << "[RGB] Disconnected." << endl;
        }
    }

    bool isConnected() const override { return m_cap.isOpened(); }

    bool getFrame(Mat& frame) override {
        if (!isConnected()) return false;
        return m_cap.read(frame);
    }

private:
    VideoCapture m_cap;
    int m_cameraIndex;
};

// ============================================================================
// Frame Fuser
// ============================================================================

// Handles the fusion of camera input streams
class FrameFuser {
public:
    FrameFuser() : m_emaMin(-1.0), m_emaMax(-1.0), m_env(ORT_LOGGING_LEVEL_WARNING, "Enhancer") {
        m_sessionOptions.SetIntraOpNumThreads(1);
        try {
            m_enhancerSession = std::make_unique<Ort::Session>(m_env, "thermal_enhancer.onnx", m_sessionOptions);
            m_enhancerLoaded = true;
        } catch (const Ort::Exception& e) {
            cout << "Warning: Could not load thermal_enhancer.onnx. AI Enhancement will be disabled. Error: " << e.what() << endl;
            m_enhancerLoaded = false;
        }
    }

    void resetTemporalSmoothing() {
        m_emaMin = -1.0;
        m_emaMax = -1.0;
    }

    bool fuse(const Mat& rgbFrame, const Mat& thermalFrame, Mat& fusedFrame, const Mat& homography, int alphaPct, BlendMode mode, int thresholdValue, int colormap, bool aiEnhance) {
        if (rgbFrame.empty() || thermalFrame.empty()) {
            return false;
        }

        Mat processedThermal = thermalFrame.clone();

        // Add ai enhancement if activated and if a model is loaded
        if (aiEnhance && m_enhancerLoaded) {
            processedThermal = applyAIEnhancement(processedThermal);
        }

        normalizeThermal(processedThermal, mode, colormap);

        Mat alignedThermal, alignedThermal8Bit;
        alignThermalImage(rgbFrame.size(), homography, alignedThermal, alignedThermal8Bit);

        applyBlendMode(rgbFrame, alignedThermal, alignedThermal8Bit, fusedFrame, alphaPct, mode, thresholdValue, colormap);

        return true;
    }

private:
    double m_emaMin;
    double m_emaMax;
    Mat m_thermal8Bit;
    Mat m_thermalColored;

    Ort::Env m_env;
    Ort::SessionOptions m_sessionOptions;
    std::unique_ptr<Ort::Session> m_enhancerSession;
    bool m_enhancerLoaded = false;

    Mat applyAIEnhancement(const Mat& thermalFrame) {
        if (!m_enhancerLoaded || !m_enhancerSession) return thermalFrame;

        // Convert 16-bit thermal to 32-bit float [0, 1] for the neural network
        Mat floatFrame;
        thermalFrame.convertTo(floatFrame, CV_32FC1, 1.0 / 65535.0);

        Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        vector<int64_t> inputDims = {1, 1, floatFrame.rows, floatFrame.cols};
        vector<Ort::Value> inputTensors;
        inputTensors.push_back(Ort::Value::CreateTensor<float>(memoryInfo, (float*)floatFrame.data, floatFrame.total(), inputDims.data(), inputDims.size()));

        const char* inputNames[] = {"input"};
        const char* outputNames[] = {"output"};

        try {
            auto outputTensors = m_enhancerSession->Run(Ort::RunOptions{nullptr}, inputNames, inputTensors.data(), 1, outputNames, 1);

            // Dynamically read the output size to support super resolution models which upscale the image matrix
            auto outShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();
            int outRows = outShape[2];
            int outCols = outShape[3];

            float* outData = outputTensors[0].GetTensorMutableData<float>();
            Mat outFrame(outRows, outCols, CV_32FC1, outData);

            Mat result16;
            // The model is trained to output [0, 1] range... So we convert it back to 16bit
            outFrame.convertTo(result16, CV_16UC1, 65535.0);
            return result16;
        } catch (const Ort::Exception& e) {
            cout << "AI Enhancement failed: " << e.what() << endl;
            return thermalFrame;
        }
    }

    void normalizeThermal(const Mat& thermalFrame, BlendMode mode, int colormap) {
        if (mode == BlendMode::Threshold) {
            // For Threshold mode disable normalization to keep an absolute threshold scale
            // Just scale the 16-bit range down to 8-bit
            thermalFrame.convertTo(m_thermal8Bit, CV_8U, 255.0 / 65535.0);
        } else {
            double currentMin, currentMax;
            minMaxLoc(thermalFrame, &currentMin, &currentMax);

            // Temporal smoothing to resolve flickering using ema
            const double emaAlpha = 0.05;
            if (m_emaMin < 0 || m_emaMax < 0) {
                m_emaMin = currentMin;
                m_emaMax = currentMax;
            } else {
                m_emaMin = (1.0 - emaAlpha) * m_emaMin + emaAlpha * currentMin;
                m_emaMax = (1.0 - emaAlpha) * m_emaMax + emaAlpha * currentMax;
            }

            if (m_emaMax > m_emaMin) {
                double scale = 255.0 / (m_emaMax - m_emaMin);
                double shift = -m_emaMin * scale;
                thermalFrame.convertTo(m_thermal8Bit, CV_8U, scale, shift);
            } else {
                thermalFrame.convertTo(m_thermal8Bit, CV_8U, 255.0 / 65535.0);
            }
        }

        applyColorMap(m_thermal8Bit, m_thermalColored, colormap);
    }

    void alignThermalImage(const Size& targetSize, const Mat& homography, Mat& alignedColored, Mat& aligned8Bit) {
        if (!homography.empty()) {
            warpPerspective(m_thermalColored, alignedColored, homography, targetSize);
            warpPerspective(m_thermal8Bit, aligned8Bit, homography, targetSize);
        } else {
            resize(m_thermalColored, alignedColored, targetSize);
            resize(m_thermal8Bit, aligned8Bit, targetSize);
        }
    }

    void applyBlendMode(const Mat& rgbFrame, const Mat& alignedThermal, const Mat& alignedThermal8Bit, Mat& fusedFrame, int alphaPct, BlendMode mode, int thresholdValue, int colormap) {
        double alpha = alphaPct / 100.0;

        switch (mode) {
            case BlendMode::Normal: {
                addWeighted(rgbFrame, 1.0 - alpha, alignedThermal, alpha, 0.0, fusedFrame);
                break;
            }
            case BlendMode::Threshold: {
                fusedFrame = rgbFrame.clone();
                Mat mask, blended;
                threshold(alignedThermal8Bit, mask, thresholdValue, 255, THRESH_BINARY);
                addWeighted(rgbFrame, 1.0 - alpha, alignedThermal, alpha, 0.0, blended);
                blended.copyTo(fusedFrame, mask);
                break;
            }
            case BlendMode::HighDefTexture: {
                Mat rgbGray, thermalHSV;
                cvtColor(rgbFrame, rgbGray, COLOR_BGR2GRAY);
                cvtColor(alignedThermal, thermalHSV, COLOR_BGR2HSV);

                vector<Mat> hsvChannels;
                split(thermalHSV, hsvChannels);

                hsvChannels[2] = rgbGray;

                merge(hsvChannels, thermalHSV);
                cvtColor(thermalHSV, fusedFrame, COLOR_HSV2BGR);
                break;
            }
            case BlendMode::GuidedFilter: {
                // We use the RGB frame as a guide to tell a smoothing algorithm
                // where the real physical edges are in the scene

                Mat rgbGray, thermalGray;
                cvtColor(rgbFrame, rgbGray, COLOR_BGR2GRAY);
                cvtColor(alignedThermal, thermalGray, COLOR_BGR2GRAY);

                // Convert both to float for precision math
                Mat p_float, I_float;
                thermalGray.convertTo(p_float, CV_32F, 1.0/255.0); // p = input image to filter (thermal)
                rgbGray.convertTo(I_float, CV_32F, 1.0/255.0);     // I = guidance image (rgb)

                // Fast Guided Filter implementation (He et al. 2013)
                int r = 8;        // Radius of local window (how much to smooth the plains)
                double eps = 0.9; // Regularization (how strictly to follow the RGB edges)

                // mean of I, p, I*p, I*I
                Mat mean_I, mean_p, mean_Ip, mean_II;
                boxFilter(I_float, mean_I, CV_32F, Size(r, r));
                boxFilter(p_float, mean_p, CV_32F, Size(r, r));
                boxFilter(I_float.mul(p_float), mean_Ip, CV_32F, Size(r, r));
                boxFilter(I_float.mul(I_float), mean_II, CV_32F, Size(r, r));

                // covariance and variance
                Mat cov_Ip = mean_Ip - mean_I.mul(mean_p);
                Mat var_I  = mean_II - mean_I.mul(mean_I);

                // linear coefficients a, b
                Mat a = cov_Ip / (var_I + eps);
                Mat b = mean_p - a.mul(mean_I);

                // mean of a and b
                Mat mean_a, mean_b;
                boxFilter(a, mean_a, CV_32F, Size(r, r));
                boxFilter(b, mean_b, CV_32F, Size(r, r));

                // final filtered output: q = mean_a * I + mean_b
                Mat q = mean_a.mul(I_float) + mean_b;

                // convert the guided filtered image back to 8-bit
                Mat guidedThermal8Bit;
                q.convertTo(guidedThermal8Bit, CV_8U, 255.0);

                // colorize guided thermal result then inject only grayscale scene texture
                // works just like the high texture mode
                Mat thermalColored, thermalHSV;
                applyColorMap(guidedThermal8Bit, thermalColored, colormap);
                cvtColor(thermalColored, thermalHSV, COLOR_BGR2HSV);

                vector<Mat> hsvChannels;
                split(thermalHSV, hsvChannels);
                hsvChannels[2] = rgbGray; // Inject RGB texture
                merge(hsvChannels, thermalHSV);

                Mat fusedHighDef;
                cvtColor(thermalHSV, fusedHighDef, COLOR_HSV2BGR);

                // Keep thermal colormap semantics
                // no RGB color blending in this mode
                // adding colors from the RGB image could make the image
                // hard to interpret
                fusedFrame = fusedHighDef;
                break;
            }
        }
    }
};

// ============================================================================
// Main Controller
// ============================================================================

class DualFusionApp {
public:
    DualFusionApp() : m_thermalCam(make_unique<ThermalCamera>()) {}

    ~DualFusionApp() { stopThreads(); }

    void run() {
        cout << "Initializing Dual Fusion Application..." << endl;

        if (!initializeCameras()) return;

        loadCalibration("calibration.yml");

        startThreads();
        setupUserInterface();
        mainLoop();
        stopThreads();
    }

private:
    unique_ptr<ThermalCamera> m_thermalCam;
    unique_ptr<RGBCamera> m_rgbCam;
    FrameFuser m_fuser;

    // concurrency
    thread m_thermalThread;
    thread m_rgbThread;
    atomic<bool> m_stopThreads{false};
    mutex m_thermalMutex;
    Mat m_latestThermalFrame;
    atomic<uint64_t> m_thermalFrameCounter{0};
    mutex m_rgbMutex;
    Mat m_latestRgbFrame;
    atomic<uint64_t> m_rgbFrameCounter{0};

    // current fused frame for screenshot capture
    mutex m_fusedFrameMutex;
    Mat m_currentFusedFrame;

    // state and ui config
    const string WINDOW_NAME = "Dual Stream Fusion";
    int m_alpha = 50;
    int m_threshold = 200;
    BlendMode m_mode = BlendMode::Normal;
    int m_colormap = COLORMAP_INFERNO;
    bool m_aiEnhance = false;

    enum class CalibMethod {
        Rectangle,
        FourPoint
    };
    CalibMethod m_calibMethod = CalibMethod::Rectangle;

    // calibration
    bool m_calibrationMode = false;
    vector<Point2f> m_rgbPoints;
    vector<Point2f> m_thermalPoints;
    Mat m_homography;
    Rect m_overlapRect;

    // bounding box dragging state
    bool m_isDraggingRGB = false;
    Point2f m_rgbDragStart;
    Point2f m_rgbDragEnd;

    bool m_isDraggingThermal = false;
    Point2f m_thermalDragStart;
    Point2f m_thermalDragEnd;

    // automated fps benchmark
    static constexpr int BENCHMARK_DURATION_SECONDS = 120;
    static constexpr int COMPUTE_BENCHMARK_FRAME_COUNT = 120;
    const vector<BlendMode> m_benchmarkModes = {
        BlendMode::Normal,
        BlendMode::Threshold,
        BlendMode::HighDefTexture,
        BlendMode::GuidedFilter
    };
    bool m_benchmarkActive = false;
    size_t m_benchmarkModeIndex = 0;
    chrono::steady_clock::time_point m_benchmarkSecondStart;
    int m_benchmarkFramesInCurrentSecond = 0;
    vector<double> m_benchmarkFpsSamples;

    // automated compute time benchmark
    // will be measured in ms per frame
    bool m_computeBenchmarkActive = false;
    size_t m_computeBenchmarkModeIndex = 0;
    vector<double> m_computeMsSamples;

    string blendModeDisplayName(BlendMode mode) const {
        switch (mode) {
            case BlendMode::Normal: return "Normal";
            case BlendMode::Threshold: return "Threshold";
            case BlendMode::HighDefTexture: return "HighDefTexture";
            case BlendMode::GuidedFilter: return "GuidedFilter";
        }
        return "Unknown";
    }

    string blendModeCsvName(BlendMode mode) const {
        switch (mode) {
            case BlendMode::Normal: return "normal";
            case BlendMode::Threshold: return "threshold";
            case BlendMode::HighDefTexture: return "highdeftexture";
            case BlendMode::GuidedFilter: return "guidedfilter";
        }
        return "unknown";
    }

    void resetBenchmarkModeState() {
        m_benchmarkSecondStart = chrono::steady_clock::now();
        m_benchmarkFramesInCurrentSecond = 0;
        m_benchmarkFpsSamples.clear();
    }

    void saveBenchmarkCsvForCurrentMode() {
        const string fileName = "fps_" + blendModeCsvName(m_mode) + ".csv";
        ofstream out(fileName, ios::trunc);
        if (!out.is_open()) {
            cerr << "Failed to write benchmark CSV: " << fileName << endl;
            return;
        }

        out << "second,fps\n";
        out << fixed << setprecision(2);
        for (size_t i = 0; i < m_benchmarkFpsSamples.size(); ++i) {
            out << (i + 1) << "," << m_benchmarkFpsSamples[i] << "\n";
        }
        out.close();

        cout << "Saved benchmark CSV for " << blendModeDisplayName(m_mode)
             << ": " << fileName << endl;
    }

    void startBenchmark() {
        m_benchmarkActive = true;
        m_benchmarkModeIndex = 0;
        m_mode = m_benchmarkModes[m_benchmarkModeIndex];
        resetBenchmarkModeState();

        cout << "\n[Benchmark] Started. Each mode runs for "
             << BENCHMARK_DURATION_SECONDS
             << " seconds with 1 FPS datapoint per second." << endl;
        cout << "[Benchmark] Running mode: " << blendModeDisplayName(m_mode) << endl;
    }

    void stopBenchmark() {
        if (!m_benchmarkActive) return;
        saveBenchmarkCsvForCurrentMode();
        m_benchmarkActive = false;
        cout << "[Benchmark] Stopped by user. Partial results saved." << endl;
    }

    void advanceBenchmarkMode() {
        saveBenchmarkCsvForCurrentMode();

        ++m_benchmarkModeIndex;
        if (m_benchmarkModeIndex >= m_benchmarkModes.size()) {
            m_benchmarkActive = false;
            cout << "[Benchmark] Completed all modes." << endl;
            return;
        }

        m_mode = m_benchmarkModes[m_benchmarkModeIndex];
        resetBenchmarkModeState();
        cout << "[Benchmark] Switching to mode: " << blendModeDisplayName(m_mode) << endl;
    }

    void updateBenchmarkTracking() {
        if (!m_benchmarkActive) return;

        ++m_benchmarkFramesInCurrentSecond;
        auto now = chrono::steady_clock::now();

        while (chrono::duration_cast<chrono::seconds>(now - m_benchmarkSecondStart).count() >= 1 &&
               m_benchmarkFpsSamples.size() < BENCHMARK_DURATION_SECONDS) {
            double elapsedSec = chrono::duration<double>(now - m_benchmarkSecondStart).count();
            double fps = elapsedSec > 0.0 ? (m_benchmarkFramesInCurrentSecond / elapsedSec) : 0.0;
            m_benchmarkFpsSamples.push_back(fps);
            m_benchmarkSecondStart += chrono::seconds(1);
            m_benchmarkFramesInCurrentSecond = 0;
        }

        if (m_benchmarkFpsSamples.size() >= BENCHMARK_DURATION_SECONDS) {
            advanceBenchmarkMode();
        }
    }

    void drawBenchmarkOverlay(Mat& frame) {
        if (!m_benchmarkActive) return;

        auto now = chrono::steady_clock::now();
        double elapsedSec = chrono::duration<double>(now - m_benchmarkSecondStart).count();
        double currentFps = elapsedSec > 0.0 ? (m_benchmarkFramesInCurrentSecond / elapsedSec) : 0.0;

        string modeLine = "BENCHMARK: " + blendModeDisplayName(m_mode) + "  " +
                          to_string(m_benchmarkFpsSamples.size()) + "/" +
                          to_string(BENCHMARK_DURATION_SECONDS) + " s";
        string fpsLine = "Current FPS: " + format("%.2f", currentFps);

        putText(frame, modeLine, Point(20, 35), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 255), 2);
        putText(frame, fpsLine, Point(20, 70), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 255), 2);
    }

    void resetComputeBenchmarkModeState() {
        m_computeMsSamples.clear();
    }

    void saveComputeBenchmarkCsvForCurrentMode() {
        const string fileName = "compute_ms_" + blendModeCsvName(m_mode) + ".csv";
        ofstream out(fileName, ios::trunc);
        if (!out.is_open()) {
            cerr << "Failed to write compute benchmark CSV: " << fileName << endl;
            return;
        }

        out << "frame,compute_ms\n";
        out << fixed << setprecision(3);
        for (size_t i = 0; i < m_computeMsSamples.size(); ++i) {
            out << (i + 1) << "," << m_computeMsSamples[i] << "\n";
        }
        out.close();

        cout << "Saved compute benchmark CSV for " << blendModeDisplayName(m_mode)
             << ": " << fileName << endl;
    }

    void startComputeBenchmark() {
        m_computeBenchmarkActive = true;
        m_computeBenchmarkModeIndex = 0;
        m_mode = m_benchmarkModes[m_computeBenchmarkModeIndex];
        resetComputeBenchmarkModeState();

        cout << "\n[Compute Benchmark] Started. Each mode runs for "
             << COMPUTE_BENCHMARK_FRAME_COUNT
             << " frames with per-frame compute-time samples." << endl;
        cout << "[Compute Benchmark] Running mode: " << blendModeDisplayName(m_mode) << endl;
    }

    void stopComputeBenchmark() {
        if (!m_computeBenchmarkActive) return;
        saveComputeBenchmarkCsvForCurrentMode();
        m_computeBenchmarkActive = false;
        cout << "[Compute Benchmark] Stopped by user. Partial results saved." << endl;
    }

    void advanceComputeBenchmarkMode() {
        saveComputeBenchmarkCsvForCurrentMode();

        ++m_computeBenchmarkModeIndex;
        if (m_computeBenchmarkModeIndex >= m_benchmarkModes.size()) {
            m_computeBenchmarkActive = false;
            cout << "[Compute Benchmark] Completed all modes." << endl;
            return;
        }

        m_mode = m_benchmarkModes[m_computeBenchmarkModeIndex];
        resetComputeBenchmarkModeState();
        cout << "[Compute Benchmark] Switching to mode: " << blendModeDisplayName(m_mode) << endl;
    }

    void updateComputeBenchmarkTracking(double computeMs) {
        if (!m_computeBenchmarkActive) return;

        m_computeMsSamples.push_back(computeMs);
        if (m_computeMsSamples.size() >= COMPUTE_BENCHMARK_FRAME_COUNT) {
            advanceComputeBenchmarkMode();
        }
    }

    void drawComputeBenchmarkOverlay(Mat& frame) {
        if (!m_computeBenchmarkActive) return;

        double lastMs = m_computeMsSamples.empty() ? 0.0 : m_computeMsSamples.back();
        string modeLine = "COMPUTE BENCH: " + blendModeDisplayName(m_mode) + "  " +
                          to_string(m_computeMsSamples.size()) + "/" + to_string(COMPUTE_BENCHMARK_FRAME_COUNT) + " frames";
        string msLine = "Last compute: " + format("%.3f ms", lastMs);

        putText(frame, modeLine, Point(20, 105), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(255, 255, 0), 2);
        putText(frame, msLine, Point(20, 140), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(255, 255, 0), 2);
    }

    void calculateOverlapRect(Size thermalSize, Size rgbSize) {
        vector<Point2f> thermalCorners(4);
        thermalCorners[0] = Point2f(0, 0);
        thermalCorners[1] = Point2f(thermalSize.width, 0);
        thermalCorners[2] = Point2f(thermalSize.width, thermalSize.height);
        thermalCorners[3] = Point2f(0, thermalSize.height);

        vector<Point2f> transformedCorners(4);
        perspectiveTransform(thermalCorners, transformedCorners, m_homography);

        // find inner bounding box of the warped thermal image within the RGB frame
        // i'm using a 3px safety markin
        int margin = 3;
        float left = max(0.0f, max(transformedCorners[0].x, transformedCorners[3].x)) + margin;
        float top = max(0.0f, max(transformedCorners[0].y, transformedCorners[1].y)) + margin;
        float right = min((float)rgbSize.width, min(transformedCorners[1].x, transformedCorners[2].x)) - margin;
        float bottom = min((float)rgbSize.height, min(transformedCorners[2].y, transformedCorners[3].y)) - margin;

        if (left < right && top < bottom) {
            m_overlapRect = Rect(Point(left, top), Point(right, bottom));
            cout << "Overlap Crop Region Calculated: " << m_overlapRect << endl;
        } else {
            m_overlapRect = Rect(); // Fallback if invalid
            cout << "Warning: Could not calculate valid overlap crop region." << endl;
        }
    }

    void runSiftCalibration(const Mat& rgbFrame, const Mat& thermalFrame) {
        cout << "\n--- Running Experimental SIFT Calibration ---" << endl;

        Mat rgbGray, thermal8Bit;
        cvtColor(rgbFrame, rgbGray, COLOR_BGR2GRAY);

        double minVal, maxVal;
        minMaxLoc(thermalFrame, &minVal, &maxVal);
        if (maxVal > minVal) {
            thermalFrame.convertTo(thermal8Bit, CV_8U, 255.0 / (maxVal - minVal), -minVal * 255.0 / (maxVal - minVal));
        } else {
            thermalFrame.convertTo(thermal8Bit, CV_8U, 255.0 / 65535.0);
        }

        Ptr<SIFT> sift = SIFT::create();
        vector<KeyPoint> keypoints_rgb, keypoints_thermal;
        Mat descriptors_rgb, descriptors_thermal;

        sift->detectAndCompute(rgbGray, noArray(), keypoints_rgb, descriptors_rgb);
        sift->detectAndCompute(thermal8Bit, noArray(), keypoints_thermal, descriptors_thermal);

        if (descriptors_rgb.empty() || descriptors_thermal.empty()) {
            cout << "SIFT failed: Could not find descriptors in one or both images." << endl;
            return;
        }

        BFMatcher matcher(NORM_L2);
        vector<vector<DMatch>> knn_matches;
        matcher.knnMatch(descriptors_thermal, descriptors_rgb, knn_matches, 2);

        const float ratio_thresh = 0.7f;
        vector<DMatch> good_matches;
        for (size_t i = 0; i < knn_matches.size(); i++) {
            if (knn_matches[i][0].distance < ratio_thresh * knn_matches[i][1].distance) {
                good_matches.push_back(knn_matches[i][0]);
            }
        }

        cout << "SIFT found " << good_matches.size() << " good matches." << endl;

        if (good_matches.size() < 4) {
            cout << "SIFT failed: Not enough good matches found (need at least 4)." << endl;
            return;
        }

        vector<Point2f> thermal_pts;
        vector<Point2f> rgb_pts;
        for (size_t i = 0; i < good_matches.size(); i++) {
            thermal_pts.push_back(keypoints_thermal[good_matches[i].queryIdx].pt);
            rgb_pts.push_back(keypoints_rgb[good_matches[i].trainIdx].pt);
        }

        Mat H = findHomography(thermal_pts, rgb_pts, RANSAC);
        if (H.empty()) {
            cout << "SIFT failed: Could not compute homography." << endl;
            return;
        }

        m_homography = H;
        calculateOverlapRect(thermalFrame.size(), rgbFrame.size());
        cout << "SIFT Calibration successful!" << endl;
    }

    void runLoFTRCalibration(const Mat& rgbFrame, const Mat& thermalFrame) {
        cout << "\n--- Running LoFTR AI Calibration ---" << endl;
        string model_path = "loftr.onnx"; // Path to your LoFTR ONNX model

        static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "LoFTR");
        static Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

        Ort::Session session(nullptr);
        try {
            session = Ort::Session(env, model_path.c_str(), session_options);
        } catch (const Ort::Exception& e) {
            cout << "Failed to load LoFTR ONNX model: " << e.what() << endl;
            cout << "Please ensure 'loftr.onnx' is in the working directory." << endl;
            return;
        }

        Size targetSize(640, 480);
        Mat rgbGray, thermal8Bit;
        cvtColor(rgbFrame, rgbGray, COLOR_BGR2GRAY);

        double minVal, maxVal;
        minMaxLoc(thermalFrame, &minVal, &maxVal);
        if (maxVal > minVal) {
            thermalFrame.convertTo(thermal8Bit, CV_8U, 255.0 / (maxVal - minVal), -minVal * 255.0 / (maxVal - minVal));
        } else {
            thermalFrame.convertTo(thermal8Bit, CV_8U, 255.0 / 65535.0);
        }

        Mat gradX, gradY;
        Sobel(rgbGray, gradX, CV_32F, 1, 0, 3);
        Sobel(rgbGray, gradY, CV_32F, 0, 1, 3);
        magnitude(gradX, gradY, rgbGray);
        normalize(rgbGray, rgbGray, 0, 255, NORM_MINMAX, CV_8U);

        Sobel(thermal8Bit, gradX, CV_32F, 1, 0, 3);
        Sobel(thermal8Bit, gradY, CV_32F, 0, 1, 3);
        magnitude(gradX, gradY, thermal8Bit);
        normalize(thermal8Bit, thermal8Bit, 0, 255, NORM_MINMAX, CV_8U);

        Mat img0, img1;
        resize(rgbGray, img0, targetSize);
        resize(thermal8Bit, img1, targetSize);
        img0.convertTo(img0, CV_32FC1, 1.0 / 255.0);
        img1.convertTo(img1, CV_32FC1, 1.0 / 255.0);

        Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        vector<int64_t> inputDims = {1, 1, targetSize.height, targetSize.width};

        vector<Ort::Value> inputTensors;
        inputTensors.push_back(Ort::Value::CreateTensor<float>(memoryInfo, (float*)img0.data, img0.total(), inputDims.data(), inputDims.size()));
        inputTensors.push_back(Ort::Value::CreateTensor<float>(memoryInfo, (float*)img1.data, img1.total(), inputDims.data(), inputDims.size()));

        const char* inputNames[] = {"image0", "image1"};
        const char* outputNames[] = {"keypoints0", "keypoints1", "confidence"};

        cout << "Running LoFTR inference..." << endl;
        vector<Ort::Value> outputTensors;
        try {
            outputTensors = session.Run(Ort::RunOptions{nullptr}, inputNames, inputTensors.data(), 2, outputNames, 3);
        } catch (const Ort::Exception& e) {
            string error_msg = e.what();
            // ONNX throws a Reshape error if 0 matches are found because a dimension becomes 0
            if (error_msg.find("Input shape:{0") != string::npos || error_msg.find("size != 0") != string::npos) {
                cout << "LoFTR found 0 matches. (The RGB and Thermal scenes are too structurally different)." << endl;
            } else {
                cout << "LoFTR Inference failed: " << error_msg << endl;
            }
            return;
        }

        float* kp0_data = outputTensors[0].GetTensorMutableData<float>();
        float* kp1_data = outputTensors[1].GetTensorMutableData<float>();
        float* conf_data = outputTensors[2].GetTensorMutableData<float>();

        auto type_info = outputTensors[0].GetTensorTypeAndShapeInfo();
        int num_matches = type_info.GetShape()[0];

        cout << "LoFTR found " << num_matches << " matches." << endl;
        if (num_matches < 4) {
            cout << "LoFTR failed: Not enough matches found." << endl;
            return;
        }

        vector<Point2f> thermal_pts, rgb_pts;
        const float CONFIDENCE_THRESHOLD = 0.5f; // Adjust based on model

        for (int i = 0; i < num_matches; ++i) {
            if (conf_data[i] >= CONFIDENCE_THRESHOLD) {
                // Map points back to original image dimensions
                // Note: kp0 usually corresponds to image0 (RGB), kp1 to image1 (Thermal)
                float x0 = kp0_data[i * 2 + 0] * (rgbFrame.cols / (float)targetSize.width);
                float y0 = kp0_data[i * 2 + 1] * (rgbFrame.rows / (float)targetSize.height);
                float x1 = kp1_data[i * 2 + 0] * (thermalFrame.cols / (float)targetSize.width);
                float y1 = kp1_data[i * 2 + 1] * (thermalFrame.rows / (float)targetSize.height);

                rgb_pts.push_back(Point2f(x0, y0));
                thermal_pts.push_back(Point2f(x1, y1));
            }
        }

        cout << "Filtered to " << thermal_pts.size() << " confident matches." << endl;
        if (thermal_pts.size() < 4) {
            cout << "LoFTR failed: Not enough confident matches." << endl;
            return;
        }

        Mat H = findHomography(thermal_pts, rgb_pts, RANSAC, 5.0);
        if (H.empty()) {
            cout << "LoFTR failed: Could not compute homography." << endl;
            return;
        }

        m_homography = H;
        calculateOverlapRect(thermalFrame.size(), rgbFrame.size());
        cout << "LoFTR Calibration successful!" << endl;
    }

    void saveCalibration(const string& filename) {
        if (m_homography.empty() || m_overlapRect.area() <= 0) {
            cout << "No valid calibration to save." << endl;
            return;
        }
        FileStorage fs(filename, FileStorage::WRITE);
        fs << "homography" << m_homography;
        fs << "overlap_x" << m_overlapRect.x;
        fs << "overlap_y" << m_overlapRect.y;
        fs << "overlap_width" << m_overlapRect.width;
        fs << "overlap_height" << m_overlapRect.height;
        fs.release();
        cout << "Calibration saved to " << filename << endl;
    }

    void captureScreenshot(const Mat& frame) {
        auto now = chrono::system_clock::now();
        auto time = chrono::system_clock::to_time_t(now);
        auto ms = chrono::duration_cast<chrono::milliseconds>(now.time_since_epoch()) % 1000;

        stringstream ss;
        ss << put_time(localtime(&time), "%Y%m%d_%H%M%S");
        ss << "_" << setfill('0') << setw(3) << ms.count();

        string filename = ss.str() + ".png";

        if (imwrite(filename, frame)) {
            cout << "Screenshot saved: " << filename << endl;
        } else {
            cerr << "Failed to save screenshot: " << filename << endl;
        }
    }

    bool loadCalibration(const string& filename) {
        FileStorage fs(filename, FileStorage::READ);
        if (!fs.isOpened()) return false;

        fs["homography"] >> m_homography;
        int x, y, w, h;
        fs["overlap_x"] >> x;
        fs["overlap_y"] >> y;
        fs["overlap_width"] >> w;
        fs["overlap_height"] >> h;
        m_overlapRect = Rect(x, y, w, h);
        fs.release();

        cout << "Calibration loaded from " << filename << endl;
        return true;
    }

    bool initializeCameras() {
        int rgbIndex = selectRGBCamera();
        if (rgbIndex < 0) {
            cerr << "CRITICAL: No RGB camera selected or found." << endl;
            return false;
        }

        m_rgbCam = make_unique<RGBCamera>(rgbIndex);

        if (!m_thermalCam->connect() || !m_rgbCam->connect()) {
            cerr << "CRITICAL: A camera failed to connect." << endl;
            return false;
        }
        return true;
    }

    void setupUserInterface() {
        namedWindow(WINDOW_NAME, WINDOW_NORMAL);
        setWindowProperty(WINDOW_NAME, WND_PROP_FULLSCREEN, WINDOW_FULLSCREEN);
        createTrackbar("Alpha %", WINDOW_NAME, &m_alpha, 100);
        createTrackbar("Threshold", WINDOW_NAME, &m_threshold, 255);

        cout << "\n=============================================" << endl;
        cout << " Controls:" << endl;
        cout << "   [q/ESC] - Quit" << endl;
        cout << "   [c]     - Thermal Camera Calibration" << endl;
        cout << "   [h]     - Rectangle Drag Calibration" << endl;
        cout << "   [p]     - 4-Point Click Calibration" << endl;
        cout << "   [f]     - Experimental SIFT Calibration" << endl;
        cout << "   [o]     - LoFTR AI Calibration" << endl;
        cout << "   [e]     - AI enhancement" << endl;
        cout << "   [s]     - Save Calibration" << endl;
        cout << "   [l]     - Load Calibration" << endl;
        cout << "   [1]     - Normal Blend Mode" << endl;
        cout << "   [2]     - Threshold Blend Mode" << endl;
        cout << "   [3]     - High-Def Texture Mode (MSX-style)" << endl;
        cout << "   [4]     - Guided Filter Mode" << endl;
        cout << "   [b]     - Start/Stop FPS benchmark (2 min per mode, CSV output)" << endl;
        cout << "   [t]     - Start/Stop compute benchmark (120 frames/mode, ms/frame CSV)" << endl;
        cout << "   [m]     - Cycle Colormaps" << endl;
        cout << "   [SPACE] - Take Screenshot (saved as PNG with timestamp)" << endl;
        cout << "=============================================\n" << endl;
    }

    void mainLoop() {
        Mat thermalFrame, rgbFrame, fusedFrame;
        uint64_t thermalCounter = 0, rgbCounter = 0;
        uint64_t lastDisplayedThermalCounter = 0, lastDisplayedRgbCounter = 0;

        while (!m_stopThreads) {
            fetchLatestFrames(rgbFrame, thermalFrame, rgbCounter, thermalCounter);

            if (rgbFrame.empty() || thermalFrame.empty()) {
                this_thread::sleep_for(chrono::milliseconds(10));
                continue;
            }

            bool hasNewRgbFrame = (rgbCounter != lastDisplayedRgbCounter);
            bool hasNewThermalFrame = (thermalCounter != lastDisplayedThermalCounter);

            if (m_calibrationMode) {
                processCalibrationUI(rgbFrame, thermalFrame);
            } else {
                if (hasNewRgbFrame || hasNewThermalFrame) {
                    auto computeStart = chrono::steady_clock::now();
                    bool fused = m_fuser.fuse(rgbFrame, thermalFrame, fusedFrame, m_homography, m_alpha, m_mode, m_threshold, m_colormap, m_aiEnhance);
                    if (fused) {

                        // auto crop to overlay region and then scale back up
                        if (!m_homography.empty() && m_overlapRect.area() > 0) {
                            // ensure the rect is strictly within the image boundaries!!
                            Rect safeRect = m_overlapRect & Rect(0, 0, fusedFrame.cols, fusedFrame.rows);
                            if (safeRect.area() > 0) {
                                Mat cropped = fusedFrame(safeRect).clone();
                                resize(cropped, fusedFrame, rgbFrame.size());
                            }
                        }

                        double computeMs = chrono::duration<double, milli>(chrono::steady_clock::now() - computeStart).count();

                        if (m_benchmarkActive) {
                            updateBenchmarkTracking();
                            drawBenchmarkOverlay(fusedFrame);
                        }
                        if (m_computeBenchmarkActive) {
                            updateComputeBenchmarkTracking(computeMs);
                            drawComputeBenchmarkOverlay(fusedFrame);
                        }

                        {
                            lock_guard<mutex> lk(m_fusedFrameMutex);
                            m_currentFusedFrame = fusedFrame.clone();
                        }

                        imshow(WINDOW_NAME, fusedFrame);
                        lastDisplayedRgbCounter = rgbCounter;
                        lastDisplayedThermalCounter = thermalCounter;
                    }
                }
                handleKeyboardInput(rgbFrame, thermalFrame);
            }
        }
    }

    void fetchLatestFrames(Mat& rgbFrame, Mat& thermalFrame, uint64_t& rgbCounter, uint64_t& thermalCounter) {
        {
            lock_guard<mutex> lk(m_thermalMutex);
            if (!m_latestThermalFrame.empty()) thermalFrame = m_latestThermalFrame.clone();
            thermalCounter = m_thermalFrameCounter.load();
        }
        {
            lock_guard<mutex> lk(m_rgbMutex);
            if (!m_latestRgbFrame.empty()) rgbFrame = m_latestRgbFrame.clone();
            rgbCounter = m_rgbFrameCounter.load();
        }
    }

    void processCalibrationUI(const Mat& rgbFrame, const Mat& thermalFrame) {
        Mat rgbDisp = rgbFrame.clone();
        Mat thermalDisp;

        // simplify visualization for thermal calibration view
        double minVal, maxVal;
        minMaxLoc(thermalFrame, &minVal, &maxVal);
        Mat thermal8Bit;
        if (maxVal > minVal) {
            thermalFrame.convertTo(thermal8Bit, CV_8U, 255.0 / (maxVal - minVal), -minVal * 255.0 / (maxVal - minVal));
        } else {
            thermalFrame.convertTo(thermal8Bit, CV_8U, 255.0 / 65535.0);
        }
        applyColorMap(thermal8Bit, thermalDisp, COLORMAP_INFERNO);

        // draw dynamic drag rectangles or points
        if (m_calibMethod == CalibMethod::Rectangle) {
            if (m_isDraggingRGB) {
                rectangle(rgbDisp, m_rgbDragStart, m_rgbDragEnd, Scalar(0, 255, 0), 2);
            } else {
                drawCalibrationPoints(rgbDisp, m_rgbPoints);
            }

            if (m_isDraggingThermal) {
                rectangle(thermalDisp, m_thermalDragStart, m_thermalDragEnd, Scalar(0, 255, 0), 2);
            } else {
                drawCalibrationPoints(thermalDisp, m_thermalPoints);
            }
        } else {
            drawCalibrationPoints(rgbDisp, m_rgbPoints);
            drawCalibrationPoints(thermalDisp, m_thermalPoints);
        }

        imshow("RGB Calibration", rgbDisp);
        imshow("Thermal Calibration", thermalDisp);

        if (m_rgbPoints.size() == 4 && m_thermalPoints.size() == 4 && !m_isDraggingRGB && !m_isDraggingThermal) {
            cout << "Computing Homography..." << endl;
            m_homography = findHomography(m_thermalPoints, m_rgbPoints, 0);

            calculateOverlapRect(thermalFrame.size(), rgbFrame.size());

            exitCalibrationMode();
            cout << "Homography computed. Resuming fusion." << endl;
        }

        int key = waitKey(10);
        if (key == 'h' || key == 'H' || key == 'p' || key == 'P' || key == 27) { // 27 is ESC
            exitCalibrationMode();
            cout << "Calibration cancelled." << endl;
        }
    }

    void drawCalibrationPoints(Mat& img, const vector<Point2f>& points) {
        for (size_t i = 0; i < points.size(); ++i) {
            circle(img, points[i], 5, Scalar(0, 255, 0), -1);
            putText(img, to_string(i+1), points[i] + Point2f(10, 10), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 255, 0), 2);
        }
    }

    void enterCalibrationMode() {
        m_calibrationMode = true;
        m_rgbPoints.clear();
        m_thermalPoints.clear();
        m_isDraggingRGB = false;
        m_isDraggingThermal = false;
        namedWindow("RGB Calibration", WINDOW_AUTOSIZE);
        namedWindow("Thermal Calibration", WINDOW_AUTOSIZE);
        setMouseCallback("RGB Calibration", onMouseRGB, this);
        setMouseCallback("Thermal Calibration", onMouseThermal, this);

        cout << "\n--- Homography Calibration ---" << endl;
        if (m_calibMethod == CalibMethod::Rectangle) {
            cout << "Click and drag a rectangle to mark an area in both windows." << endl;
        } else {
            cout << "Click exactly 4 corresponding points in both windows (e.g., corners of a target)." << endl;
        }
        cout << "Press 'h', 'p' or 'ESC' to cancel." << endl;
    }

    void exitCalibrationMode() {
        m_calibrationMode = false;
        destroyWindow("RGB Calibration");
        destroyWindow("Thermal Calibration");
    }

    void handleKeyboardInput(const Mat& rgbFrame, const Mat& thermalFrame) {
        int key = waitKey(10); // Run display loop at ~100 FPS
        switch (key) {
            case 'q': case 'Q': case 27:
                if (m_benchmarkActive) stopBenchmark();
                if (m_computeBenchmarkActive) stopComputeBenchmark();
                m_stopThreads = true;
                break;
            case 'e': case 'E':
                m_aiEnhance = !m_aiEnhance;
                cout << "AI Enhancement " << (m_aiEnhance ? "Enabled" : "Disabled") << endl;
                break;
            case 'c': case 'C':
                m_thermalCam->doCalibration();
                // When hardware recaliibrates reset temporal smoothing to avoid extreme artifacts
                m_fuser.resetTemporalSmoothing();
                break;
            case 'h': case 'H':
                m_calibMethod = CalibMethod::Rectangle;
                enterCalibrationMode();
                break;
            case 'p': case 'P':
                m_calibMethod = CalibMethod::FourPoint;
                enterCalibrationMode();
                break;
            case 'f': case 'F':
                runSiftCalibration(rgbFrame, thermalFrame);
                break;
            case 'o': case 'O':
                runLoFTRCalibration(rgbFrame, thermalFrame);
                break;
            case 's': case 'S':
                saveCalibration("calibration.yml");
                break;
            case 'l': case 'L':
                if (!loadCalibration("calibration.yml")) {
                    cout << "Failed to load calibration.yml" << endl;
                }
                break;
            case '1':
                if (m_benchmarkActive || m_computeBenchmarkActive) {
                    cout << "Manual mode switching is disabled during benchmark." << endl;
                    break;
                }
                m_mode = BlendMode::Normal;
                cout << "Switched to Normal Blend Mode." << endl;
                break;
            case '2':
                if (m_benchmarkActive || m_computeBenchmarkActive) {
                    cout << "Manual mode switching is disabled during benchmark." << endl;
                    break;
                }
                m_mode = BlendMode::Threshold;
                cout << "Switched to Threshold Mode." << endl;
                break;
            case '3':
                if (m_benchmarkActive || m_computeBenchmarkActive) {
                    cout << "Manual mode switching is disabled during benchmark." << endl;
                    break;
                }
                m_mode = BlendMode::HighDefTexture;
                cout << "Switched to High Definition Texture Mode." << endl;
                break;
            case '4':
                if (m_benchmarkActive || m_computeBenchmarkActive) {
                    cout << "Manual mode switching is disabled during benchmark." << endl;
                    break;
                }
                m_mode = BlendMode::GuidedFilter;
                cout << "Switched to Guided Filter Fusion Mode." << endl;
                break;
            case 'b': case 'B':
                if (m_computeBenchmarkActive) {
                    cout << "Stop compute benchmark first." << endl;
                    break;
                }
                if (m_benchmarkActive) {
                    stopBenchmark();
                } else {
                    startBenchmark();
                }
                break;
            case 't': case 'T':
                if (m_benchmarkActive) {
                    cout << "Stop FPS benchmark first." << endl;
                    break;
                }
                if (m_computeBenchmarkActive) {
                    stopComputeBenchmark();
                } else {
                    startComputeBenchmark();
                }
                break;
            case 'm': case 'M': {
                vector<int> colormaps = {COLORMAP_INFERNO, COLORMAP_JET, COLORMAP_HOT, COLORMAP_BONE, COLORMAP_VIRIDIS};
                vector<string> colormapNames = {"Inferno", "Jet", "Hot", "Bone", "Viridis"};

                // find current colormap index and increment it
                int currentIndex = 0;
                for (size_t i = 0; i < colormaps.size(); ++i) {
                    if (colormaps[i] == m_colormap) {
                        currentIndex = i;
                        break;
                    }
                }
                int nextIndex = (currentIndex + 1) % colormaps.size();
                m_colormap = colormaps[nextIndex];
                cout << "Switched Colormap to: " << colormapNames[nextIndex] << endl;
                break;
            }
            case ' ': {
                Mat fusedFrame;
                {
                    lock_guard<mutex> lk(m_fusedFrameMutex);
                    if (!m_currentFusedFrame.empty()) fusedFrame = m_currentFusedFrame.clone();
                }
                if (!fusedFrame.empty()) {
                    captureScreenshot(fusedFrame);
                } else {
                    cout << "No fused frame available to capture." << endl;
                }
                break;
            }
            default:
                break;
        }
    }

    static void onMouseRGB(int event, int x, int y, int flags, void* userdata) {
        auto* app = static_cast<DualFusionApp*>(userdata);
        if (app->m_calibMethod == CalibMethod::Rectangle) {
            if (event == EVENT_LBUTTONDOWN) {
                app->m_rgbPoints.clear();
                app->m_isDraggingRGB = true;
                app->m_rgbDragStart = Point2f(x, y);
                app->m_rgbDragEnd = Point2f(x, y);
            } else if (event == EVENT_MOUSEMOVE && app->m_isDraggingRGB) {
                app->m_rgbDragEnd = Point2f(x, y);
            } else if (event == EVENT_LBUTTONUP && app->m_isDraggingRGB) {
                app->m_isDraggingRGB = false;
                app->m_rgbDragEnd = Point2f(x, y);

                // get the 4 corners of the bounding box
                app->m_rgbPoints.push_back(app->m_rgbDragStart); // top left
                app->m_rgbPoints.push_back(Point2f(app->m_rgbDragEnd.x, app->m_rgbDragStart.y)); // top right
                app->m_rgbPoints.push_back(app->m_rgbDragEnd); // bot right
                app->m_rgbPoints.push_back(Point2f(app->m_rgbDragStart.x, app->m_rgbDragEnd.y)); // bot left

                cout << "RGB Region Selected: " << app->m_rgbDragStart << " to " << app->m_rgbDragEnd << endl;
            }
        } else if (app->m_calibMethod == CalibMethod::FourPoint) {
            if (event == EVENT_LBUTTONDOWN) {
                if (app->m_rgbPoints.size() < 4) {
                    app->m_rgbPoints.push_back(Point2f(x, y));
                    cout << "RGB Point " << app->m_rgbPoints.size() << " Selected: " << Point2f(x, y) << endl;
                }
            } else if (event == EVENT_RBUTTONDOWN) { // Undo last point
                if (!app->m_rgbPoints.empty()) {
                    app->m_rgbPoints.pop_back();
                    cout << "RGB Point removed." << endl;
                }
            }
        }
    }

    static void onMouseThermal(int event, int x, int y, int flags, void* userdata) {
        auto* app = static_cast<DualFusionApp*>(userdata);
        if (app->m_calibMethod == CalibMethod::Rectangle) {
            if (event == EVENT_LBUTTONDOWN) {
                app->m_thermalPoints.clear();
                app->m_isDraggingThermal = true;
                app->m_thermalDragStart = Point2f(x, y);
                app->m_thermalDragEnd = Point2f(x, y);
            } else if (event == EVENT_MOUSEMOVE && app->m_isDraggingThermal) {
                app->m_thermalDragEnd = Point2f(x, y);
            } else if (event == EVENT_LBUTTONUP && app->m_isDraggingThermal) {
                app->m_isDraggingThermal = false;
                app->m_thermalDragEnd = Point2f(x, y);

                // Generate the 4 corners of the bounding box
                app->m_thermalPoints.push_back(app->m_thermalDragStart); // Top-Left
                app->m_thermalPoints.push_back(Point2f(app->m_thermalDragEnd.x, app->m_thermalDragStart.y)); // Top-Right
                app->m_thermalPoints.push_back(app->m_thermalDragEnd); // Bottom-Right
                app->m_thermalPoints.push_back(Point2f(app->m_thermalDragStart.x, app->m_thermalDragEnd.y)); // Bottom-Left

                cout << "Thermal Region Selected: " << app->m_thermalDragStart << " to " << app->m_thermalDragEnd << endl;
            }
        } else if (app->m_calibMethod == CalibMethod::FourPoint) {
            if (event == EVENT_LBUTTONDOWN) {
                if (app->m_thermalPoints.size() < 4) {
                    app->m_thermalPoints.push_back(Point2f(x, y));
                    cout << "Thermal Point " << app->m_thermalPoints.size() << " Selected: " << Point2f(x, y) << endl;
                }
            } else if (event == EVENT_RBUTTONDOWN) { // Undo last point
                if (!app->m_thermalPoints.empty()) {
                    app->m_thermalPoints.pop_back();
                    cout << "Thermal Point removed." << endl;
                }
            }
        }
    }

    void startThreads() {
        m_stopThreads = false;
        m_thermalThread = thread(&DualFusionApp::thermalCaptureLoop, this);
        m_rgbThread = thread(&DualFusionApp::rgbCaptureLoop, this);
    }

    void stopThreads() {
        m_stopThreads = true;
        if (m_thermalThread.joinable()) m_thermalThread.join();
        if (m_rgbThread.joinable()) m_rgbThread.join();
    }

    void thermalCaptureLoop() {
        Mat frame;
        while (!m_stopThreads) {
            if (m_thermalCam->getFrame(frame)) {
                lock_guard<mutex> lk(m_thermalMutex);
                m_latestThermalFrame = frame;
                ++m_thermalFrameCounter;
            }
            this_thread::sleep_for(chrono::milliseconds(5));
        }
    }

    void rgbCaptureLoop() {
        Mat frame;
        while (!m_stopThreads) {
            if (m_rgbCam->getFrame(frame)) {
                lock_guard<mutex> lk(m_rgbMutex);
                m_latestRgbFrame = frame;
                ++m_rgbFrameCounter;
            }
        }
    }

    int selectRGBCamera() {
        cout << "\n--- RGB Camera Selection ---\nDetecting..." << endl;
        vector<int> availableIndices;
        for (int i = 0; i < 10; ++i) {
            VideoCapture cap(i);
            if (cap.isOpened()) {
                availableIndices.push_back(i);
                cap.release();
            }
        }

        if (availableIndices.empty()) {
            cout << "No RGB cameras found." << endl;
            return -1;
        }

        if (availableIndices.size() == 1) {
            cout << "Automatically selecting the only available camera: Camera " << availableIndices[0] << endl;
            return availableIndices[0];
        }

        cout << "Please select an RGB camera from the list below:" << endl;
        for (int index : availableIndices) {
            cout << " - " << index << ": Camera " << index << endl;
        }

        int choice = -1;
        while (true) {
            cout << "Enter camera index: ";
            cin >> choice;

            if (cin.fail()) {
                cout << "Invalid input. Please enter a number." << endl;
                cin.clear();
                cin.ignore(numeric_limits<streamsize>::max(), '\n');
                continue;
            }

            bool isValidChoice = false;
            for (int index : availableIndices) {
                if (choice == index) {
                    isValidChoice = true;
                    break;
                }
            }

            if (isValidChoice) {
                break;
            } else {
                cout << "Invalid index. Please select from the list above." << endl;
            }
        }

        cin.ignore(numeric_limits<streamsize>::max(), '\n');
        return choice;
    }
};

// ============================================================================
// Entry
// ============================================================================

int main() {
    try {
        DualFusionApp app;
        app.run();
    } catch (const std::exception& e) {
        cerr << "Unhandled exception: " << e.what() << endl;
        return 1;
    } catch (...) {
        cerr << "Unknown error occurred." << endl;
        return 1;
    }
    cout << "Application finished gracefully." << endl;
    return 0;
}
