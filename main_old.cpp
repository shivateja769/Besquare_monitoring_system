#include <iostream>
#include <opencv2/opencv.hpp>
#include "YoloV8-NPU_Obj_detection/src/camera_inference.hpp"

using namespace std;
using namespace cv;

int main(int argc, char** argv) {
    if (argc < 2) {
        cerr << "Usage: " << argv[0] << " [model.rknn]" << endl;
        return -1;
    }

    // Open camera
    cv::VideoCapture cap(0);
    if (!cap.isOpened()) {
        cerr << "Error: Could not open camera!" << endl;
        return -1;
    }
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);

    // Create detector
    YOLO8Detector* yolo = createYOLO(argv[1]);
    if (!yolo) {
        cerr << "Error: Failed to create YOLO detector" << endl;
        return -1;
    }

    cv::Mat frame, objFrame;
    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        runYOLOFrame(frame, objFrame, *yolo);

        imshow("YOLOv8 NPU Live Stream", objFrame);
        char c = (char)waitKey(1);
        if (c == 27 || c == 'q') break;
    }

    cap.release();
    destroyAllWindows();
    return 0;
}

