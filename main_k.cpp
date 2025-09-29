#include <iostream>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include "YoloV8-NPU_Obj_detection/src/camera_inference.hpp"
#include "YoloV8-NPU_Obj_detection/src/YOLO8.hpp"
#include "EasyFace/face_system/face_system.h"

namespace fs = std::filesystem;
using namespace std;
using namespace cv;
#include <thread>
#include <atomic>
#include <memory>
#include "WebStreamer.hpp"

std::atomic<char> user_cmd(0);
static std::unique_ptr<WebStreamer> g_streamer;

void read_input() {
    char cmd;
    while (true) {
        std::cin >> cmd;
        user_cmd = cmd;
        if (cmd == 'q') break; // stop thread when quitting
    }
}



void capture_faces(const std::string& base_path) {
    std::string name;
    std::cout << "Enter name to register: ";
    std::cin >> name;

    fs::path save_path = base_path + "/" + name;
    if (!fs::exists(save_path)) {
        fs::create_directories(save_path);
        std::cout << "Created folder: " << save_path << std::endl;
    } else {
        std::cout << "Folder exists: " << save_path << std::endl;
    }

    VideoCapture cap(0,cv::CAP_V4L2);
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open camera!" << std::endl;
        return;
    }

    cap.set(CAP_PROP_FRAME_WIDTH, 640);
    cap.set(CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(CAP_PROP_FPS, 30);

    int img_counter = 0;
    Mat frame;

    std::cout << "Type 'c' (capture) or 'q' (quit) in terminal and press Enter.\n";

    user_cmd = 0;
    std::thread input_thread(read_input);

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        if (g_streamer) g_streamer->updateFrame(frame);
        imshow("Capture Faces", frame);
        waitKey(1);

        if (user_cmd == 'c') {
            std::string img_name = save_path.string() + "/img_" + std::to_string(img_counter++) + ".jpg";
            imwrite(img_name, frame);
            std::cout << "Saved: " << img_name << std::endl;
            user_cmd = 0; // reset
        } 
        else if (user_cmd == 'q') {
            std::cout << "Exiting capture mode." << std::endl;
            break;
        }
    }

    input_thread.join();
    cap.release();
    destroyAllWindows();
}

void run_recognition(const std::string& model_path) {
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open camera!" << std::endl;
        return;
    }
    cap.set(CAP_PROP_FRAME_WIDTH, 640);
    cap.set(CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(CAP_PROP_FPS, 30);

    YOLO8Detector* yolo = createYOLO(model_path.c_str());
    if (!yolo) {
        std::cerr << "Error: Failed to create YOLO detector" << std::endl;
        return;
    }

    easyface::FaceDetector detector("/home/mixtile/intgrated_app/EasyFace/models/retinaface/");
    easyface::FaceRecognizer recognizer("/home/mixtile/intgrated_app/EasyFace/models/mobilefacenet/");

    std::map<std::string, std::vector<float>> username_feature_map;
    face_register(&detector, &recognizer,
                  "/home/mixtile/intgrated_app/EasyFace/images/register/",
                  username_feature_map);

    Mat frame;
    std::cout << "Type 'q' in terminal and press Enter to stop recognition.\n";

    user_cmd = 0;
    std::thread input_thread(read_input);

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        runYOLOFrame(frame, frame, *yolo);

        std::vector<FaceObject> faces = detector.detect(frame);
        for (const auto &obj : faces) {
            Mat aligned_face;
            recognizer.crop_face(frame, obj.landmark, aligned_face);

            std::vector<float> feature;
            recognizer.extract_feature(aligned_face, feature);

            std::string name = "unknown";
            float max_similarity = -FLT_MAX;
            for (const auto &item : username_feature_map) {
                float sim = recognizer.calculate_similarity(feature, item.second);
                if (sim > max_similarity) {
                    max_similarity = sim;
                    name = item.first;
                }
            }
            if (max_similarity < 0.42) name = "unknown";


	    // format label with confidence
		char label[256];
		sprintf(label, "%s (%.2f)", name.c_str(), max_similarity);

            rectangle(frame, obj.rect, Scalar(0, 255, 0), 2);
           // putText(frame, name, Point(obj.rect.x, obj.rect.y - 10),
             //       FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 0), 2);
	   putText(frame, label, Point(obj.rect.x, obj.rect.y - 10),
       		 FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 0), 2);
        }

        if (g_streamer) g_streamer->updateFrame(frame);
        imshow("YOLO + Face Recognition", frame);
        waitKey(1);

        if (user_cmd == 'q') {
            std::cout << "Exiting recognition mode." << std::endl;
            break;
        }
    }

    input_thread.join();
    cap.release();
    destroyAllWindows();
    delete yolo;
}


int main(int argc, char** argv) {

	if  (!g_streamer) {
        g_streamer = std::make_unique<WebStreamer>(8080);
        if (g_streamer->start()) {
            cout << "Web stream started on http://localhost:8080/ (or your device IP)" << endl;
        } else {
            cerr << "Failed to start web streamer on port 8080" << endl;
        }
    }

    while (true) {
        cout << "\nEnter choice:\n"
             << " c -> Capture/Register face\n"
             << " r -> Recognition\n"
             << " q -> Quit program\nChoice: ";

        char choice;
        cin >> choice;

        if (choice == 'c') {
            capture_faces("/home/mixtile/intgrated_app/EasyFace/images/register");
            cout << "Capture done. Returning to main menu..." << endl;
        }
        else if (choice == 'r') {
            if (argc < 2) {
                cerr << "Usage: " << argv[0] << " [YOLO model.rknn]" << endl;
                continue;  // back to menu
            }
            run_recognition(argv[1]);
            cout << "Recognition done. Returning to main menu..." << endl;
        }
        else if (choice == 'q') {
            cout << "Exiting program." << endl;
            break;
        }
        else {
            cout << "Invalid choice. Try again." << endl;
        }
    }
    if (g_streamer) {
        g_streamer->stop();
        g_streamer.reset();
    }
    return 0;
}
