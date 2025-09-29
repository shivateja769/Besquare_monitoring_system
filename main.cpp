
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
#include <iomanip>  // for std::setw, std::setfill
#include <sstream>
#include <cctype>

std::atomic<char> user_cmd(0);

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



// Simple URL-encode helper
std::string url_encode(const std::string &value) {
    std::ostringstream escaped;
    escaped.fill('0');
    escaped << std::hex;

    for (char c : value) {
        if (isalnum((unsigned char)c) || c == '-' || c == '_' || c == '.' || c == '~') {
            escaped << c;
        } else {
            escaped << '%' << std::setw(2) << int((unsigned char)c);
        }
    }
    return escaped.str();
}

#if 0

void run_recognition(const std::string& model_path) {
  std::string rtsp_url = "rtsp://admin:admin@192.168.0.132:1935?"
                          "rtsp_transport=tcp&probesize=32&analyzeduration=1000000&fflags=nobuffer&max_delay=0";

/*	 std::string username, password, ip, channel;

  // Ask user for RTSP details
    std::cout << "Enter camera IP address: ";
    std::cin >> ip;
    std::cout << "Enter username: ";
    std::cin >> username;
    std::cout << "Enter password: ";
    std::cin >> password;
    std::cout << "Enter channel number: ";
    std::cin >> channel;

    // URL-encode username and password
    std::string encoded_username = url_encode(username);
    std::string encoded_password = url_encode(password);

    // Build RTSP URL dynamically
    std::string rtsp_url = "rtsp://" + encoded_username + ":" + encoded_password + "@" + ip + ":554/cam/realmonitor?"
                           "channel=" + channel + "&subtype=1&rtsp_transport=tcp&probesize=32&analyzeduration=1000000";
*/
    VideoCapture cap(rtsp_url, cv::CAP_FFMPEG);
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open RTSP stream!" << std::endl;
        return;
    }

    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
    cap.set(CAP_PROP_FRAME_WIDTH, 640);
    cap.set(CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(CAP_PROP_FPS, 30);

    // ✅ Create YOLO and face modules once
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

    std::cout << "Type 'q' in terminal and press Enter to stop recognition.\n";

    user_cmd = 0;
    std::thread input_thread(read_input);

    Mat frame;
    while (true) {
        cap.grab();
        cap.retrieve(frame);
        if (frame.empty()) break;

        // YOLO detection
      //  runYOLOFrame(frame, frame, *yolo);

        // Face recognition
  /*      std::vector<FaceObject> faces = detector.detect(frame);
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

            char label[256];
            sprintf(label, "%s (%.2f)", name.c_str(), max_similarity);

            rectangle(frame, obj.rect, Scalar(0, 255, 0), 2);
            putText(frame, label, Point(obj.rect.x, obj.rect.y - 10),
                    FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 0), 2);
        }*/



	runYOLOAndFaceFrame(frame, frame, *yolo, detector, recognizer, username_feature_map);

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


#endif

#if 0
//with motion detection

void run_recognition(const std::string& model_path) {



//	 std::string rtsp_url = "rtsp://admin:admin@192.168.0.132:1935?"
  //                        "rtsp_transport=tcp&probesize=32&analyzeduration=1000000&fflags=nobuffer&max_delay=0";
    std::string username, password, ip, channel;

    std::cout << "Enter camera IP address: ";
    std::cin >> ip;
    std::cout << "Enter username: ";
    std::cin >> username;
    std::cout << "Enter password: ";
    std::cin >> password;
    std::cout << "Enter channel number: ";
    std::cin >> channel;

    std::string encoded_username = url_encode(username);
    std::string encoded_password = url_encode(password);

    std::string rtsp_url = "rtsp://" + encoded_username + ":" + encoded_password + "@" +
                           ip + ":554/cam/realmonitor?channel=" + channel +
                           "&subtype=1&rtsp_transport=tcp&probesize=32&analyzeduration=1000000";

    VideoCapture cap(rtsp_url, cv::CAP_FFMPEG);
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open RTSP stream!" << std::endl;
        return;
    }

    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
    cap.set(CAP_PROP_FRAME_WIDTH, 640);
    cap.set(CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(CAP_PROP_FPS, 30);

    // ✅ Create YOLO and face modules once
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

    std::cout << "Type 'q' in terminal and press Enter to stop recognition.\n";

    user_cmd = 0;
    std::thread input_thread(read_input);

    // ✅ Motion detection setup
    cv::Ptr<cv::BackgroundSubtractor> pBackSub =
        cv::createBackgroundSubtractorMOG2(50, 50, false);
    cv::Mat frame, gray, fgMask;
    static cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, {3,3});
    int frameCount = 0;

    while (true) {
        cap.grab();
        cap.retrieve(frame);
        if (frame.empty()) break;

        frameCount++;
        if (frameCount % 5 != 0) continue;  // process every 5th frame

        // Motion detection
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        pBackSub->apply(gray, fgMask, 0.01);
        cv::morphologyEx(fgMask, fgMask, cv::MORPH_OPEN, kernel);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(fgMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        bool motion = false;
        for (const auto& cnt : contours) {
            if (cv::contourArea(cnt) > 500) {
                motion = true;
                break;
            }
        }

        if (1) {
            std::cout << "Motion detected at frame " << frameCount << std::endl;

            // ✅ Run YOLO + Face only when motion is found
            runYOLOAndFaceFrame(frame, frame, *yolo, detector, recognizer, username_feature_map);
        }

        imshow("YOLO + Face Recognition", frame);
        if (cv::waitKey(1) == 27 || user_cmd == 'q') {
            std::cout << "Exiting recognition mode." << std::endl;
            break;
        }
    }

    input_thread.join();
    cap.release();
    destroyAllWindows();
    delete yolo;
}
#endif

#if 1
// Motion detection with vertical line trigger

void run_recognition(const std::string& model_path) {
    std::string username, password, ip, channel;

    std::cout << "Enter camera IP address: ";
    std::cin >> ip;
    std::cout << "Enter username: ";
    std::cin >> username;
    std::cout << "Enter password: ";
    std::cin >> password;
    std::cout << "Enter channel number: ";
    std::cin >> channel;

    std::string encoded_username = url_encode(username);
    std::string encoded_password = url_encode(password);

    std::string rtsp_url = "rtsp://" + encoded_username + ":" + encoded_password + "@" +
                           ip + ":554/cam/realmonitor?channel=" + channel +
                           "&subtype=1&rtsp_transport=tcp&probesize=32&analyzeduration=1000000";

    VideoCapture cap(rtsp_url, cv::CAP_FFMPEG);
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open RTSP stream!" << std::endl;
        return;
    }

    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
    cap.set(CAP_PROP_FRAME_WIDTH, 640);
    cap.set(CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(CAP_PROP_FPS, 30);

    // Create YOLO and Face modules once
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

    std::cout << "Type 'q' in terminal and press Enter to stop recognition.\n";

    user_cmd = 0;
    std::thread input_thread(read_input);

    // Motion detection setup
    cv::Ptr<cv::BackgroundSubtractor> pBackSub = cv::createBackgroundSubtractorMOG2(50, 50, false);
    cv::Mat frame, gray, fgMask;
    static cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, {3,3});
    int frameCount = 0;

    int lineX = 320; // Vertical line in the middle (640 width)
    cv::Scalar lineColor(0, 0, 255); // Red color for the line

    while (true) {
        cap.grab();
        cap.retrieve(frame);
        if (frame.empty()) break;

        frameCount++;
        if (frameCount % 5 != 0) continue;  // process every 5th frame

        // Motion detection
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        pBackSub->apply(gray, fgMask, 0.01);
        cv::morphologyEx(fgMask, fgMask, cv::MORPH_OPEN, kernel);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(fgMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        bool crossedLine = false;
        for (const auto& cnt : contours) {
            if (cv::contourArea(cnt) > 500) {
                cv::Rect bbox = cv::boundingRect(cnt);
                // Check if contour crosses vertical line
                if (bbox.x < lineX && (bbox.x + bbox.width) > lineX) {
                    crossedLine = true;
                    cv::rectangle(frame, bbox, cv::Scalar(0, 255, 0), 2); // optional
                }
            }
        }

        // Draw vertical line
        cv::line(frame, cv::Point(lineX, 0), cv::Point(lineX, frame.rows), lineColor, 2);

        // Run YOLO + Face only if line is crossed
        if (crossedLine) {
            std::cout << "Line crossed at frame " << frameCount << std::endl;
            runYOLOAndFaceFrame(frame, frame, *yolo, detector, recognizer, username_feature_map);
        }

        imshow("YOLO + Face Recognition", frame);
        if (cv::waitKey(1) == 27 || user_cmd == 'q') {
            std::cout << "Exiting recognition mode." << std::endl;
            break;
        }
    }

    input_thread.join();
    cap.release();
    destroyAllWindows();
    delete yolo;
}
#endif






int main(int argc, char** argv) {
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
    return 0;
}


