CXX := g++
CXXFLAGS := -std=c++17 -O2 -Wall -pthread -fopenmp

# Source files: YOLO + Face Recognition
SRC := main.cpp \
       YoloV8-NPU_Obj_detection/src/camera_inference.cpp \
       YoloV8-NPU_Obj_detection/src/YOLO8.cpp \
       YoloV8-NPU_Obj_detection/src/postprocess.cpp \
       YoloV8-NPU_Obj_detection/src/rk_common.cpp \
       EasyFace/face_system/face_system_demo.cpp \
       EasyFace/face_detector/src/face_detector.cpp \
       EasyFace/face_detector/src/face_detector_impl.cpp \
       EasyFace/face_detector/src/retinaface.cpp \
       EasyFace/face_recognizer/src/face_recognizer.cpp \
       EasyFace/face_recognizer/src/face_recognizer_impl.cpp \
       EasyFace/face_recognizer/src/face_aligner.cpp \
       EasyFace/face_recognizer/src/mobilefacenet.cpp
	

TARGET := integrated_app

# Include directories
INCLUDES := -IYoloV8-NPU_Obj_detection/include \
            -IEasyFace/face_system -IEasyFace/face_detector/include -IEasyFace/face_recognizer/include -I/home/mixtile/ncnn/build/install/include/ncnn

# Libraries
LIBS := -L/usr/lib -lrknn_api \
       -L/home/mixtile/ncnn/build/install/lib -lncnn \
       `pkg-config --cflags --libs opencv4` -fopenmp

# Build target
all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(SRC) -o $(TARGET) $(LIBS)

# Run command
run: $(TARGET)
	./$(TARGET) YoloV8-NPU_Obj_detection/rk3568/yolov8n.rknn

# Clean target
#clean:
#	rm -f $(TARGET)

