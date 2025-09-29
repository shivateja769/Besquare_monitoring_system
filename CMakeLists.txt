cmake_minimum_required(VERSION 3.10)
project(integrated_app)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Enable OpenMP
find_package(OpenMP REQUIRED)
if(OpenMP_CXX_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

# Find OpenCV
find_package(OpenCV REQUIRED)

# Include directories
include_directories(
    YoloV8-NPU_Obj_detection/include
    EasyFace/face_system
    EasyFace/face_detector/include
    EasyFace/face_recognizer/include
    /home/mixtile/ncnn/build/install/include/ncnn
)

# Source files
set(SOURCES
    main.cpp
    YoloV8-NPU_Obj_detection/src/camera_inference.cpp
    YoloV8-NPU_Obj_detection/src/YOLO8.cpp
    YoloV8-NPU_Obj_detection/src/postprocess.cpp
    YoloV8-NPU_Obj_detection/src/rk_common.cpp
    EasyFace/face_system/face_system_demo.cpp
    EasyFace/face_detector/src/face_detector.cpp
    EasyFace/face_detector/src/face_detector_impl.cpp
    EasyFace/face_detector/src/retinaface.cpp
    EasyFace/face_recognizer/src/face_recognizer.cpp
    EasyFace/face_recognizer/src/face_recognizer_impl.cpp
    EasyFace/face_recognizer/src/face_aligner.cpp
    EasyFace/face_recognizer/src/mobilefacenet.cpp
)

# Add executable
add_executable(${PROJECT_NAME} ${SOURCES})

# Link libraries
target_link_libraries(${PROJECT_NAME}
    ${OpenCV_LIBS}
    /usr/lib/librknn_api.so
    /home/mixtile/ncnn/build/install/lib/libncnn.a
)

# Add compiler flags
target_compile_options(${PROJECT_NAME} PRIVATE -O2 -Wall -pthread)

# Custom run target
add_custom_target(run
    COMMAND ${PROJECT_NAME} YoloV8-NPU_Obj_detection/rk3568/yolov8n.rknn
    DEPENDS ${PROJECT_NAME}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

