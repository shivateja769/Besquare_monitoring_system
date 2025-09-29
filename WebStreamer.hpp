#pragma once

#include <opencv2/opencv.hpp>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
typedef int socket_t;
#define INVALID_SOCKET (-1)
#define SOCKET_ERROR   (-1)

class WebStreamer {
public:
    explicit WebStreamer(int port = 8080);
    ~WebStreamer();

    bool start();
    void stop();

    void updateFrame(const cv::Mat &frameBgr);

    int port() const { return port_; }

private:
    // server
    void serverLoop();
    void handleClient(socket_t clientSock);

    static bool sendAll(socket_t sock, const char *data, size_t len);
    static bool sendAll(socket_t sock, const std::vector<uchar> &buf);
    static bool recvUntil(socket_t sock, std::string &out, const std::string &delimiter, int timeoutMs);

    // platform helpers
    bool platformInit();
    void platformCleanup();
    void closeSocket(socket_t s);

private:
    std::atomic<bool> running_{false};
    int port_;
    socket_t listenSock_ = INVALID_SOCKET;
    std::thread serverThread_;
    std::vector<std::thread> clientThreads_;

    // shared frame (BGR)
    cv::Mat latestFrame_;
    std::mutex frameMutex_;
    std::condition_variable frameCv_;
};


