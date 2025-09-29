#include "WebStreamer.hpp"

#include <chrono>
#include <cstring>
#include <sstream>
#include <cerrno>

using namespace cv;

static std::string makeIndexHtml(int port) {
    std::ostringstream oss;
    oss << "<!doctype html>\n"
        << "<html><head><meta charset=\"utf-8\"><title>Live Stream</title>" \
        << "<style>body{font-family:sans-serif;margin:0;background:#111;color:#eee}" \
        << "header{padding:12px 16px;background:#222}main{display:flex;justify-content:center;align-items:center;height:calc(100vh - 52px)}img{max-width:96vw;max-height:86vh;border:2px solid #333;border-radius:8px;}</style>" \
        << "</head><body><header><h3>Live Face Recognition Stream</h3></header><main>" \
        << "<img src=\"/mjpeg\" alt=\"stream\" />" \
        << "</main></body></html>\n";
    return oss.str();
}

WebStreamer::WebStreamer(int port) : port_(port) {}

WebStreamer::~WebStreamer() { stop(); }

bool WebStreamer::platformInit() {
    return true;
}

void WebStreamer::platformCleanup() {
}

void WebStreamer::closeSocket(socket_t s) {
    if (s != INVALID_SOCKET) close(s);
}

bool WebStreamer::start() {
    if (running_) return true;
    if (!platformInit()) return false;

    listenSock_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listenSock_ == INVALID_SOCKET) return false;

    int yes = 1;
    setsockopt(listenSock_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(static_cast<uint16_t>(port_));
    if (bind(listenSock_, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
        closeSocket(listenSock_);
        listenSock_ = INVALID_SOCKET;
        return false;
    }

    if (listen(listenSock_, 8) == SOCKET_ERROR) {
        closeSocket(listenSock_);
        listenSock_ = INVALID_SOCKET;
        return false;
    }

    running_ = true;
    serverThread_ = std::thread(&WebStreamer::serverLoop, this);
    return true;
}

void WebStreamer::stop() {
    if (!running_) return;
    running_ = false;
    frameCv_.notify_all();
    if (listenSock_ != INVALID_SOCKET) {
        closeSocket(listenSock_);
        listenSock_ = INVALID_SOCKET;
    }
    if (serverThread_.joinable()) serverThread_.join();
    for (auto &t : clientThreads_) {
        if (t.joinable()) t.join();
    }
    clientThreads_.clear();
    platformCleanup();
}

void WebStreamer::updateFrame(const Mat &frameBgr) {
    std::lock_guard<std::mutex> lock(frameMutex_);
    frameBgr.copyTo(latestFrame_);
    frameCv_.notify_all();
}

bool WebStreamer::sendAll(socket_t sock, const char *data, size_t len) {
    size_t sentTotal = 0;
    while (sentTotal < len) {
#ifdef _WIN32
        int sent = ::send(sock, data + sentTotal, static_cast<int>(len - sentTotal), 0);
#else
        ssize_t sent = ::send(sock, data + sentTotal, len - sentTotal, 0);
#endif
        if (sent <= 0) return false;
        sentTotal += static_cast<size_t>(sent);
    }
    return true;
}

bool WebStreamer::sendAll(socket_t sock, const std::vector<uchar> &buf) {
    if (buf.empty()) return true;
    return sendAll(sock, reinterpret_cast<const char*>(buf.data()), buf.size());
}

bool WebStreamer::recvUntil(socket_t sock, std::string &out, const std::string &delimiter, int timeoutMs) {
    out.clear();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    char tmp[1024];
    while (std::chrono::steady_clock::now() < deadline) {
#ifdef _WIN32
        u_long avail = 0;
        ioctlsocket(sock, FIONREAD, &avail);
        if (avail == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        int n = ::recv(sock, tmp, sizeof(tmp), 0);
#else
        int n = ::recv(sock, tmp, sizeof(tmp), MSG_DONTWAIT);
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
#endif
        if (n <= 0) return false;
        out.append(tmp, tmp + n);
        if (out.find(delimiter) != std::string::npos) return true;
    }
    return false;
}

void WebStreamer::serverLoop() {
    while (running_) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(listenSock_, &rfds);
        timeval tv{0, 200000}; // 200 ms
        int nfds = static_cast<int>(listenSock_) + 1;
        int r = select(nfds, &rfds, nullptr, nullptr, &tv);
        if (r <= 0) continue;
        if (FD_ISSET(listenSock_, &rfds)) {
            sockaddr_in cli{};
            socklen_t len = sizeof(cli);
            socket_t cs = accept(listenSock_, (sockaddr*)&cli, &len);
            if (cs == INVALID_SOCKET) continue;
            clientThreads_.emplace_back(&WebStreamer::handleClient, this, cs);
        }
    }
}

void WebStreamer::handleClient(socket_t clientSock) {
    std::string request;
    bool ok = recvUntil(clientSock, request, "\r\n\r\n", 2000);
    if (!ok) {
        closeSocket(clientSock);
        return;
    }

    // Parse the first request line: METHOD PATH HTTP/...
    std::istringstream iss(request);
    std::string method, path, version;
    iss >> method >> path >> version;

    if (method != "GET") {
        const char *resp = "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n";
        sendAll(clientSock, resp, std::strlen(resp));
        closeSocket(clientSock);
        return;
    }

    if (path == "/") {
        std::string html = makeIndexHtml(port_);
        std::ostringstream hdr;
        hdr << "HTTP/1.1 200 OK\r\n"
            << "Content-Type: text/html; charset=utf-8\r\n"
            << "Cache-Control: no-cache\r\n"
            << "Content-Length: " << html.size() << "\r\n\r\n";
        std::string header = hdr.str();
        sendAll(clientSock, header.c_str(), header.size());
        sendAll(clientSock, html.c_str(), html.size());
        closeSocket(clientSock);
        return;
    }

    if (path == "/mjpeg") {
        const char *header =
            "HTTP/1.1 200 OK\r\n"
            "Cache-Control: no-cache, no-store, must-revalidate\r\n"
            "Pragma: no-cache\r\n"
            "Connection: close\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";
        if (!sendAll(clientSock, header, std::strlen(header))) {
            closeSocket(clientSock);
            return;
        }

        while (running_) {
            Mat frameCopy;
            {
                std::unique_lock<std::mutex> lk(frameMutex_);
                frameCv_.wait_for(lk, std::chrono::milliseconds(500), [&]{ return !running_ || !latestFrame_.empty(); });
                if (!running_) break;
                if (latestFrame_.empty()) continue;
                latestFrame_.copyTo(frameCopy);
            }

            std::vector<uchar> jpg;
            std::vector<int> params{IMWRITE_JPEG_QUALITY, 80};
            bool enc = imencode(".jpg", frameCopy, jpg, params);
            if (!enc || jpg.empty()) continue;

            std::ostringstream partHdr;
            partHdr << "--frame\r\n"
                    << "Content-Type: image/jpeg\r\n"
                    << "Content-Length: " << jpg.size() << "\r\n\r\n";
            std::string ph = partHdr.str();
            if (!sendAll(clientSock, ph.c_str(), ph.size())) break;
            if (!sendAll(clientSock, jpg)) break;
            if (!sendAll(clientSock, "\r\n", 2)) break;
        }

        closeSocket(clientSock);
        return;
    }

    // 404
    const char *nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
    sendAll(clientSock, nf, std::strlen(nf));
    closeSocket(clientSock);
}


