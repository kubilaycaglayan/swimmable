#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>

namespace swimmable {
// Opt-in wall and process-CPU timing. Output goes to stderr, never the protocol.
class LatencySpan {
public:
    explicit LatencySpan(const char* name) : name_(name), enabled_(std::getenv("SWIMMABLE_PROFILE_LATENCY") != nullptr) {
        if (enabled_) {
            wall_ = std::chrono::steady_clock::now();
            cpu_ = std::clock();
        }
    }
    ~LatencySpan() {
        if (!enabled_) return;
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_).count();
        const double cpu_ms = 1000.0 * double(std::clock() - cpu_) / CLOCKS_PER_SEC;
        std::fprintf(stderr, "latency %s wall_ms=%.6f cpu_ms=%.6f\n", name_, wall_ms, cpu_ms);
    }
private:
    const char* name_;
    bool enabled_;
    std::chrono::steady_clock::time_point wall_{};
    std::clock_t cpu_{};
};
}

#define SWIM_PROFILE_JOIN_(a, b) a##b
#define SWIM_PROFILE_JOIN(a, b) SWIM_PROFILE_JOIN_(a, b)
#define SWIM_PROFILE(name) ::swimmable::LatencySpan SWIM_PROFILE_JOIN(swim_profile_, __LINE__)(name)
