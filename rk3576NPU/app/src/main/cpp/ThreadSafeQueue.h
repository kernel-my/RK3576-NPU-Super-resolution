//
// Created by xulong on 2025/11/20.
//

#ifndef RK3576_NPU_THREADSAFEQUEUE_H
#define RK3576_NPU_THREADSAFEQUEUE_H

#include <queue>
#include <mutex>
#include <condition_variable>

template<typename T>
class ThreadSafeQueue {
public:
    ThreadSafeQueue(size_t max_size = 10) : max_size_(max_size), shutdown_(false) {}

    void push(T value) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (shutdown_) return;
        if (queue_.size() >= max_size_) {
            queue_.pop(); // 队列满，丢弃旧帧
        }
        queue_.push(std::move(value));
        cond_.notify_one();
    }

    bool wait_and_pop(T& value) {
        std::unique_lock<std::mutex> lock(mutex_);
        cond_.wait(lock, [this] { return !queue_.empty() || shutdown_; });
        if (shutdown_ && queue_.empty()) {
            return false;
        }
        value = std::move(queue_.front());
        queue_.pop();
        return true;
    }

    void reset() {
        std::unique_lock<std::mutex> lock(mutex_);
        std::queue<T> empty;
        std::swap(queue_, empty);
        shutdown_ = false;
    }

    void shutdown() {
        std::unique_lock<std::mutex> lock(mutex_);
        shutdown_ = true;
        cond_.notify_all();
    }

private:
    std::queue<T> queue_;
    std::mutex mutex_;
    std::condition_variable cond_;
    size_t max_size_;
    bool shutdown_;
};

#endif //RK3576_NPU_THREADSAFEQUEUE_H
