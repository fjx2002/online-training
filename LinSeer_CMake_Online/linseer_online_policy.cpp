#include "linseer_online_policy.h"
#include <iostream>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <sstream>

// Online策略管理器实现
OnlinePolicyManager::OnlinePolicyManager(const OnlineConfig& config) 
    : config_(config), consecutive_high_error_count_(0), training_count_(0), 
      is_training_enabled_(false), best_error_(std::numeric_limits<float>::max()), 
      patience_counter_(0) {
    resetState();
}

bool OnlinePolicyManager::shouldEnableOnlineLearning() {
    if (!config_.enabled) {
        return false;
    }
    
    switch (config_.enable_strategy) {
        case OnlineEnableStrategy::ALWAYS_ON:
            return true;
            
        case OnlineEnableStrategy::TIME_WINDOW:
            return isInTimeWindow();
            
        case OnlineEnableStrategy::ADAPTIVE:
            return checkAdaptiveConditions();
            
        case OnlineEnableStrategy::MANUAL:
            return is_training_enabled_;
            
        default:
            return false;
    }
}

bool OnlinePolicyManager::shouldStartTraining() {
    if (!shouldEnableOnlineLearning()) {
        return false;
    }
    
    switch (config_.training_strategy) {
        case TrainingStrategy::ONE_SHOT:
            return training_count_ == 0;
            
        case TrainingStrategy::PERIODIC:
            return checkPeriodicConditions();
            
        case TrainingStrategy::CONTINUOUS:
            return true;
            
        case TrainingStrategy::EVENT_DRIVEN:
            return checkEventDrivenConditions();
            
        default:
            return false;
    }
}

bool OnlinePolicyManager::shouldStopTraining() {
    if (config_.training_strategy == TrainingStrategy::ONE_SHOT) {
        return training_count_ > 0;
    }
    
    if (config_.event_driven.enable_early_stopping) {
        return patience_counter_ >= config_.event_driven.patience;
    }
    
    return false;
}

bool OnlinePolicyManager::shouldSampleData() {
    if (!shouldEnableOnlineLearning()) {
        return false;
    }
    
    auto current_time = std::chrono::steady_clock::now();
    auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        current_time - last_sample_time_).count();
    
    int sample_interval = getSampleInterval();
    return elapsed_time >= sample_interval;
}

void OnlinePolicyManager::updateTrainingState(bool training_success) {
    if (training_success) {
        training_count_++;
        patience_counter_ = 0; // 重置耐心计数器
    } else {
        patience_counter_++;
    }
}

void OnlinePolicyManager::updateErrorInfo(float mape, float mse) {
    // 更新最近的误差历史
    recent_mape_.push_back(mape);
    recent_errors_.push_back(mse);
    
    // 保持历史记录在合理范围内
    const size_t max_history = 100;
    if (recent_mape_.size() > max_history) {
        recent_mape_.pop_front();
        recent_errors_.pop_front();
    }
    
    // 更新最佳误差
    if (mse < best_error_) {
        best_error_ = mse;
        patience_counter_ = 0;
    }
    
    // 检查连续高误差
    if (mse > config_.event_driven.error_threshold) {
        consecutive_high_error_count_++;
    } else {
        consecutive_high_error_count_ = 0;
    }
}

void OnlinePolicyManager::getTrainingParameters(float& learning_rate, int& batch_size, int& epochs) {
    learning_rate = config_.training.learning_rate;
    batch_size = config_.training.batch_size;
    epochs = config_.training.epochs;
    
    // 应用学习率衰减
    if (config_.training.learning_rate_decay != 1.0f && 
        training_count_ % config_.training.decay_interval == 0) {
        learning_rate *= config_.training.learning_rate_decay;
    }
}

bool OnlinePolicyManager::isInTimeWindow() {
    if (!config_.time_window.enabled) {
        return false;
    }
    
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    std::tm* tm = std::localtime(&time_t);
    
    int current_hour = tm->tm_hour;
    int current_day = tm->tm_mday;
    int current_weekday = tm->tm_wday == 0 ? 7 : tm->tm_wday; // 转换为1-7格式
    
    // 检查小时范围
    if (current_hour < config_.time_window.start_hour || 
        current_hour > config_.time_window.end_hour) {
        return false;
    }
    
    // 检查日期范围
    if (current_day < config_.time_window.start_day || 
        current_day > config_.time_window.end_day) {
        return false;
    }
    
    // 检查工作日
    return std::find(config_.time_window.weekdays.begin(), 
                    config_.time_window.weekdays.end(), 
                    current_weekday) != config_.time_window.weekdays.end();
}

bool OnlinePolicyManager::checkAdaptiveConditions() {
    if (recent_mape_.empty()) {
        return true; // 首次运行，允许训练
    }
    
    float recent_mape = recent_mape_.back();
    float recent_mse = recent_errors_.back();
    
    switch (config_.adaptive.strategy) {
        case AdaptiveStrategy::FIXED_THRESHOLD:
            return recent_mape > config_.adaptive.mape_threshold || 
                   recent_mse > config_.adaptive.mse_threshold;
                   
        case AdaptiveStrategy::DYNAMIC_THRESHOLD: {
            // 动态阈值：基于历史误差调整
            if (recent_mape_.size() < 10) {
                return true;
            }
            float avg_mape = std::accumulate(recent_mape_.end() - 10, 
                                           recent_mape_.end(), 0.0f) / 10.0f;
            return recent_mape > avg_mape * 1.2f; // 20%高于平均值
        }
            
        case AdaptiveStrategy::QUALITY_BASED:
            // 基于数据质量的判断
            return recent_mape < config_.adaptive.quality_threshold;
            
        default:
            return false;
    }
}

bool OnlinePolicyManager::checkEventDrivenConditions() {
    if (recent_errors_.empty()) {
        return false;
    }
    
    float recent_error = recent_errors_.back();
    
    // 检查误差阈值
    if (recent_error > config_.event_driven.error_threshold) {
        return true;
    }
    
    // 检查连续高误差
    if (consecutive_high_error_count_ >= config_.event_driven.consecutive_high_error) {
        return true;
    }
    
    // 检查改进阈值
    if (recent_error > best_error_ + config_.event_driven.improvement_threshold) {
        return true;
    }
    
    return false;
}

bool OnlinePolicyManager::checkPeriodicConditions() {
    if (config_.periodic.use_time_based) {
        auto current_time = std::chrono::steady_clock::now();
        auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
            current_time - last_training_time_).count();
        return elapsed_time >= config_.periodic.interval_time_ms;
    } else {
        // 基于样本数量的周期性训练
        return training_count_ % config_.periodic.interval_samples == 0;
    }
}

int OnlinePolicyManager::getSampleInterval() {
    if (config_.enable_strategy == OnlineEnableStrategy::ADAPTIVE) {
        return adjustSampleInterval();
    }
    
    return config_.adaptive.min_sample_interval;
}

void OnlinePolicyManager::updateConfig(const OnlineConfig& config) {
    config_ = config;
    resetState();
}

void OnlinePolicyManager::resetState() {
    last_training_time_ = std::chrono::steady_clock::now();
    last_sample_time_ = std::chrono::steady_clock::now();
    last_time_check_ = std::chrono::steady_clock::now();
    
    recent_errors_.clear();
    recent_mape_.clear();
    consecutive_high_error_count_ = 0;
    training_count_ = 0;
    is_training_enabled_ = false;
    best_error_ = std::numeric_limits<float>::max();
    patience_counter_ = 0;
}

std::string OnlinePolicyManager::getStatusInfo() const {
    std::stringstream ss;
    
    ss << "Online Policy Status:\n";
    ss << "  Enabled: " << (config_.enabled ? "Yes" : "No") << "\n";
    ss << "  Enable Strategy: ";
    switch (config_.enable_strategy) {
        case OnlineEnableStrategy::ALWAYS_ON: ss << "ALWAYS_ON"; break;
        case OnlineEnableStrategy::TIME_WINDOW: ss << "TIME_WINDOW"; break;
        case OnlineEnableStrategy::ADAPTIVE: ss << "ADAPTIVE"; break;
        case OnlineEnableStrategy::MANUAL: ss << "MANUAL"; break;
    }
    ss << "\n";
    
    ss << "  Training Strategy: ";
    switch (config_.training_strategy) {
        case TrainingStrategy::ONE_SHOT: ss << "ONE_SHOT"; break;
        case TrainingStrategy::PERIODIC: ss << "PERIODIC"; break;
        case TrainingStrategy::CONTINUOUS: ss << "CONTINUOUS"; break;
        case TrainingStrategy::EVENT_DRIVEN: ss << "EVENT_DRIVEN"; break;
    }
    ss << "\n";
    
    ss << "  Training Count: " << training_count_ << "\n";
    ss << "  Consecutive High Errors: " << consecutive_high_error_count_ << "\n";
    ss << "  Best Error: " << best_error_ << "\n";
    ss << "  Patience Counter: " << patience_counter_ << "\n";
    
    if (!recent_errors_.empty()) {
        ss << "  Recent Error: " << recent_errors_.back() << "\n";
    }
    if (!recent_mape_.empty()) {
        ss << "  Recent MAPE: " << recent_mape_.back() << "\n";
    }
    
    return ss.str();
}

bool OnlinePolicyManager::checkDataQuality(const std::vector<float>& data) {
    if (data.empty()) {
        return false;
    }
    
    // 检查数据范围
    float min_val = *std::min_element(data.begin(), data.end());
    float max_val = *std::max_element(data.begin(), data.end());
    
    if (max_val - min_val < 1e-6) {
        return false; // 数据变化太小
    }
    
    // 检查异常值
    if (detectOutliers(data)) {
        return false;
    }
    
    return true;
}

bool OnlinePolicyManager::detectOutliers(const std::vector<float>& data) {
    if (data.size() < static_cast<size_t>(config_.adaptive.outlier_detection_window)) {
        return false;
    }
    
    // 使用滑动窗口检测异常值
    for (size_t i = config_.adaptive.outlier_detection_window; i < data.size(); ++i) {
        std::vector<float> window(data.begin() + i - config_.adaptive.outlier_detection_window, 
                                data.begin() + i);
        
        float mean = std::accumulate(window.begin(), window.end(), 0.0f) / window.size();
        float variance = 0.0f;
        for (float val : window) {
            variance += (val - mean) * (val - mean);
        }
        variance /= window.size();
        float stddev = std::sqrt(variance);
        
        float current_val = data[i];
        if (std::abs(current_val - mean) > 3 * stddev) {
            return true; // 检测到异常值
        }
    }
    
    return false;
}

float OnlinePolicyManager::calculateQualityScore(const std::vector<float>& data) {
    if (data.empty()) {
        return 0.0f;
    }
    
    // 计算数据质量分数
    float mean = std::accumulate(data.begin(), data.end(), 0.0f) / data.size();
    float variance = 0.0f;
    for (float val : data) {
        variance += (val - mean) * (val - mean);
    }
    variance /= data.size();
    
    // 基于方差和范围的质量分数
    float range = *std::max_element(data.begin(), data.end()) - 
                 *std::min_element(data.begin(), data.end());
    
    float quality_score = std::min(1.0f, (variance + range) / 100.0f);
    return quality_score;
}

int OnlinePolicyManager::adjustSampleInterval() {
    if (recent_mape_.empty()) {
        return config_.adaptive.min_sample_interval;
    }
    
    float recent_mape = recent_mape_.back();
    
    // 基于MAPE动态调整采样间隔
    if (recent_mape < config_.adaptive.mape_threshold * 0.5f) {
        // 误差很小，增加间隔
        return std::min(config_.adaptive.max_sample_interval, 
                       config_.adaptive.min_sample_interval * 2);
    } else if (recent_mape > config_.adaptive.mape_threshold) {
        // 误差很大，减少间隔
        return config_.adaptive.min_sample_interval;
    } else {
        // 误差中等，使用默认间隔
        return (config_.adaptive.min_sample_interval + config_.adaptive.max_sample_interval) / 2;
    }
}

bool OnlinePolicyManager::isWorkday(int weekday) {
    return std::find(config_.time_window.weekdays.begin(), 
                    config_.time_window.weekdays.end(), 
                    weekday) != config_.time_window.weekdays.end();
}

void OnlinePolicyManager::getCurrentTimeInfo(int& hour, int& day, int& weekday) {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    std::tm* tm = std::localtime(&time_t);
    
    hour = tm->tm_hour;
    day = tm->tm_mday;
    weekday = tm->tm_wday == 0 ? 7 : tm->tm_wday; // 转换为1-7格式
}

// Online策略工厂实现
std::unique_ptr<OnlinePolicyManager> OnlinePolicyFactory::createPolicyManager(const std::string& config_file) {
    OnlineConfigManager config_manager(config_file);
    if (config_manager.loadConfig()) {
        return std::unique_ptr<OnlinePolicyManager>(new OnlinePolicyManager(config_manager.getConfig()));
    } else {
        std::cerr << "Failed to load config, using default policy" << std::endl;
        return createDefaultPolicyManager();
    }
}

std::unique_ptr<OnlinePolicyManager> OnlinePolicyFactory::createDefaultPolicyManager() {
    OnlineConfig default_config;
    return std::unique_ptr<OnlinePolicyManager>(new OnlinePolicyManager(default_config));
}

bool OnlinePolicyFactory::validateConfigFile(const std::string& config_file) {
    OnlineConfigManager config_manager(config_file);
    return config_manager.loadConfig() && config_manager.validateConfig();
} 
