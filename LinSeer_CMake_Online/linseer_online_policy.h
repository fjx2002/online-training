#ifndef LINSEER_ONLINE_POLICY_H
#define LINSEER_ONLINE_POLICY_H

#include "linseer_online_config.h"
#include <chrono>
#include <deque>
#include <memory>

// 前向声明
class DLinear_mod_Model;

// Online策略管理器类
class OnlinePolicyManager {
private:
    OnlineConfig config_;
    std::chrono::steady_clock::time_point last_training_time_;
    std::chrono::steady_clock::time_point last_sample_time_;
    std::deque<float> recent_errors_;
    std::deque<float> recent_mape_;
    int consecutive_high_error_count_;
    int training_count_;
    bool is_training_enabled_;
    
    // 时间窗口相关
    std::chrono::steady_clock::time_point last_time_check_;
    
    // 事件驱动相关
    float best_error_;
    int patience_counter_;
    
public:
    OnlinePolicyManager(const OnlineConfig& config);
    
    // 检查是否应该启用在线学习
    bool shouldEnableOnlineLearning();
    
    // 检查是否应该进行训练
    bool shouldStartTraining();
    
    // 检查是否应该停止训练
    bool shouldStopTraining();
    
    // 检查是否应该采样数据
    bool shouldSampleData();
    
    // 更新训练状态
    void updateTrainingState(bool training_success);
    
    // 更新误差信息
    void updateErrorInfo(float mape, float mse);
    
    // 获取当前训练参数
    void getTrainingParameters(float& learning_rate, int& batch_size, int& epochs);
    
    // 检查时间窗口
    bool isInTimeWindow();
    
    // 检查自适应条件
    bool checkAdaptiveConditions();
    
    // 检查事件驱动条件
    bool checkEventDrivenConditions();
    
    // 检查周期性条件
    bool checkPeriodicConditions();
    
    // 获取采样间隔
    int getSampleInterval();
    
    // 更新配置
    void updateConfig(const OnlineConfig& config);
    
    // 获取当前配置
    const OnlineConfig& getConfig() const { return config_; }
    
    // 重置状态
    void resetState();
    
    // 获取状态信息
    std::string getStatusInfo() const;

private:
    // 检查数据质量
    bool checkDataQuality(const std::vector<float>& data);
    
    // 检测异常值
    bool detectOutliers(const std::vector<float>& data);
    
    // 计算数据质量分数
    float calculateQualityScore(const std::vector<float>& data);
    
    // 动态调整采样间隔
    int adjustSampleInterval();
    
    // 检查工作日
    bool isWorkday(int weekday);
    
    // 获取当前时间信息
    void getCurrentTimeInfo(int& hour, int& day, int& weekday);
};

// Online策略工厂类
class OnlinePolicyFactory {
public:
    // 创建策略管理器
    static std::unique_ptr<OnlinePolicyManager> createPolicyManager(const std::string& config_file);
    
    // 创建默认策略管理器
    static std::unique_ptr<OnlinePolicyManager> createDefaultPolicyManager();
    
    // 验证配置文件
    static bool validateConfigFile(const std::string& config_file);
};

// Online策略接口
class IOnlinePolicy {
public:
    virtual ~IOnlinePolicy() = default;
    
    // 策略接口
    virtual bool shouldEnable() = 0;
    virtual bool shouldTrain() = 0;
    virtual bool shouldSample() = 0;
    virtual int getSampleInterval() = 0;
    virtual void updateState(float error) = 0;
};

// 具体策略实现
class AlwaysOnPolicy : public IOnlinePolicy {
private:
    OnlineConfig config_;
    
public:
    AlwaysOnPolicy(const OnlineConfig& config) : config_(config) {}
    
    bool shouldEnable() override { return config_.enabled; }
    bool shouldTrain() override { return true; }
    bool shouldSample() override { return true; }
    int getSampleInterval() override { return config_.adaptive.min_sample_interval; }
    void updateState(float error) override {}
};

class TimeWindowPolicy : public IOnlinePolicy {
private:
    OnlineConfig config_;
    OnlinePolicyManager manager_;
    
public:
    TimeWindowPolicy(const OnlineConfig& config) : config_(config), manager_(config) {}
    
    bool shouldEnable() override { return manager_.shouldEnableOnlineLearning(); }
    bool shouldTrain() override { return manager_.shouldStartTraining(); }
    bool shouldSample() override { return manager_.shouldSampleData(); }
    int getSampleInterval() override { return manager_.getSampleInterval(); }
    void updateState(float error) override { manager_.updateErrorInfo(error, error); }
};

class AdaptivePolicy : public IOnlinePolicy {
private:
    OnlineConfig config_;
    OnlinePolicyManager manager_;
    
public:
    AdaptivePolicy(const OnlineConfig& config) : config_(config), manager_(config) {}
    
    bool shouldEnable() override { return manager_.shouldEnableOnlineLearning(); }
    bool shouldTrain() override { return manager_.shouldStartTraining(); }
    bool shouldSample() override { return manager_.shouldSampleData(); }
    int getSampleInterval() override { return manager_.getSampleInterval(); }
    void updateState(float error) override { manager_.updateErrorInfo(error, error); }
};

class ManualPolicy : public IOnlinePolicy {
private:
    OnlineConfig config_;
    bool manual_enabled_;
    
public:
    ManualPolicy(const OnlineConfig& config) : config_(config), manual_enabled_(false) {}
    
    bool shouldEnable() override { return manual_enabled_ && config_.enabled; }
    bool shouldTrain() override { return manual_enabled_; }
    bool shouldSample() override { return manual_enabled_; }
    int getSampleInterval() override { return config_.adaptive.min_sample_interval; }
    void updateState(float error) override {}
    
    void setManualEnabled(bool enabled) { manual_enabled_ = enabled; }
};

#endif // LINSEER_ONLINE_POLICY_H 
