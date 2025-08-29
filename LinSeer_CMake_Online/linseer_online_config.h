#ifndef LINSEER_ONLINE_CONFIG_H
#define LINSEER_ONLINE_CONFIG_H

#include <string>
#include <vector>
#include <unordered_map>

// Online开启策略枚举
enum class OnlineEnableStrategy {
    ALWAYS_ON = 0,        // 一直开启
    TIME_WINDOW = 1,      // 时间窗口开启
    ADAPTIVE = 2,         // 自适应开启
    MANUAL = 3            // 手动控制
};

// 训练策略枚举
enum class TrainingStrategy {
    ONE_SHOT = 0,         // 一次性训练
    PERIODIC = 1,         // 周期性训练
    CONTINUOUS = 2,       // 持续训练
    EVENT_DRIVEN = 3      // 事件驱动训练
};

// 参数加载策略枚举
enum class ParameterLoadStrategy {
    LOAD_AT_STARTUP = 0,  // 启动时加载
    LOAD_ON_DEMAND = 1,   // 需要时加载
    MERGE_WITH_PRETRAINED = 2  // 与预训练参数合并
};

// 自适应策略枚举
enum class AdaptiveStrategy {
    FIXED_THRESHOLD = 0,  // 固定阈值
    DYNAMIC_THRESHOLD = 1, // 动态阈值
    QUALITY_BASED = 2     // 基于数据质量
};

// Online配置结构体
struct OnlineConfig {
    // 基础配置
    bool enabled = false;                          // 是否启用在线学习
    OnlineEnableStrategy enable_strategy = OnlineEnableStrategy::MANUAL;
    TrainingStrategy training_strategy = TrainingStrategy::CONTINUOUS;
    ParameterLoadStrategy param_load_strategy = ParameterLoadStrategy::LOAD_AT_STARTUP;
    
    // 时间窗口配置
    struct TimeWindow {
        bool enabled = false;
        int start_hour = 0;        // 开始小时 (0-23)
        int end_hour = 23;         // 结束小时 (0-23)
        int start_day = 1;         // 开始日期 (1-31)
        int end_day = 31;          // 结束日期 (1-31)
        std::vector<int> weekdays = {1,2,3,4,5,6,7}; // 工作日 (1=周一, 7=周日)
    } time_window;
    
    // 自适应配置
    struct AdaptiveConfig {
        AdaptiveStrategy strategy = AdaptiveStrategy::FIXED_THRESHOLD;
        float mape_threshold = 0.05f;      // MAPE阈值
        float mse_threshold = 0.01f;       // MSE阈值
        int min_sample_interval = 50;      // 最小采样间隔(ms)
        int max_sample_interval = 5000;    // 最大采样间隔(ms)
        float quality_threshold = 0.8f;    // 数据质量阈值
        int outlier_detection_window = 48; // 异常检测窗口
    } adaptive;
    
    // 训练配置
    struct TrainingConfig {
        int batch_size = 64;               // 批次大小
        float learning_rate = 0.0001f;     // 学习率
        int epochs = 100;                  // 训练轮数
        float learning_rate_decay = 0.95f; // 学习率衰减
        int decay_interval = 10;           // 衰减间隔
        int max_training_count = 100;      // 最大训练次数
        bool enable_gradient_clipping = true; // 启用梯度裁剪
        float gradient_clip_threshold = 1.0f; // 梯度裁剪阈值
    } training;
    
    // 周期性训练配置
    struct PeriodicConfig {
        int interval_samples = 100;        // 样本间隔
        int interval_time_ms = 60000;      // 时间间隔(ms)
        bool use_time_based = false;       // 是否基于时间
        int max_periods = 1000;            // 最大周期数
    } periodic;
    
    // 事件驱动配置
    struct EventDrivenConfig {
        float error_threshold = 0.05f;     // 误差阈值
        int consecutive_high_error = 3;    // 连续高误差次数
        float improvement_threshold = 0.01f; // 改进阈值
        bool enable_early_stopping = true; // 启用早停
        int patience = 10;                 // 耐心值
    } event_driven;
    
    // 参数管理配置
    struct ParameterConfig {
        std::string online_param_file = ""; // 在线参数文件路径
        bool auto_save = true;             // 自动保存
        int save_interval = 50;            // 保存间隔
        std::string save_path = "./online_params/"; // 保存路径
        bool backup_pretrained = true;     // 备份预训练参数
        float merge_weight = 0.5f;         // 合并权重
    } parameter;
    
    // 模型选择配置
    struct ModelSelectionConfig {
        std::string strategy = "Trial";    // 策略: "Trial" 或 "Adapt"
        int trial_history_length = 30;     // Trial历史长度
        int adapt_interval = 6;            // Adapt间隔
        bool enable_ensemble = false;      // 启用集成
        int ensemble_size = 3;             // 集成大小
    } model_selection;
    
    // 性能监控配置
    struct MonitoringConfig {
        bool enable_logging = true;        // 启用日志
        std::string log_level = "INFO";   // 日志级别
        std::string log_file = "./linseer_online.log"; // 日志文件
        bool enable_metrics = true;        // 启用指标监控
        int metrics_interval = 100;        // 指标间隔
        bool enable_alert = false;         // 启用告警
        float alert_threshold = 0.1f;      // 告警阈值
    } monitoring;
};

// 配置管理器类
// 
// 配置文件路径配置说明：
// 1. 可以通过环境变量 LINSEER_CONFIG_PATH 指定配置文件目录
// 2. 默认配置文件路径：/etc/ai_application/kpi/linseer_online.conf
// 3. 实际路径 = ${LINSEER_CONFIG_PATH}/linseer_online.conf 或默认路径
//
class OnlineConfigManager {
private:
    OnlineConfig config_;
    std::string config_file_;
    bool config_loaded_ = false;
    
public:
    OnlineConfigManager(const std::string& config_file = "/etc/ai_application/kpi/linseer_online.conf");
    
    // 加载配置
    bool loadConfig(const std::string& config_file = "/etc/ai_application/kpi/linseer_online.conf");
    
    // 保存配置
    bool saveConfig(const std::string& config_file = "/etc/ai_application/kpi/linseer_online.conf");
    
    // 获取配置
    const OnlineConfig& getConfig() const { return config_; }
    
    // 更新配置
    void updateConfig(const OnlineConfig& config);
    
    // 验证配置
    bool validateConfig() const;
    
    // 重置为默认配置
    void resetToDefault();
    
    // 解析配置文件
    bool parseConfigFile(const std::string& filename);
    
    // 设置配置值
    void setConfigValue(const std::string& section, const std::string& key, const std::string& value);
    
    // 生成配置文件模板
    static std::string generateConfigTemplate();
};

#endif // LINSEER_ONLINE_CONFIG_H 
