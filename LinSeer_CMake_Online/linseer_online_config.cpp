#include "linseer_online_config.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <iomanip>

OnlineConfigManager::OnlineConfigManager(const std::string& config_file) 
    : config_file_(config_file), config_loaded_(false) {
    loadConfig(config_file);
}

bool OnlineConfigManager::loadConfig(const std::string& config_file) {
    if (!config_file.empty()) {
        config_file_ = config_file;
    }
    
    if (config_file_.empty()) {
        std::cerr << "Config file path is empty" << std::endl;
        return false;
    }
    
    return parseConfigFile(config_file_);
}

bool OnlineConfigManager::parseConfigFile(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Cannot open config file: " << filename << std::endl;
        return false;
    }
    
    std::string line;
    std::string current_section = "";
    
    while (std::getline(file, line)) {
        // 去除前后空白字符
        line.erase(0, line.find_first_not_of(" \t"));
        line.erase(line.find_last_not_of(" \t") + 1);
        
        // 跳过空行和注释行
        if (line.empty() || line[0] == '#' || line[0] == ';') {
            continue;
        }
        
        // 检查是否是节标题
        if (line[0] == '[' && line.back() == ']') {
            current_section = line.substr(1, line.length() - 2);
            continue;
        }
        
        // 解析键值对
        size_t pos = line.find('=');
        if (pos != std::string::npos) {
            std::string key = line.substr(0, pos);
            std::string value = line.substr(pos + 1);
            
            // 去除键值对的空白字符
            key.erase(0, key.find_first_not_of(" \t"));
            key.erase(key.find_last_not_of(" \t") + 1);
            value.erase(0, value.find_first_not_of(" \t"));
            value.erase(value.find_last_not_of(" \t") + 1);
            
            // 根据节和键设置配置值
            setConfigValue(current_section, key, value);
        }
    }
    
    config_loaded_ = true;
    return validateConfig();
}

void OnlineConfigManager::setConfigValue(const std::string& section, const std::string& key, const std::string& value) {
    if (section == "Basic") {
        if (key == "enabled") {
            config_.enabled = (value == "true" || value == "1");
        } else if (key == "enable_strategy") {
            if (value == "ALWAYS_ON") config_.enable_strategy = OnlineEnableStrategy::ALWAYS_ON;
            else if (value == "TIME_WINDOW") config_.enable_strategy = OnlineEnableStrategy::TIME_WINDOW;
            else if (value == "ADAPTIVE") config_.enable_strategy = OnlineEnableStrategy::ADAPTIVE;
            else if (value == "MANUAL") config_.enable_strategy = OnlineEnableStrategy::MANUAL;
        } else if (key == "training_strategy") {
            if (value == "ONE_SHOT") config_.training_strategy = TrainingStrategy::ONE_SHOT;
            else if (value == "PERIODIC") config_.training_strategy = TrainingStrategy::PERIODIC;
            else if (value == "CONTINUOUS") config_.training_strategy = TrainingStrategy::CONTINUOUS;
            else if (value == "EVENT_DRIVEN") config_.training_strategy = TrainingStrategy::EVENT_DRIVEN;
        } else if (key == "param_load_strategy") {
            if (value == "LOAD_AT_STARTUP") config_.param_load_strategy = ParameterLoadStrategy::LOAD_AT_STARTUP;
            else if (value == "LOAD_ON_DEMAND") config_.param_load_strategy = ParameterLoadStrategy::LOAD_ON_DEMAND;
            else if (value == "MERGE_WITH_PRETRAINED") config_.param_load_strategy = ParameterLoadStrategy::MERGE_WITH_PRETRAINED;
        }
    } else if (section == "TimeWindow") {
        if (key == "enabled") config_.time_window.enabled = (value == "true" || value == "1");
        else if (key == "start_hour") config_.time_window.start_hour = std::stoi(value);
        else if (key == "end_hour") config_.time_window.end_hour = std::stoi(value);
        else if (key == "start_day") config_.time_window.start_day = std::stoi(value);
        else if (key == "end_day") config_.time_window.end_day = std::stoi(value);
        else if (key == "weekdays") {
            config_.time_window.weekdays.clear();
            std::stringstream ss(value);
            std::string item;
            while (std::getline(ss, item, ',')) {
                config_.time_window.weekdays.push_back(std::stoi(item));
            }
        }
    } else if (section == "Adaptive") {
        if (key == "strategy") {
            if (value == "FIXED_THRESHOLD") config_.adaptive.strategy = AdaptiveStrategy::FIXED_THRESHOLD;
            else if (value == "DYNAMIC_THRESHOLD") config_.adaptive.strategy = AdaptiveStrategy::DYNAMIC_THRESHOLD;
            else if (value == "QUALITY_BASED") config_.adaptive.strategy = AdaptiveStrategy::QUALITY_BASED;
        } else if (key == "mape_threshold") config_.adaptive.mape_threshold = std::stof(value);
        else if (key == "mse_threshold") config_.adaptive.mse_threshold = std::stof(value);
        else if (key == "min_sample_interval") config_.adaptive.min_sample_interval = std::stoi(value);
        else if (key == "max_sample_interval") config_.adaptive.max_sample_interval = std::stoi(value);
        else if (key == "quality_threshold") config_.adaptive.quality_threshold = std::stof(value);
        else if (key == "outlier_detection_window") config_.adaptive.outlier_detection_window = std::stoi(value);
    } else if (section == "Training") {
        if (key == "batch_size") config_.training.batch_size = std::stoi(value);
        else if (key == "learning_rate") config_.training.learning_rate = std::stof(value);
        else if (key == "epochs") config_.training.epochs = std::stoi(value);
        else if (key == "learning_rate_decay") config_.training.learning_rate_decay = std::stof(value);
        else if (key == "decay_interval") config_.training.decay_interval = std::stoi(value);
        else if (key == "max_training_count") config_.training.max_training_count = std::stoi(value);
        else if (key == "enable_gradient_clipping") config_.training.enable_gradient_clipping = (value == "true" || value == "1");
        else if (key == "gradient_clip_threshold") config_.training.gradient_clip_threshold = std::stof(value);
    } else if (section == "Periodic") {
        if (key == "interval_samples") config_.periodic.interval_samples = std::stoi(value);
        else if (key == "interval_time_ms") config_.periodic.interval_time_ms = std::stoi(value);
        else if (key == "use_time_based") config_.periodic.use_time_based = (value == "true" || value == "1");
        else if (key == "max_periods") config_.periodic.max_periods = std::stoi(value);
    } else if (section == "EventDriven") {
        if (key == "error_threshold") config_.event_driven.error_threshold = std::stof(value);
        else if (key == "consecutive_high_error") config_.event_driven.consecutive_high_error = std::stoi(value);
        else if (key == "improvement_threshold") config_.event_driven.improvement_threshold = std::stof(value);
        else if (key == "enable_early_stopping") config_.event_driven.enable_early_stopping = (value == "true" || value == "1");
        else if (key == "patience") config_.event_driven.patience = std::stoi(value);
    } else if (section == "Parameter") {
        if (key == "online_param_file") config_.parameter.online_param_file = value;
        else if (key == "auto_save") config_.parameter.auto_save = (value == "true" || value == "1");
        else if (key == "save_interval") config_.parameter.save_interval = std::stoi(value);
        else if (key == "save_path") config_.parameter.save_path = value;
        else if (key == "backup_pretrained") config_.parameter.backup_pretrained = (value == "true" || value == "1");
        else if (key == "merge_weight") config_.parameter.merge_weight = std::stof(value);
    } else if (section == "ModelSelection") {
        if (key == "strategy") config_.model_selection.strategy = value;
        else if (key == "trial_history_length") config_.model_selection.trial_history_length = std::stoi(value);
        else if (key == "adapt_interval") config_.model_selection.adapt_interval = std::stoi(value);
        else if (key == "enable_ensemble") config_.model_selection.enable_ensemble = (value == "true" || value == "1");
        else if (key == "ensemble_size") config_.model_selection.ensemble_size = std::stoi(value);
    } else if (section == "Monitoring") {
        if (key == "enable_logging") config_.monitoring.enable_logging = (value == "true" || value == "1");
        else if (key == "log_level") config_.monitoring.log_level = value;
        else if (key == "log_file") config_.monitoring.log_file = value;
        else if (key == "enable_metrics") config_.monitoring.enable_metrics = (value == "true" || value == "1");
        else if (key == "metrics_interval") config_.monitoring.metrics_interval = std::stoi(value);
        else if (key == "enable_alert") config_.monitoring.enable_alert = (value == "true" || value == "1");
        else if (key == "alert_threshold") config_.monitoring.alert_threshold = std::stof(value);
    }
}

bool OnlineConfigManager::saveConfig(const std::string& config_file) {
    std::string filename = config_file.empty() ? config_file_ : config_file;
    if (filename.empty()) {
        std::cerr << "Config file path is empty" << std::endl;
        return false;
    }
    
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Cannot create config file: " << filename << std::endl;
        return false;
    }
    
    // 写入基础配置
    file << "[Basic]\n";
    file << "enabled=" << (config_.enabled ? "true" : "false") << "\n";
    file << "enable_strategy=";
    switch (config_.enable_strategy) {
        case OnlineEnableStrategy::ALWAYS_ON: file << "ALWAYS_ON"; break;
        case OnlineEnableStrategy::TIME_WINDOW: file << "TIME_WINDOW"; break;
        case OnlineEnableStrategy::ADAPTIVE: file << "ADAPTIVE"; break;
        case OnlineEnableStrategy::MANUAL: file << "MANUAL"; break;
    }
    file << "\n";
    
    file << "training_strategy=";
    switch (config_.training_strategy) {
        case TrainingStrategy::ONE_SHOT: file << "ONE_SHOT"; break;
        case TrainingStrategy::PERIODIC: file << "PERIODIC"; break;
        case TrainingStrategy::CONTINUOUS: file << "CONTINUOUS"; break;
        case TrainingStrategy::EVENT_DRIVEN: file << "EVENT_DRIVEN"; break;
    }
    file << "\n";
    
    file << "param_load_strategy=";
    switch (config_.param_load_strategy) {
        case ParameterLoadStrategy::LOAD_AT_STARTUP: file << "LOAD_AT_STARTUP"; break;
        case ParameterLoadStrategy::LOAD_ON_DEMAND: file << "LOAD_ON_DEMAND"; break;
        case ParameterLoadStrategy::MERGE_WITH_PRETRAINED: file << "MERGE_WITH_PRETRAINED"; break;
    }
    file << "\n\n";
    
    // 写入时间窗口配置
    file << "[TimeWindow]\n";
    file << "enabled=" << (config_.time_window.enabled ? "true" : "false") << "\n";
    file << "start_hour=" << config_.time_window.start_hour << "\n";
    file << "end_hour=" << config_.time_window.end_hour << "\n";
    file << "start_day=" << config_.time_window.start_day << "\n";
    file << "end_day=" << config_.time_window.end_day << "\n";
    file << "weekdays=";
    for (size_t i = 0; i < config_.time_window.weekdays.size(); ++i) {
        if (i > 0) file << ",";
        file << config_.time_window.weekdays[i];
    }
    file << "\n\n";
    
    // 写入自适应配置
    file << "[Adaptive]\n";
    file << "strategy=";
    switch (config_.adaptive.strategy) {
        case AdaptiveStrategy::FIXED_THRESHOLD: file << "FIXED_THRESHOLD"; break;
        case AdaptiveStrategy::DYNAMIC_THRESHOLD: file << "DYNAMIC_THRESHOLD"; break;
        case AdaptiveStrategy::QUALITY_BASED: file << "QUALITY_BASED"; break;
    }
    file << "\n";
    file << "mape_threshold=" << config_.adaptive.mape_threshold << "\n";
    file << "mse_threshold=" << config_.adaptive.mse_threshold << "\n";
    file << "min_sample_interval=" << config_.adaptive.min_sample_interval << "\n";
    file << "max_sample_interval=" << config_.adaptive.max_sample_interval << "\n";
    file << "quality_threshold=" << config_.adaptive.quality_threshold << "\n";
    file << "outlier_detection_window=" << config_.adaptive.outlier_detection_window << "\n\n";
    
    // 写入训练配置
    file << "[Training]\n";
    file << "batch_size=" << config_.training.batch_size << "\n";
    file << "learning_rate=" << config_.training.learning_rate << "\n";
    file << "epochs=" << config_.training.epochs << "\n";
    file << "learning_rate_decay=" << config_.training.learning_rate_decay << "\n";
    file << "decay_interval=" << config_.training.decay_interval << "\n";
    file << "max_training_count=" << config_.training.max_training_count << "\n";
    file << "enable_gradient_clipping=" << (config_.training.enable_gradient_clipping ? "true" : "false") << "\n";
    file << "gradient_clip_threshold=" << config_.training.gradient_clip_threshold << "\n\n";
    
    // 写入周期性配置
    file << "[Periodic]\n";
    file << "interval_samples=" << config_.periodic.interval_samples << "\n";
    file << "interval_time_ms=" << config_.periodic.interval_time_ms << "\n";
    file << "use_time_based=" << (config_.periodic.use_time_based ? "true" : "false") << "\n";
    file << "max_periods=" << config_.periodic.max_periods << "\n\n";
    
    // 写入事件驱动配置
    file << "[EventDriven]\n";
    file << "error_threshold=" << config_.event_driven.error_threshold << "\n";
    file << "consecutive_high_error=" << config_.event_driven.consecutive_high_error << "\n";
    file << "improvement_threshold=" << config_.event_driven.improvement_threshold << "\n";
    file << "enable_early_stopping=" << (config_.event_driven.enable_early_stopping ? "true" : "false") << "\n";
    file << "patience=" << config_.event_driven.patience << "\n\n";
    
    // 写入参数配置
    file << "[Parameter]\n";
    file << "online_param_file=" << config_.parameter.online_param_file << "\n";
    file << "auto_save=" << (config_.parameter.auto_save ? "true" : "false") << "\n";
    file << "save_interval=" << config_.parameter.save_interval << "\n";
    file << "save_path=" << config_.parameter.save_path << "\n";
    file << "backup_pretrained=" << (config_.parameter.backup_pretrained ? "true" : "false") << "\n";
    file << "merge_weight=" << config_.parameter.merge_weight << "\n\n";
    
    // 写入模型选择配置
    file << "[ModelSelection]\n";
    file << "strategy=" << config_.model_selection.strategy << "\n";
    file << "trial_history_length=" << config_.model_selection.trial_history_length << "\n";
    file << "adapt_interval=" << config_.model_selection.adapt_interval << "\n";
    file << "enable_ensemble=" << (config_.model_selection.enable_ensemble ? "true" : "false") << "\n";
    file << "ensemble_size=" << config_.model_selection.ensemble_size << "\n\n";
    
    // 写入监控配置
    file << "[Monitoring]\n";
    file << "enable_logging=" << (config_.monitoring.enable_logging ? "true" : "false") << "\n";
    file << "log_level=" << config_.monitoring.log_level << "\n";
    file << "log_file=" << config_.monitoring.log_file << "\n";
    file << "enable_metrics=" << (config_.monitoring.enable_metrics ? "true" : "false") << "\n";
    file << "metrics_interval=" << config_.monitoring.metrics_interval << "\n";
    file << "enable_alert=" << (config_.monitoring.enable_alert ? "true" : "false") << "\n";
    file << "alert_threshold=" << config_.monitoring.alert_threshold << "\n";
    
    file.close();
    return true;
}

bool OnlineConfigManager::validateConfig() const {
    // 验证时间窗口配置
    if (config_.time_window.enabled) {
        if (config_.time_window.start_hour < 0 || config_.time_window.start_hour > 23 ||
            config_.time_window.end_hour < 0 || config_.time_window.end_hour > 23) {
            std::cerr << "Invalid time window hours" << std::endl;
            return false;
        }
        if (config_.time_window.start_day < 1 || config_.time_window.start_day > 31 ||
            config_.time_window.end_day < 1 || config_.time_window.end_day > 31) {
            std::cerr << "Invalid time window days" << std::endl;
            return false;
        }
    }
    
    // 验证训练配置
    if (config_.training.batch_size <= 0 || config_.training.learning_rate <= 0 ||
        config_.training.epochs <= 0) {
        std::cerr << "Invalid training parameters" << std::endl;
        return false;
    }
    
    // 验证自适应配置
    if (config_.adaptive.mape_threshold < 0 || config_.adaptive.mse_threshold < 0 ||
        config_.adaptive.min_sample_interval < 0 || config_.adaptive.max_sample_interval < 0) {
        std::cerr << "Invalid adaptive parameters" << std::endl;
        return false;
    }
    
    // 验证周期性配置
    if (config_.periodic.interval_samples <= 0 || config_.periodic.interval_time_ms <= 0) {
        std::cerr << "Invalid periodic parameters" << std::endl;
        return false;
    }
    
    return true;
}

void OnlineConfigManager::updateConfig(const OnlineConfig& config) {
    config_ = config;
    if (validateConfig()) {
        saveConfig();
    }
}

void OnlineConfigManager::resetToDefault() {
    config_ = OnlineConfig();
    config_loaded_ = true;
}

std::string OnlineConfigManager::generateConfigTemplate() {
    return R"(
# LinSeer Online Learning Configuration File
# This file configures the online learning behavior of LinSeer system

[Basic]
# Enable online learning
enabled=false
# Enable strategy: ALWAYS_ON, TIME_WINDOW, ADAPTIVE, MANUAL
enable_strategy=MANUAL
# Training strategy: ONE_SHOT, PERIODIC, CONTINUOUS, EVENT_DRIVEN
training_strategy=CONTINUOUS
# Parameter load strategy: LOAD_AT_STARTUP, LOAD_ON_DEMAND, MERGE_WITH_PRETRAINED
param_load_strategy=LOAD_AT_STARTUP

[TimeWindow]
# Enable time window control
enabled=false
# Start hour (0-23)
start_hour=0
# End hour (0-23)
end_hour=23
# Start day (1-31)
start_day=1
# End day (1-31)
end_day=31
# Weekdays (1=Monday, 7=Sunday, comma separated)
weekdays=1,2,3,4,5,6,7

[Adaptive]
# Adaptive strategy: FIXED_THRESHOLD, DYNAMIC_THRESHOLD, QUALITY_BASED
strategy=FIXED_THRESHOLD
# MAPE threshold for adaptive control
mape_threshold=0.05
# MSE threshold for adaptive control
mse_threshold=0.01
# Minimum sample interval (ms)
min_sample_interval=50
# Maximum sample interval (ms)
max_sample_interval=5000
# Data quality threshold
quality_threshold=0.8
# Outlier detection window size
outlier_detection_window=48

[Training]
# Batch size for training
batch_size=64
# Learning rate
learning_rate=0.0001
# Number of training epochs
epochs=100
# Learning rate decay factor
learning_rate_decay=0.95
# Decay interval (epochs)
decay_interval=10
# Maximum training count
max_training_count=100
# Enable gradient clipping
enable_gradient_clipping=true
# Gradient clip threshold
gradient_clip_threshold=1.0

[Periodic]
# Sample interval for periodic training
interval_samples=100
# Time interval for periodic training (ms)
interval_time_ms=60000
# Use time-based periodic training
use_time_based=false
# Maximum number of periods
max_periods=1000

[EventDriven]
# Error threshold for event-driven training
error_threshold=0.05
# Consecutive high error count
consecutive_high_error=3
# Improvement threshold
improvement_threshold=0.01
# Enable early stopping
enable_early_stopping=true
# Patience for early stopping
patience=10

[Parameter]
# Online parameter file path
online_param_file=
# Auto save parameters
auto_save=true
# Save interval
save_interval=50
# Save path
save_path=./online_params/
# Backup pretrained parameters
backup_pretrained=true
# Merge weight with pretrained parameters
merge_weight=0.5

[ModelSelection]
# Model selection strategy: Trial, Adapt
strategy=Trial
# Trial history length
trial_history_length=30
# Adapt interval
adapt_interval=6
# Enable ensemble
enable_ensemble=false
# Ensemble size
ensemble_size=3

[Monitoring]
# Enable logging
enable_logging=true
# Log level: DEBUG, INFO, WARN, ERROR
log_level=INFO
# Log file path
log_file=./linseer_online.log
# Enable metrics monitoring
enable_metrics=true
# Metrics interval
metrics_interval=100
# Enable alert
enable_alert=false
# Alert threshold
alert_threshold=0.1
)";
} 
