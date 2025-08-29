#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <assert.h>
#include <unistd.h> // for getcwd
#include <limits.h> // for PATH_MAX
#include <filesystem> 
#include <semaphore.h>
//#include "dynet/training.h"
#include "dynet/expr.h"
#include "dynet/io.h"
#include "LinSeer_TS_Gauss_C.h"

namespace fs = std::filesystem;

using namespace std;
using namespace dynet;

// 计算均值绝对误差
dynet::real MAE(const std::vector<dynet::real>& pred, const std::vector<dynet::real>& true_vals) {
    assert(pred.size() == true_vals.size());
    dynet::real sum = 0.0;
    for (size_t i = 0; i < pred.size(); ++i) {
        sum += std::abs(pred[i] - true_vals[i]);
    }
    return sum / pred.size();
}

// 计算均方误差
dynet::real MSE(const std::vector<dynet::real>& pred, const std::vector<dynet::real>& true_vals) {
    assert(pred.size() == true_vals.size());
    dynet::real sum = 0.0;
    for (size_t i = 0; i < pred.size(); ++i) {
        sum += std::pow(pred[i] - true_vals[i], 2);
    }
    return sum / pred.size();
}

dynet::real mean(const std::vector<dynet::real>& data) {
    if (data.empty()) return 0.0;
    dynet::real sum = std::accumulate(data.begin(), data.end(), 0.0);
    return sum / data.size();
}

dynet::real stddev(const std::vector<dynet::real>& data) {
    dynet::real m = mean(data);
    dynet::real accum = 0.0;
    for (auto& d : data) {
        accum += (d - m) * (d - m);
    }
    return std::sqrt(accum / (data.size() - 1));
}

dynet::real median(std::vector<dynet::real>& data) {
    std::sort(data.begin(), data.end());
    size_t mid = data.size() / 2;
    return data[mid];
}

// Function to compute moving average and prediction intervals
std::tuple<std::vector<dynet::real>, std::vector<dynet::real>, std::vector<dynet::real>>
moving_average(int window, const std::vector<dynet::real>& data, int pred_length) {
    // Determine the standard deviation of the last 'window' elements
    std::vector<dynet::real> recent_data(data.end() - window, data.end());
    dynet::real sigma = stddev(recent_data);

    std::vector<dynet::real> yhat;
    std::vector<dynet::real> data_copy = data;

    for (int i = 0; i < pred_length; ++i) {
        // Compute the mean of the last 'window' elements
        dynet::real next = mean(std::vector<dynet::real>(data_copy.end() - window, data_copy.end()));
        data_copy.push_back(next);
        yhat.push_back(next);
    }

    // Define upper and lower prediction intervals
    std::vector<dynet::real> y_upper(yhat.size());
    std::vector<dynet::real> y_lower(yhat.size());

    std::transform(yhat.begin(), yhat.end(), y_upper.begin(), [sigma](dynet::real val) { return val + 3 * sigma; });
    std::transform(yhat.begin(), yhat.end(), y_lower.begin(), [sigma](dynet::real val) { return val - 3 * sigma; });

    return std::make_tuple(yhat, y_upper, y_lower);
}

std::string getExecutableDir() {
    char buffer[PATH_MAX];
    ssize_t len = readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
    if(len != -1) {
        buffer[len] = '\0'; // Null-terminate the string
        std::string path(buffer);
        size_t pos = path.find_last_of('/');
        if (pos != std::string::npos) {
            return path.substr(0, pos);
        } else {
            throw std::runtime_error("无法找到目录分隔符");
        }
    } else {
        throw std::runtime_error("无法读取可执行文件路径");
    }
}

// This is a sample class which implements the DLinear_mod model 
class DLinear_mod_Model {
private:
  // 计算移动平均
  vector<dynet::real> moving_average( vector<dynet::real>& x, int kernel_size, int stride) {
      int pad_length = (kernel_size - 1) / 2;
      vector<dynet::real> x_padded(x.begin(), x.end());
      vector<dynet::real> averages;

      // 填充两端
      for (int i = 0; i < pad_length; ++i) {
          x_padded.insert(x_padded.begin(), x[0]);
          x_padded.push_back(x.back());
      }

      // 计算移动平均
      for (int i = 0; i <= static_cast<int>(x_padded.size()) - kernel_size; i += stride) {
          dynet::real sum = 0.0;
          for (int j = i; j < i + kernel_size; ++j) {
              sum += x_padded[j];
          }
          averages.push_back(sum / kernel_size);
      }

      return averages;
  }

  // 执行时间序列分解
  pair<vector<dynet::real>, vector<dynet::real>> series_decomp(vector<dynet::real>& x, int kernel_size = 25, int stride = 1) {
      auto moving_mean = moving_average(x, kernel_size, stride);

      // 填充移动平均以匹配原始数据的长度
      int pad_width = (x.size() - moving_mean.size()) / 2;
      vector<dynet::real> moving_mean_padded;
      moving_mean_padded.reserve(x.size());
      std::fill_n(std::back_inserter(moving_mean_padded), pad_width, moving_mean[0]);
      std::copy(moving_mean.begin(), moving_mean.end(), std::back_inserter(moving_mean_padded));
      std::fill_n(std::back_inserter(moving_mean_padded), pad_width, moving_mean.back());

      // 计算残差
      vector<dynet::real> res;
      res.reserve(x.size());
      for (size_t i = 0; i < x.size(); ++i) {
          res.push_back(x[i] - moving_mean_padded[i]);
      }

      return {res, moving_mean_padded};
  }

public:
  unsigned seq_len,pred_len,kernel_size;

  Expression eLinear_Seasonal_W, eLinear_Seasonal_b, eLinear_Trend_W, eLinear_Trend_b, eOnline_layer_Seasonal_W, eOnline_layer_Seasonal_b, eOnline_layer_Trend_W, eOnline_layer_Trend_b;
  Parameter pLinear_Seasonal_W, pLinear_Seasonal_b, pLinear_Trend_W, pLinear_Trend_b, pOnline_layer_Seasonal_W, pOnline_layer_Seasonal_b, pOnline_layer_Trend_W, pOnline_layer_Trend_b;

  // It is important to have a null default constructor for the class, as
  // we would first need to read the class object from the file, followed by
  // the dynet model which has saved parameters.
  DLinear_mod_Model() {}

  DLinear_mod_Model( ParameterCollection& m, unsigned seq_len_init=720, unsigned pred_len_init=72, unsigned kernel_size_init=25 ) {
    seq_len = seq_len_init;
    pred_len = pred_len_init;
    kernel_size = kernel_size_init;
    
    InitParams(m);
  }
  void InitParams(ParameterCollection& m) {
    pLinear_Seasonal_W = m.add_parameters({pred_len, seq_len});
    pLinear_Seasonal_b = m.add_parameters({pred_len});
    pLinear_Trend_W = m.add_parameters({pred_len, seq_len});
    pLinear_Trend_b = m.add_parameters({pred_len});

    pOnline_layer_Seasonal_W = m.add_parameters({pred_len, pred_len});
    pOnline_layer_Seasonal_b = m.add_parameters({pred_len});
    pOnline_layer_Trend_W = m.add_parameters({pred_len, pred_len});
    pOnline_layer_Trend_b = m.add_parameters({pred_len});
  }

  void NewGraph(ComputationGraph& cg) {
    eLinear_Seasonal_W = parameter(cg, pLinear_Seasonal_W);
    eLinear_Seasonal_b = parameter(cg, pLinear_Seasonal_b);
    eLinear_Trend_W = parameter(cg, pLinear_Trend_W);
    eLinear_Trend_b = parameter(cg, pLinear_Trend_b);

    eOnline_layer_Seasonal_W = parameter(cg, pOnline_layer_Seasonal_W);
    eOnline_layer_Seasonal_b = parameter(cg, pOnline_layer_Seasonal_b);
    eOnline_layer_Trend_W = parameter(cg, pOnline_layer_Trend_W);
    eOnline_layer_Trend_b = parameter(cg, pOnline_layer_Trend_b);
  }

  void PrintParamValues(ParameterCollection& model) {
    // 获取并输出参数的实际值
    Tensor tLinear_Seasonal_W = pLinear_Seasonal_W.get_storage().values;
    Tensor tLinear_Seasonal_b = pLinear_Seasonal_b.get_storage().values;
    Tensor tLinear_Trend_W = pLinear_Trend_W.get_storage().values;
    Tensor tLinear_Trend_b = pLinear_Trend_b.get_storage().values;

    Tensor tOnline_layer_Seasonal_W = pOnline_layer_Seasonal_W.get_storage().values;
    Tensor tOnline_layer_Seasonal_b = pOnline_layer_Seasonal_b.get_storage().values;
    Tensor tOnline_layer_Trend_W = pOnline_layer_Trend_W.get_storage().values;
    Tensor tOnline_layer_Trend_b = pOnline_layer_Trend_b.get_storage().values;

    cerr << "Parameter Linear_Seasonal_W values:\n";
    cerr << as_vector(tLinear_Seasonal_W) << endl;
    cerr << "Parameter Linear_Seasonal_b values:\n";
    cerr << as_vector(tLinear_Seasonal_b) << endl;

    cerr << "Parameter Linear_Trend_W values:\n";
    cerr << as_vector(tLinear_Trend_W) << endl;
    cerr << "Parameter Linear_Trend_b values:\n";
    cerr << as_vector(tLinear_Trend_b) << endl;

    cerr << "Parameter Online_layer_Seasonal_W values:\n";
    cerr << as_vector(tOnline_layer_Seasonal_W) << endl;
    cerr << "Parameter Online_layer_Seasonal_b values:\n";
    cerr << as_vector(tOnline_layer_Seasonal_b) << endl;
    cerr << "Parameter Online_layer_Trend_W values:\n";
    cerr << as_vector(tOnline_layer_Trend_W) << endl;
    cerr << "Parameter Online_layer_Trend_b values:\n";
    cerr << as_vector(tOnline_layer_Trend_b) << endl;
  }
  /*
  dynet::real Train(const vector<dynet::real>& input, dynet::real gold_output, SimpleSGDTrainer& trainer) {
    ComputationGraph cg;
    NewGraph(cg);

    Expression x = dynet::input(cg, {(unsigned int)input.size()}, &input);
    Expression y = dynet::input(cg, &gold_output);

    Expression h = tanh(W*x + b);
    Expression y_pred = V*h + a;
    Expression loss = squared_distance(y_pred, y);

    dynet::real return_loss = as_scalar(cg.forward(loss));
    cg.backward(loss);
    trainer.update();
    return return_loss;
  }
  */
   
  vector<dynet::real> predict(vector<dynet::real>& input) {
    ComputationGraph cg;
    NewGraph(cg);

    //auto [input_season, input_trend] = series_decomp (input);
    auto series_decomp_result = series_decomp(input);
    vector<dynet::real>& input_season = std::get<0>(series_decomp_result);
    vector<dynet::real>& input_trend = std::get<1>(series_decomp_result);

    Expression season_dy = dynet::input(cg, {(unsigned int)input_season.size()}, &input_season);
    Expression trend_dy = dynet::input(cg, {(unsigned int)input_trend.size()}, &input_trend);

    Expression seasonal_output = dynet::affine_transform({eLinear_Seasonal_b, eLinear_Seasonal_W, season_dy});
    //Expression seasonal_output = eLinear_Seasonal_W * season_dy; //eLinear_Seasonal_b
    Expression trend_output = dynet::affine_transform({eLinear_Trend_b, eLinear_Trend_W, trend_dy});

    Expression seasonal_predict = dynet::affine_transform({eOnline_layer_Seasonal_b, eOnline_layer_Seasonal_W, seasonal_output});
    Expression trend_predict = dynet::affine_transform({eOnline_layer_Trend_b, eOnline_layer_Trend_W, trend_output});

    Expression y_pred = seasonal_predict + trend_predict;

    return as_vector(cg.forward(y_pred));    
  }
};

void WriteToFile(string& filename, ParameterCollection& dynet_model) {
  TextFileSaver saver(filename);
  saver.save(dynet_model);
}

void ReadFromFile(string& filename, ParameterCollection& dynet_model) {
  TextFileLoader loader(filename);
  loader.populate(dynet_model);
}


// 全局变量定义
int global_DLinear_Init = 0;
int global_DLinear_model_num = 6;
const int global_DLinear_HisLen = 720;
const int global_DLinear_PredLen = 72;
const int MAX_DLinear_model_num = 8;
DLinear_mod_Model* global_DLinear_model_list[MAX_DLinear_model_num] = { nullptr };

std::unordered_map<std::string, int> global_DLinear_ModelMap_dict;
std::unordered_map<std::string, int> global_DLinear_ModelMap_Cnt_dict;
std::unordered_map<std::string, std::vector<int>> global_DLinear_ModelChoose_dist;
const int global_DLinear_ModelChoose_num = 30;
const int global_DLinear_Adapt_num = 6;

sem_t gloabl_DLinear_semaphore; 
int global_semaphore_Init = 0;

std::tuple<std::vector<dynet::real>, std::vector<dynet::real>, std::vector<dynet::real>>
dlinear_mod_720_72(int modelid, int window, const std::vector<dynet::real>& data, int pred_length, int scale, const std::string& scaler) {
    assert(window == global_DLinear_HisLen && "param window is illegal");

    std::vector<dynet::real> data_in(data.end() - global_DLinear_HisLen, data.end());

    dynet::real sigma = stddev(data_in);
    std::vector<dynet::real> y_data = data_in;
    std::vector<dynet::real> yhat;

    std::vector<dynet::real> outputs;

    assert(modelid < global_DLinear_model_num && "Modelid is illegal");

    DLinear_mod_Model& DLinear_model = *global_DLinear_model_list[modelid];

    int output_length = pred_length;
    while (output_length > 0) {
        std::vector<dynet::real> input_data = y_data;

        if (scale == 0) {
            dynet::real means = mean(input_data);
            dynet::real stdev = stddev(input_data);
            for (auto& d : input_data) {
                d = (d - means) / stdev;
            }

            outputs = DLinear_model.predict(input_data);

            for (auto& d : outputs) {
                d = d * stdev + means;
            }
        }else {
            outputs = DLinear_model.predict(input_data);
          }

        int min_length = std::min(output_length, global_DLinear_PredLen);
        outputs.resize(min_length);
        yhat.insert(yhat.end(), outputs.begin(), outputs.end());
        output_length -= min_length;
        y_data.insert(y_data.end(), outputs.begin(), outputs.end());
        if (y_data.size() > global_DLinear_HisLen) {
            y_data.erase(y_data.begin(), y_data.end() - global_DLinear_HisLen);
        }
    }

    std::vector<dynet::real> y_upper, y_lower;
    for (const dynet::real& val : yhat) {
        y_upper.push_back(val + 3 * sigma);
        y_lower.push_back(val - 3 * sigma);
    }

    return std::make_tuple(yhat, y_upper, y_lower);
}

std::tuple<std::vector<dynet::real>, std::vector<dynet::real>, std::vector<dynet::real>>
LinSeer_TS_Gauss_CPP(const std::string& uuid, int window, const std::vector<dynet::real>& data, int pred_length, int scale, const std::string& modelmap) {
    int model_his_len = global_DLinear_HisLen;
    int model_pred_len = global_DLinear_PredLen;
    
    int seq_len = window;
    
    if (seq_len < model_his_len + model_pred_len) {
        return moving_average(window, data, pred_length);
    }
        
    if ( global_semaphore_Init == 0) {
        global_semaphore_Init = 1;
        sem_init(&gloabl_DLinear_semaphore, 0, 8); 
    }

    sem_wait(&gloabl_DLinear_semaphore); 

    if (global_DLinear_Init == 0) {
        int init_argc = 0;
        char** init_argv = nullptr;
        dynet::initialize(init_argc, init_argv);
        
        std::string Model_Path;
        const char* szModelPath = std::getenv("LINSEER_TS_GAUSS_MODEL_PATH");
        if (szModelPath) {
            std::cout << "Environment variable LINSEER_TS_GAUSS_MODEL_PATH is: " << szModelPath << std::endl;
            Model_Path = std::string(szModelPath) + "/checkpoints/";
        } else {
            Model_Path = getExecutableDir(); 
            std::cerr << "Environment variable LINSEER_TS_GAUSS_MODEL_PATH is not set. Change to " << Model_Path << std::endl;
            Model_Path = Model_Path + "/checkpoints/";
        }

        int subdir_count = 0;
        for (const auto& entry : fs::directory_iterator(Model_Path)) {
            if (fs::is_directory(entry.status())) {
                ++subdir_count;
            }
        }

        if (subdir_count > 0) {
            std::cout << "set global_DLinear_model_num=" << subdir_count << std::endl;
            global_DLinear_model_num = subdir_count;
        }

        for (int i = 1; i <= global_DLinear_model_num; ++i) {
            std::string setting = "DLinear_mod_Standard_Class" + std::to_string(i) + "_" + std::to_string(model_his_len) + "_" + std::to_string(model_pred_len) ;
            //std::string current_directory = getExecutableDir(); 
            std::string path = Model_Path + setting;
            assert(std::filesystem::exists(path) && "model path does not exist");

            ParameterCollection m;
            global_DLinear_model_list[i-1] = new  DLinear_mod_Model(m, model_his_len, model_pred_len, 25);

            std::string filePath = path + "/checkpoint-c.model";
            ReadFromFile(filePath, m);  // Reading from file
        }
        global_DLinear_Init = 1;
    }
    
    int modelid = global_DLinear_model_num;
    if (modelmap == "Trial") {
        if (global_DLinear_ModelMap_dict.find(uuid) != global_DLinear_ModelMap_dict.end()) {
            modelid = global_DLinear_ModelMap_dict[uuid];
        } else {
            if (global_DLinear_ModelChoose_dist.find(uuid) == global_DLinear_ModelChoose_dist.end()) {
                global_DLinear_ModelChoose_dist[uuid] = {};
            }
        
            std::vector<int>& ModelChooseList = global_DLinear_ModelChoose_dist[uuid];
        
            std::vector<dynet::real> loss_list;
            std::vector<dynet::real> data_in(data.begin(), data.begin() + model_his_len);
            std::vector<dynet::real> groundtruth(data.begin() + model_his_len, data.begin() + model_his_len + model_pred_len);
            for (int i = 0; i < global_DLinear_model_num; ++i) {
                auto result = dlinear_mod_720_72(i, model_his_len, data_in, model_pred_len, scale, "Standard");
                std::vector<dynet::real> yhat = std::get<0>(result);
                dynet::real loss = MSE(yhat, groundtruth);
                loss_list.push_back(loss);
            }
        
            auto min_it = std::min_element(loss_list.begin(), loss_list.end());
            int index = std::distance(loss_list.begin(), min_it);
            ModelChooseList.push_back(index);
            modelid = index;
        
            if (ModelChooseList.size() >= global_DLinear_ModelChoose_num) {
                int most_common_value = std::max_element(ModelChooseList.begin(), ModelChooseList.end(), 
                [&](int a, int b) { return std::count(ModelChooseList.begin(), ModelChooseList.end(), a) < std::count(ModelChooseList.begin(), ModelChooseList.end(), b); })[0];

                global_DLinear_ModelMap_dict[uuid] = most_common_value;
                
                std::cout << "Search history for " << uuid << " is " << ModelChooseList << std::endl;
                std::cout << "UUID " << uuid << " map to model " << most_common_value << std::endl;
            
                global_DLinear_ModelChoose_dist.erase(uuid);
            }
        }
    } else if (modelmap == "Adapt") {
        int modelid_pre = global_DLinear_model_num;
        if (global_DLinear_ModelMap_dict.find(uuid) != global_DLinear_ModelMap_dict.end() && global_DLinear_ModelMap_Cnt_dict.find(uuid) != global_DLinear_ModelMap_Cnt_dict.end()) {
            if (global_DLinear_ModelMap_Cnt_dict[uuid] > 0) {
                modelid = global_DLinear_ModelMap_dict[uuid];
                global_DLinear_ModelMap_Cnt_dict[uuid]--;
            } else {
                modelid_pre = global_DLinear_ModelMap_dict[uuid];
            }
        }

        if (modelid == global_DLinear_model_num) {
            std::vector<dynet::real> loss_list;
            std::vector<dynet::real> data_in(data.begin(), data.begin() + model_his_len);
            std::vector<dynet::real> groundtruth(data.begin() + model_his_len, data.begin() + model_his_len + model_pred_len);
            for (int i = 0; i < global_DLinear_model_num; ++i) {
                auto result = dlinear_mod_720_72(i, model_his_len, data_in, model_pred_len, scale, "Standard");
                std::vector<dynet::real> yhat = std::get<0>(result);
                dynet::real loss = MSE(yhat, groundtruth);
                loss_list.push_back(loss);
            }
        
            auto min_it = std::min_element(loss_list.begin(), loss_list.end());
            int index = std::distance(loss_list.begin(), min_it);
            modelid = index;

            global_DLinear_ModelMap_dict[uuid] = modelid;
            if (global_DLinear_ModelMap_Cnt_dict.find(uuid) != global_DLinear_ModelMap_Cnt_dict.end() && global_DLinear_ModelMap_Cnt_dict[uuid] == 0) {
                if (modelid == modelid_pre) {
                    global_DLinear_ModelMap_Cnt_dict[uuid] = global_DLinear_Adapt_num;
                }
            } else {
                global_DLinear_ModelMap_Cnt_dict[uuid] = 0;
            }
        }
    }

    sem_post(&gloabl_DLinear_semaphore);

    assert(modelid < global_DLinear_model_num && "Modelid is illegal");

    std::vector<dynet::real> data_in(data.end() - model_his_len, data.end());
    auto result = dlinear_mod_720_72(modelid, model_his_len, data_in, pred_length, scale, "Standard");
   
    return result;
}

extern "C" LinSeer_Result_S LinSeer_TS_Gauss_C(const char* szUUID, int iWindow, const dynet_real* dyData, int iPred_length, int iScale, const char* szModelmap)
{
    std::vector<dynet::real> c_data(dyData, dyData + iWindow);

    auto result = LinSeer_TS_Gauss_CPP(szUUID, iWindow, c_data, iPred_length, iScale, szModelmap);

    // Create the result struct
    LinSeer_Result_S  stResult;

    // copy the first vector
    stResult.arr_yhat.size = std::get<0>(result).size();
    stResult.arr_yhat.data = new dynet_real[stResult.arr_yhat.size];
    std::copy(std::get<0>(result).begin(), std::get<0>(result).end(), stResult.arr_yhat.data);

    // copy the second vector
    stResult.arr_y_upper.size = std::get<1>(result).size();
    stResult.arr_y_upper.data = new dynet_real[stResult.arr_y_upper.size];
    std::copy(std::get<1>(result).begin(), std::get<1>(result).end(), stResult.arr_y_upper.data);

    // copy the third vector
    stResult.arr_y_lower.size = std::get<2>(result).size();
    stResult.arr_y_lower.data = new dynet_real[stResult.arr_y_lower.size];
    std::copy(std::get<2>(result).begin(), std::get<2>(result).end(), stResult.arr_y_lower.data);

    return stResult;

}

int global_DLinear_OnlineTraining_state = LINSEER_ONLINETRAINING_DISABLE;

extern "C" int LinSeer_OnlineTrainingState_Set(LINSEER_ONLINETRAINING_STATE_ENUM eOnlineState) {
    switch (eOnlineState) {
        case LINSEER_ONLINETRAINING_ENABLE:
            printf("Online training enabled.\n");
            global_DLinear_OnlineTraining_state = LINSEER_ONLINETRAINING_ENABLE;
            break;
        case LINSEER_ONLINETRAINING_DISABLE:
            printf("Online training disabled.\n");
            global_DLinear_OnlineTraining_state = LINSEER_ONLINETRAINING_DISABLE;
            break;
        case LINSEER_ONLINETRAINING_PAUSE:
            printf("Online training paused.\n");
            global_DLinear_OnlineTraining_state = LINSEER_ONLINETRAINING_DISABLE;
            break;
        case LINSEER_ONLINETRAINING_RESUME:
            printf("Online training resumed.\n");
            global_DLinear_OnlineTraining_state = LINSEER_ONLINETRAINING_RESUME;
            break;
        default:
            fprintf(stderr, "Invalid online training state.\n");
            return -1; 
    }
    return 0;  
}

/*
int main(int argc, char** argv) {
    // 初始化DyNet
    dynet::initialize(argc, argv);

    const unsigned seq_len = 792;
    const unsigned pred_len = 72;
    const unsigned kernel_size = 25;

    int scale = 0;
    std::string modelmap ="Trial";

    vector<dynet::real> x_values(seq_len);

    // 使用 for 循环填充矩阵
    for (size_t i = 0; i < x_values.size(); ++i) {
        x_values[i] = i;
    }

    std::cout << "Input Values:" <<x_values << std::endl;

    std::string uuid = "0-0-1";
    auto result = LinSeer_TS_Gauss(uuid, seq_len, x_values, pred_len, scale, modelmap);
    std::vector<dynet::real> yhat = std::get<0>(result);

    std::cout << "yhat: ";
    for (dynet::real val : yhat) {
        std::cout << val << " ";
    }
    std::cout << std::endl;

    // 其他代码实现
    return 0;
}
*/