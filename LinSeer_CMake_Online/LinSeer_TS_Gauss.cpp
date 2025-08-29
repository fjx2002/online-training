#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric> 
#include <stdlib.h>
#include <assert.h>
#ifdef _WIN32
    #include <windows.h>
    typedef HANDLE sem_t;
#else
    #include <unistd.h>
    #include <semaphore.h>
#endif
#include <limits.h> // for PATH_MAX
#include <filesystem> 
#include <fstream>
#include <sstream>
#include <string>
#include <cstring>
#include <unordered_map>
//#include "dynet/training.h"
//#include "dynet/expr.h"
//#include "dynet/io.h"
#include "LinSeer_TS_Gauss.h"


namespace fs = std::filesystem;
using namespace std;
//using namespace dynet;

// 计算均值绝对误差
float MAE(const std::vector<float>& pred, const std::vector<float>& true_vals) {
    assert(pred.size() == true_vals.size());
    float sum = 0.0;
    for (size_t i = 0; i < pred.size(); ++i) {
        sum += std::abs(pred[i] - true_vals[i]);
    }
    return sum / pred.size();
}

// 计算均方误差
float MSE(const std::vector<float>& pred, const std::vector<float>& true_vals) {
    assert(pred.size() == true_vals.size());
    float sum = 0.0;
    for (size_t i = 0; i < pred.size(); ++i) {
        sum += std::pow(pred[i] - true_vals[i], 2);
    }
    return sum / pred.size();
}

float mean(const std::vector<float>& data) {
    if (data.empty()) return 0.0;
    float sum = std::accumulate(data.begin(), data.end(), 0.0);
    return sum / data.size();
}

float stddev(const std::vector<float>& data) {
    float m = mean(data);
    float accum = 0.0;
    for (auto& d : data) {
        accum += (d - m) * (d - m);
    }
    return std::sqrt(accum / (data.size() - 1));
}

float median(std::vector<float>& data) {
    std::sort(data.begin(), data.end());
    size_t mid = data.size() / 2;
    return data[mid];
}

template <typename T>
std::ostream& operator<<(std::ostream& os, const std::vector<T>& vec) {
    os << "[";
    for (size_t i = 0; i < vec.size(); ++i) {
        if (i != 0) os << ", ";
        os << vec[i];
    }
    os << "]";
    return os;
}

// Function to compute moving average and prediction intervals
std::tuple<std::vector<float>, std::vector<float>, std::vector<float>>
moving_average(int window, const std::vector<float>& data, int pred_length) {
    // Determine the standard deviation of the last 'window' elements
    std::vector<float> recent_data(data.end() - window, data.end());
    float sigma = stddev(recent_data);

    std::vector<float> yhat;
    std::vector<float> data_copy = data;

    for (int i = 0; i < pred_length; ++i) {
        // Compute the mean of the last 'window' elements
        float next = mean(std::vector<float>(data_copy.end() - window, data_copy.end()));
        data_copy.push_back(next);
        yhat.push_back(next);
    }

    // Define upper and lower prediction intervals
    std::vector<float> y_upper(yhat.size());
    std::vector<float> y_lower(yhat.size());

    std::transform(yhat.begin(), yhat.end(), y_upper.begin(), [sigma](float val) { return val + 3 * sigma; });
    std::transform(yhat.begin(), yhat.end(), y_lower.begin(), [sigma](float val) { return val - 3 * sigma; });

    return std::make_tuple(yhat, y_upper, y_lower);
}

std::string getExecutableDir() {
#ifdef _WIN32
    char buffer[MAX_PATH];
    DWORD len = GetModuleFileNameA(NULL, buffer, MAX_PATH);
    if(len == 0) {
        throw std::runtime_error("无法读取可执行文件路径");
    }
    buffer[len] = '\0'; // Null-terminate the string
    std::string path(buffer);
    size_t pos = path.find_last_of('\\');  // Windows路径使用反斜杠
    if (pos != std::string::npos) {
        return path.substr(0, pos);
    } else {
        throw std::runtime_error("无法找到目录分隔符");
    }
#else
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
#endif
}


// This is a sample class which implements the DLinear_mod model 
class DLinear_mod_Model {
private:
  // 计算移动平均
  vector<float> moving_average( vector<float>& x, int kernel_size, int stride) {
      int pad_length = (kernel_size - 1) / 2;
      vector<float> x_padded(x.begin(), x.end());
      vector<float> averages;

      // 填充两端
      for (int i = 0; i < pad_length; ++i) {
          x_padded.insert(x_padded.begin(), x[0]);
          x_padded.push_back(x.back());
      }

      // 计算移动平均
      for (int i = 0; i <= static_cast<int>(x_padded.size()) - kernel_size; i += stride) {
          float sum = 0.0;
          for (int j = i; j < i + kernel_size; ++j) {
              sum += x_padded[j];
          }
          averages.push_back(sum / kernel_size);
      }

      return averages;
  }

  // 执行时间序列分解
  pair<vector<float>, vector<float>> series_decomp(vector<float>& x, int kernel_size = 25, int stride = 1) {
      auto moving_mean = moving_average(x, kernel_size, stride);

      // 填充移动平均以匹配原始数据的长度
      int pad_width = (x.size() - moving_mean.size()) / 2;
      vector<float> moving_mean_padded;
      moving_mean_padded.reserve(x.size());
      std::fill_n(std::back_inserter(moving_mean_padded), pad_width, moving_mean[0]);
      std::copy(moving_mean.begin(), moving_mean.end(), std::back_inserter(moving_mean_padded));
      std::fill_n(std::back_inserter(moving_mean_padded), pad_width, moving_mean.back());

      // 计算残差
      vector<float> res;
      res.reserve(x.size());
      for (size_t i = 0; i < x.size(); ++i) {
          res.push_back(x[i] - moving_mean_padded[i]);
      }

      return {res, moving_mean_padded};
  }

public:
  unsigned seq_len,pred_len,kernel_size;

  //Expression eLinear_Seasonal_W, eLinear_Seasonal_b, eLinear_Trend_W, eLinear_Trend_b, eOnline_layer_Seasonal_W, eOnline_layer_Seasonal_b, eOnline_layer_Trend_W, eOnline_layer_Trend_b;
  //Parameter pLinear_Seasonal_W, pLinear_Seasonal_b, pLinear_Trend_W, pLinear_Trend_b, pOnline_layer_Seasonal_W, pOnline_layer_Seasonal_b, pOnline_layer_Trend_W, pOnline_layer_Trend_b;
  vector<float> vLinear_Seasonal_W, vLinear_Seasonal_b, vLinear_Trend_W, vLinear_Trend_b, vOnline_layer_Seasonal_W, vOnline_layer_Seasonal_b, vOnline_layer_Trend_W, vOnline_layer_Trend_b;

  // It is important to have a null default constructor for the class, as
  // we would first need to read the class object from the file, followed by
  // the dynet model which has saved parameters.
  DLinear_mod_Model() {}

  DLinear_mod_Model( unsigned seq_len_init=720, unsigned pred_len_init=72, unsigned kernel_size_init=25 ) {
    seq_len = seq_len_init;
    pred_len = pred_len_init;
    kernel_size = kernel_size_init;
    
    //InitParams(m);
  }
  /*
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

  void SetParaValue() {
    Tensor tLinear_Seasonal_W = pLinear_Seasonal_W.get_storage().values;
    Tensor tLinear_Seasonal_b = pLinear_Seasonal_b.get_storage().values;
    Tensor tLinear_Trend_W = pLinear_Trend_W.get_storage().values;
    Tensor tLinear_Trend_b = pLinear_Trend_b.get_storage().values;   
    vLinear_Seasonal_W =  as_vector(tLinear_Seasonal_W);
    vLinear_Seasonal_b =  as_vector(tLinear_Seasonal_b);
    vLinear_Trend_W =  as_vector(tLinear_Trend_W);
    vLinear_Trend_b =  as_vector(tLinear_Trend_b); 
        
  }
  */
  //void PrintParamValues(ParameterCollection& model) {
 
  void PrintParamValues() {
    // 获取并输出参数的实际值
    #if 0
    Tensor tLinear_Seasonal_W = pLinear_Seasonal_W.get_storage().values;
    Tensor tLinear_Seasonal_b = pLinear_Seasonal_b.get_storage().values;
    Tensor tLinear_Trend_W = pLinear_Trend_W.get_storage().values;
    Tensor tLinear_Trend_b = pLinear_Trend_b.get_storage().values;

    Tensor tOnline_layer_Seasonal_W = pOnline_layer_Seasonal_W.get_storage().values;
    Tensor tOnline_layer_Seasonal_b = pOnline_layer_Seasonal_b.get_storage().values;
    Tensor tOnline_layer_Trend_W = pOnline_layer_Trend_W.get_storage().values;
    Tensor tOnline_layer_Trend_b = pOnline_layer_Trend_b.get_storage().values;

    //cerr << "Parameter Linear_Seasonal_W values:\n";
    //cerr << as_vector(tLinear_Seasonal_W) << endl;
    cerr << "Parameter Linear_Seasonal_b values:\n";
    cerr << as_vector(tLinear_Seasonal_b) << endl;

    cerr << "Parameter vLinear_Seasonal_b values:\n";
    cerr << vLinear_Seasonal_b << endl;
    #endif 
    
    #if 0
    vector<float> vLinear_Seasonal_W, vLinear_Seasonal_b, vLinear_Trend_W, vLinear_Trend_b;
    
    cerr << "Parameter vLinear_Seasonal_W values:\n";
    cerr << vLinear_Seasonal_W << endl;
    
    cerr << "Parameter vLinear_Seasonal_b values:\n";
    cerr << vLinear_Seasonal_b << endl;    
    
    cerr << "Parameter vLinear_Trend_W values:\n";
    cerr << vLinear_Trend_W << endl;    
    
    cerr << "Parameter vLinear_Trend_b values:\n";
    cerr << vLinear_Trend_b << endl;          
    #endif
    
    std::cout << "Size of vLinear_Seasonal_W: " << vLinear_Seasonal_W.size() << std::endl;
    std::cout << "Size of vLinear_Seasonal_b: " << vLinear_Seasonal_b.size() << std::endl;
    std::cout << "Size of vLinear_Trend_W: " << vLinear_Trend_W.size() << std::endl;
    std::cout << "Size of vLinear_Trend_b: " << vLinear_Trend_b.size() << std::endl;
    std::cout << "Size of vOnline_layer_Seasonal_W: " << vOnline_layer_Seasonal_W.size() << std::endl;
    std::cout << "Size of vOnline_layer_Seasonal_b: " << vOnline_layer_Seasonal_b.size() << std::endl;
    std::cout << "Size of vOnline_layer_Trend_W: " << vOnline_layer_Trend_W.size() << std::endl;
    std::cout << "Size of vOnline_layer_Trend_b: " << vOnline_layer_Trend_b.size() << std::endl;
    
    
    //cerr << "Parameter Linear_Trend_W values:\n";
    //cerr << as_vector(tLinear_Trend_W) << endl;
    //cerr << "Parameter Linear_Trend_b values:\n";
    //cerr << as_vector(tLinear_Trend_b) << endl;
/*
    cerr << "Parameter Online_layer_Seasonal_W values:\n";
    cerr << as_vector(tOnline_layer_Seasonal_W) << endl;
    cerr << "Parameter Online_layer_Seasonal_b values:\n";
    cerr << as_vector(tOnline_layer_Seasonal_b) << endl;
    cerr << "Parameter Online_layer_Trend_W values:\n";
    cerr << as_vector(tOnline_layer_Trend_W) << endl;
    cerr << "Parameter Online_layer_Trend_b values:\n";
    cerr << as_vector(tOnline_layer_Trend_b) << endl;
*/
  }

  /*
  float Train(const vector<float>& input, float gold_output, SimpleSGDTrainer& trainer) {
    ComputationGraph cg;
    NewGraph(cg);

    Expression x = dynet::input(cg, {(unsigned int)input.size()}, &input);
    Expression y = dynet::input(cg, &gold_output);

    Expression h = tanh(W*x + b);
    Expression y_pred = V*h + a;
    Expression loss = squared_distance(y_pred, y);

    float return_loss = as_scalar(cg.forward(loss));
    cg.backward(loss);
    trainer.update();
    return return_loss;
  }
  */
  

    // 读取参数的实现
    void read_parameters(const std::string& filename) {
        std::ifstream infile(filename);
        if (!infile) {
            std::cerr << "Unable to open file: " << filename << std::endl;
            exit(1);
        }

        std::unordered_map<std::string, std::vector<float>*> param_map = {
            {"/_0", &vLinear_Seasonal_W}, 
            {"/_1", &vLinear_Seasonal_b},
            {"/_2", &vLinear_Trend_W},
            {"/_3", &vLinear_Trend_b},
            {"/_4", &vOnline_layer_Seasonal_W},
            {"/_5", &vOnline_layer_Seasonal_b},
            {"/_6", &vOnline_layer_Trend_W},
            {"/_7", &vOnline_layer_Trend_b}
        };

        std::string line;
        std::vector<float>* current_vector = nullptr;

        while (getline(infile, line)) {
            std::istringstream iss(line);

            // 检查Parameter标记
            if (line.find("#Parameter#") != std::string::npos) {
                for (const auto& pair : param_map) {
                    if (line.find(pair.first) != std::string::npos) {
                        current_vector = pair.second;
                        break;
                    }
                }
                continue; // 跳过这行
            }

            // 如果当前正在读取某个参数，读取值并存储到对应的vector中
            if (current_vector) {
                float value;
                while (iss >> value) {
                    current_vector->push_back(value);
                }
            }
        }
    }    

  #if 0 
  vector<float> predict(vector<float>& input) {
    ComputationGraph cg;
    NewGraph(cg);

    //auto [input_season, input_trend] = series_decomp (input);
    auto series_decomp_result = series_decomp(input);
    vector<float>& input_season = std::get<0>(series_decomp_result);
    vector<float>& input_trend = std::get<1>(series_decomp_result);
    
    /*
    std::cout << "First 10 elements of input_season:" << std::endl;
    for (size_t i = 0; i < std::min(static_cast<size_t>(10), input_season.size()); ++i) {
        std::cout << input_season[i] << std::endl;
    }
    
    std::cout << "First 10 elements of input_trend:" << std::endl;
    for (size_t i = 0; i < std::min(static_cast<size_t>(10), input_trend.size()); ++i) {
        std::cout << input_trend[i] << std::endl;
    }
    */
    Expression season_dy = dynet::input(cg, {(unsigned int)input_season.size()}, &input_season);
    Expression trend_dy = dynet::input(cg, {(unsigned int)input_trend.size()}, &input_trend);

    //Expression seasonal_output = dynet::affine_transform({eLinear_Seasonal_b, eLinear_Seasonal_W, season_dy});
    Expression seasonal_output = eLinear_Seasonal_W * season_dy + eLinear_Seasonal_b;
    //Expression seasonal_output = eLinear_Seasonal_W * season_dy; //eLinear_Seasonal_b
    //Expression trend_output = dynet::affine_transform({eLinear_Trend_b, eLinear_Trend_W, trend_dy});
    Expression trend_output =  eLinear_Trend_W * trend_dy + eLinear_Trend_b;

    //Expression seasonal_predict = dynet::affine_transform({eOnline_layer_Seasonal_b, eOnline_layer_Seasonal_W, seasonal_output});
    //Expression trend_predict = dynet::affine_transform({eOnline_layer_Trend_b, eOnline_layer_Trend_W, trend_output});

    //Expression y_pred = seasonal_predict + trend_predict;
    Expression y_pred = seasonal_output + trend_output;
    //Tensor tLinear_Seasonal_W = pLinear_Seasonal_W.get_storage().values;
    
    //vector<float>seasonal_output = vLinear_Seasonal_W * input_season + vLinear_Seasonal_b;
    //vector<float>trend_output =  vLinear_Trend_W * trend_dy + vLinear_Trend_b  

    //vector<float>y_pred = seasonal_output + trend_output;

    return as_vector(cg.forward(y_pred));
    //return y_pred;    
  }
  
  
  bool isValidVector(const std::vector<dynet_real>& v) {
    if (v.empty()) {
        std::cerr << "Vector is empty!" << std::endl;
        return false;
    }

    for (size_t i = 0; i < v.size(); ++i) {
        if (std::isnan(v[i]) || std::isinf(v[i])) {
            std::cerr << "Vector contains invalid value at index " << i << ": " << v[i] << std::endl;
            return false;
        }
    }

    return true;
  }  
  #endif
  
  vector<float> predict_mulply(vector<float>& input) {
    //auto [input_season, input_trend] = series_decomp (input);
    auto series_decomp_result = series_decomp(input);
    vector<float>& input_season = std::get<0>(series_decomp_result);
    vector<float>& input_trend = std::get<1>(series_decomp_result);
    
    /* 
    if (!isValidVector(vLinear_Seasonal_W)) {
        std::cerr << "Vector is invalid!" << std::endl;
        SetParaValue();
    }
    std::cout << "vLinear_Seasonal_W size: " << vLinear_Seasonal_W.size() << std::endl;
    std::cout << "vLinear_Seasonal_b size: " << vLinear_Seasonal_b.size() << std::endl;
    */
    vector<float>seasonal_output = vLinear_Seasonal_b;
    vector<float>trend_output = vLinear_Trend_b;
    vector<float>y_pred(72, 0.0f);
    for (size_t i = 0; i < 72; ++i) 
    {
        float a = 0;
        float b = 0;
        for (size_t j = 0; j < 720; ++j) {
            a += vLinear_Seasonal_W[i+j*72]*input_season[j];
            b += vLinear_Trend_W[i+j*72]*input_trend[j];
        }
        seasonal_output[i] += a;
        trend_output[i] += b;
        y_pred[i] = seasonal_output[i]+trend_output[i];
    }
    
    return y_pred;    
  }
  
};

/*
void WriteToFile(string& filename, ParameterCollection& dynet_model) {
  TextFileSaver saver(filename);
  saver.save(dynet_model);
}

void ReadFromFile(string& filename, ParameterCollection& dynet_model) {
  TextFileLoader loader(filename);
  loader.populate(dynet_model);
}
*/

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

#ifdef _WIN32
    void init_semaphore(sem_t* sem, unsigned int value) {
        *sem = CreateSemaphore(NULL, value, LONG_MAX, NULL);
        if (*sem == NULL) {
            std::cerr << "CreateSemaphore error: " << GetLastError() << std::endl;
            exit(1);
        }
    }

    void wait_semaphore(sem_t* sem) {
        WaitForSingleObject(*sem, INFINITE);
    }

    void post_semaphore(sem_t* sem) {
        if (!ReleaseSemaphore(*sem, 1, NULL)) {
            std::cerr << "ReleaseSemaphore error: " << GetLastError() << std::endl;
            exit(1);
        }
    }

    void destroy_semaphore(sem_t* sem) {
        CloseHandle(*sem);
    }
#else
    void init_semaphore(sem_t* sem, unsigned int value) {
        if (sem_init(sem, 0, value) != 0) {
            perror("sem_init");
            exit(1);
        }
    }

    void wait_semaphore(sem_t* sem) {
        sem_wait(sem);
    }

    void post_semaphore(sem_t* sem) {
        sem_post(sem);
    }

    void destroy_semaphore(sem_t* sem) {
        sem_destroy(sem);
    }
#endif

sem_t gloabl_DLinear_semaphore;
int global_semaphore_Init = 0;

/*
std::tuple<std::vector<float>, std::vector<float>, std::vector<float>>
dlinear_mod_720_72(int modelid, int window, const std::vector<float>& data, int pred_length, int scale, const std::string& scaler) {
    assert(window == global_DLinear_HisLen && "param window is illegal");

    std::vector<float> data_in(data.end() - global_DLinear_HisLen, data.end());

    float sigma = stddev(data_in);
    std::cout << "modelid=" << modelid << "sigma=" << sigma << std::endl;
    std::vector<float> y_data = data_in;
    std::vector<float> yhat;

    std::vector<float> outputs;

    assert(modelid < global_DLinear_model_num && "Modelid is illegal");

    DLinear_mod_Model& DLinear_model = *global_DLinear_model_list[modelid];

    int output_length = pred_length;
    while (output_length > 0) {
        std::vector<float> input_data = y_data;

        if (scale == 0) {
            float means = mean(input_data);
            float stdev = stddev(input_data);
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

    std::vector<float> y_upper, y_lower;
    for (const float& val : yhat) {
        y_upper.push_back(val + 3 * sigma);
        y_lower.push_back(val - 3 * sigma);
    }

    return std::make_tuple(yhat, y_upper, y_lower);
}
*/

std::tuple<std::vector<float>, std::vector<float>, std::vector<float>>
dlinear_mod_720_72(int modelid, int window, const std::vector<float>& data, int pred_length, int scale, const std::string& scaler) {
    assert(window == global_DLinear_HisLen && "param window is illegal");

    std::vector<float> data_in;
    if (data.size() >= global_DLinear_HisLen) {
        data_in = std::vector<float>(data.end() - global_DLinear_HisLen, data.end());
    } else {
        std::cerr << "Error: Input data size is less than required history length." << std::endl;
        return std::make_tuple(std::vector<float>(), std::vector<float>(), std::vector<float>());
    }

    float sigma = stddev(data_in);
    float mean_value = stddev(data_in);
    if (sigma == 0) {
        std::cerr << "Error: Standard deviation is zero." << std::endl;
        std::vector<float> yRet(pred_length, mean_value); 
        return std::make_tuple(yRet, yRet, yRet);
    }
    //std::cout << "modelid=" << modelid << " sigma=" << sigma << " pred_length=" << pred_length<< std::endl;

    std::vector<float> y_data = data_in;
    std::vector<float> yhat;
    std::vector<float> outputs;

    assert(modelid < global_DLinear_model_num && "Modelid is illegal");

    DLinear_mod_Model& DLinear_model = *global_DLinear_model_list[modelid];

    int output_length = pred_length;
    while (output_length > 0) {
        std::vector<float> input_data = y_data;

        /*
        std::cout << "-----sizeof input_data =" << input_data.size() << " First 10 elements of input:" << std::endl;
        for (size_t i = 0; i < std::min(static_cast<size_t>(10), input_data.size()); ++i) {
            std::cout << input_data[i] << std::endl;
        } 
        */    

        if (scale == 0) {
            float means = mean(input_data);
            float stdev = stddev(input_data);
            if (stdev == 0) {
                std::cerr << "Error: Standard deviation is zero." << std::endl;
                std::vector<float> yRet(pred_length, means); 
                return std::make_tuple(yRet, yRet, yRet);
            }
            /*
            std::cout << "stdev =" << stdev << " means = " << means << std::endl;
            if (1) {
                for (size_t i = 0; i < input_data.size(); ++i) {
                    std::cout << input_data[i] << "  ";
                }
                std::cout << std::endl;
            }
            */
            for (auto& d : input_data) {
                d = (d - means) / stdev;
            }

            /*
            std::cout << "sizeof input_data =" << input_data.size() << " First 10 elements of input:" << std::endl;
            for (size_t i = 0; i < std::min(static_cast<size_t>(10), input_data.size()); ++i) {
                std::cout << input_data[i] << std::endl;
            } 
            */           
            //outputs = DLinear_model.predict(input_data);  
            outputs = DLinear_model.predict_mulply(input_data);

            /*   
            std::cout << "outputs =" << std::endl;
            for (size_t i = 0; i < outputs.size(); ++i) {
                std::cout << outputs[i] << "  ";
            }
            std::cout << std::endl;   
            */ 

            for (auto& d : outputs) {
                d = d * stdev + means;
            }
        } else {
            //outputs = DLinear_model.predict(input_data);
            outputs = DLinear_model.predict_mulply(input_data);
        }
         

        int min_length = std::min(output_length, static_cast<int>(outputs.size()));
        outputs.resize(min_length);
        yhat.insert(yhat.end(), outputs.begin(), outputs.end());
        output_length -= min_length;
        //std::cout << "output_length=" << output_length << " min_length=" << min_length << " y_data.size=" << y_data.size() << std::endl;
        y_data.insert(y_data.end(), outputs.begin(), outputs.end());
        if (y_data.size() > global_DLinear_HisLen) {
            y_data.erase(y_data.begin(), y_data.end() - global_DLinear_HisLen);
        }
        
        /*
        std::cout << "output_length=" << output_length << " min_length=" << min_length << " y_data.size=" << y_data.size() << std::endl;
        
        std::cout << " First 10 elements of y_data:" << std::endl;
        for (size_t i = 0; i < std::min(static_cast<size_t>(10), y_data.size()); ++i) {
            std::cout << y_data[i] << std::endl;
        } 
        */           
    }

    std::vector<float> y_upper, y_lower;
    for (const float& val : yhat) {
        y_upper.push_back(val + 3 * sigma);
        y_lower.push_back(val - 3 * sigma);
    }

    return std::make_tuple(yhat, y_upper, y_lower);
}


std::tuple<std::vector<float>, std::vector<float>, std::vector<float>>
LinSeer_TS_Gauss_CPP(const std::string& uuid, int window, const std::vector<float>& data, int pred_length, int scale, const std::string& modelmap) {
    int model_his_len = global_DLinear_HisLen;
    int model_pred_len = global_DLinear_PredLen;
    
    int seq_len = window;
    
    if (seq_len < model_his_len + model_pred_len) {
        return moving_average(window, data, pred_length);
    }
        
    if ( global_semaphore_Init == 0) {
        global_semaphore_Init = 1;
        init_semaphore(&gloabl_DLinear_semaphore, 1);
    }

    wait_semaphore(&gloabl_DLinear_semaphore);

    if (global_DLinear_Init == 0) {

        std::cout << "global_DLinear_Init=" << global_DLinear_Init << std::endl;
        //int init_argc = 0;
        //char** init_argv = nullptr;
        //dynet::initialize(init_argc, init_argv);
        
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

            //ParameterCollection m;
            global_DLinear_model_list[i-1] = new  DLinear_mod_Model( model_his_len, model_pred_len, 25);

            std::string filePath = path + "/checkpoint-c.model";
            //std::string filePath = path + "/checkpoint.model";
            //ReadFromFile(filePath, m);  // Reading from file
            //global_DLinear_model_list[i-1]->SetParaValue();
            global_DLinear_model_list[i-1]->read_parameters(filePath);
            global_DLinear_model_list[i-1]->PrintParamValues();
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
        
            std::vector<float> loss_list;
            std::vector<float> data_in(data.begin(), data.begin() + model_his_len);
            std::vector<float> groundtruth(data.begin() + model_his_len, data.begin() + model_his_len + model_pred_len);
            for (int i = 0; i < global_DLinear_model_num; ++i) {
                auto result = dlinear_mod_720_72(i, model_his_len, data_in, model_pred_len, scale, "Standard");
                std::vector<float> yhat = std::get<0>(result);
                float loss = MSE(yhat, groundtruth);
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
            std::vector<float> loss_list;
            std::vector<float> data_in(data.begin(), data.begin() + model_his_len);
            std::vector<float> groundtruth(data.begin() + model_his_len, data.begin() + model_his_len + model_pred_len);
            for (int i = 0; i < global_DLinear_model_num; ++i) {
                auto result = dlinear_mod_720_72(i, model_his_len, data_in, model_pred_len, scale, "Standard");
                std::vector<float> yhat = std::get<0>(result);
                float loss = MSE(yhat, groundtruth);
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

    post_semaphore(&gloabl_DLinear_semaphore);

    assert(modelid < global_DLinear_model_num && "Modelid is illegal");

    std::vector<float> data_in(data.end() - model_his_len, data.end());
    //std::cout << "uuid =  " << uuid << uuid << std::endl;  
    auto result = dlinear_mod_720_72(modelid, model_his_len, data_in, pred_length, scale, "Standard");
   
    return result;
}

int global_DLinear_OnlineTraining_state = LINSEER_ONLINETRAINING_DISABLE;


extern "C" DLL_EXPORT void cleanupModels() {
    for (int i = 0; i < MAX_DLinear_model_num; ++i) {
        if (global_DLinear_model_list[i]) {
            delete global_DLinear_model_list[i];
            global_DLinear_model_list[i] = nullptr;
        }
    }
}


extern "C" DLL_EXPORT LinSeer_Result_S LinSeer_TS_Gauss_C(const char* szUUID, int iWindow, const dynet_real* dyData, int iPred_length, int iScale, const char* szModelmap)
{
    // Create the result struct
    LinSeer_Result_S  stResult;
    memset(&stResult, 0, sizeof(LinSeer_Result_S));
    
    //Parameters check
    if (szUUID == NULL ) {
        printf("Parameter szUUID is NULL.\n");
        return stResult;    
    }
        
    if ((unsigned)iWindow > 10000 || iWindow <= 0 ) {
        printf("Parameter iWindow=%d is illegal.\n", iWindow);
        return stResult;    
    }
    
    if ((unsigned)iPred_length > 5000 || iPred_length <= 0 ) {
        printf("Parameter iPred_length=%d is illegal.\n", iPred_length);
        return stResult;    
    }
    
    if (dyData == NULL ) {
        printf("Parameter dyData is NULL.\n");
        return stResult;    
    }
    
    if (iScale != 0 && iScale != 1) {
        printf("Parameter iScale=%d is illegal.\n", iScale);
        return stResult;    
    }    
    
    if (szModelmap == NULL ) {
        printf("Parameter szModelmap is NULL.\n");
        return stResult;    
    }
    
    if (strcmp(szModelmap, "Trial") != 0 && strcmp(szModelmap, "Adapt") != 0) {
        printf("Parameter szModelmap=%s is illegal.\n", szModelmap);
        return stResult;    
    }        
    
    std::vector<float> c_data(dyData, dyData + iWindow);
    auto result = LinSeer_TS_Gauss_CPP(szUUID, iWindow, c_data, iPred_length, iScale, szModelmap);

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


extern "C" DLL_EXPORT int LinSeer_OnlineTrainingState_Set(LINSEER_ONLINETRAINING_STATE_ENUM eOnlineState) {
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


extern "C" DLL_EXPORT void free_LinSeerResult(LinSeer_Result_S stResult) {
    if (stResult.arr_yhat.data) {
        free(stResult.arr_yhat.data);
    }
    if (stResult.arr_y_upper.data) {
        free(stResult.arr_y_upper.data);
    }
    if (stResult.arr_y_lower.data) {
        free(stResult.arr_y_lower.data);
    }
}

extern "C" DLL_EXPORT dynet_real* LinSeer_AllocateMemory(int size) {
    return (dynet_real*)malloc(size * sizeof(dynet_real));
}

extern "C" DLL_EXPORT void LinSeer_FreeMemory(dynet_real * pData) {
    if (pData != NULL )
    {
        free(pData);
    }
    return;
}

extern "C" DLL_EXPORT void PrintParamValues_C(int modelid) {

    DLinear_mod_Model& DLinear_model = *global_DLinear_model_list[modelid];
    
    DLinear_model.PrintParamValues();
    
    return;
}
