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
#include <sys/types.h>
#include <sys/stat.h>
#include <dirent.h>
#include <limits.h> // for PATH_MAX
#include <fstream>
#include <sstream>
#include <string>
#include <cstring>
#include <unordered_map>
#include <chrono>
//#include "dynet/training.h"
//#include "dynet/expr.h"
//#include "dynet/io.h"
#include "LinSeer_TS_Gauss.h"


using namespace std;
//using namespace dynet;

// �����ֵ�������
float MAE(const std::vector<float>& pred, const std::vector<float>& true_vals) {
    assert(pred.size() == true_vals.size());
    float sum = 0.0;
    for (size_t i = 0; i < pred.size(); ++i) {
        sum += std::abs(pred[i] - true_vals[i]);
    }
    return sum / pred.size();
}

// ����������
float MSE(const std::vector<float>& pred, const std::vector<float>& true_vals) {
    assert(pred.size() == true_vals.size());
    float sum = 0.0;
    for (size_t i = 0; i < pred.size(); ++i) {
        sum += std::pow(pred[i] - true_vals[i], 2);
    }
    return sum / pred.size();
}

float MAPE(const std::vector<float>& pred, const std::vector<float>& true_values) {
    float epsilon = std::numeric_limits<float>::epsilon();
    float mape = 0;
    for (size_t i = 0; i < pred.size(); ++i) {
        float true_value = true_values[i] == 0 ? epsilon : true_values[i];
        mape += std::abs((pred[i] - true_value) / true_value);
    }
    return (mape / pred.size()) * 100;
}

float WAPE(const std::vector<float>& pred, const std::vector<float>& true_values) {
    float sum_abs_diff = 0;
    float sum_true_abs = 0;
    for (size_t i = 0; i < pred.size(); ++i) {
        sum_abs_diff += std::abs(pred[i] - true_values[i]);
        sum_true_abs += std::abs(true_values[i]);
    }
    return (sum_abs_diff / sum_true_abs) * 100;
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

bool detectOutliers(const std::vector<float>& data, size_t batch_size = 48) {
    #if 1
    for (size_t j = batch_size; j < data.size(); ++j) {
        std::vector<float> batch(data.begin() + j - batch_size, data.begin() + j);
        
        float sum = std::accumulate(batch.begin(), batch.end(), 0.0f);
        float mean = sum / batch_size;
        
        float sq_sum = std::inner_product(batch.begin(), batch.end(), batch.begin(), 0.0f);
        float stddev = std::sqrt(sq_sum / batch_size - mean * mean);
        
        float lower_bound = mean - 9 * stddev;
        float upper_bound = mean + 9 * stddev;
        
        float cur_data = data[j];
        
        // dectect Outliers
        if (cur_data < lower_bound || cur_data > upper_bound) {
            return true;
        }
    }
    #endif

    return false;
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
        throw std::runtime_error("�޷���ȡ��ִ���ļ�·��");
    }
    buffer[len] = '\0'; // Null-terminate the string
    std::string path(buffer);
    size_t pos = path.find_last_of('\\');  // Windows·��ʹ�÷�б��
    if (pos != std::string::npos) {
        return path.substr(0, pos);
    } else {
        throw std::runtime_error("�޷��ҵ�Ŀ¼�ָ���");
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
            throw std::runtime_error("�޷��ҵ�Ŀ¼�ָ���");
        }
    } else {
        throw std::runtime_error("�޷���ȡ��ִ���ļ�·��");
    }
#endif
}

int global_DLinear_OnlineTraining_Num = 100;


// This is a sample class which implements the DLinear_mod model 
class DLinear_mod_Model {
private:
  // �����ƶ�ƽ��
  vector<float> moving_average( vector<float>& x, int kernel_size, int stride) {
      int pad_length = (kernel_size - 1) / 2;
      vector<float> x_padded(x.begin(), x.end());
      vector<float> averages;

      // �������
      for (int i = 0; i < pad_length; ++i) {
          x_padded.insert(x_padded.begin(), x[0]);
          x_padded.push_back(x.back());
      }

      // �����ƶ�ƽ��
      for (int i = 0; i <= static_cast<int>(x_padded.size()) - kernel_size; i += stride) {
          float sum = 0.0;
          for (int j = i; j < i + kernel_size; ++j) {
              sum += x_padded[j];
          }
          averages.push_back(sum / kernel_size);
      }

      return averages;
  }

  // ִ��ʱ�����зֽ�
  pair<vector<float>, vector<float>> series_decomp(vector<float>& x, int kernel_size = 25, int stride = 1) {
      auto moving_mean = moving_average(x, kernel_size, stride);

      // ����ƶ�ƽ����ƥ��ԭʼ���ݵĳ���
      int pad_width = (x.size() - moving_mean.size()) / 2;
      vector<float> moving_mean_padded;
      moving_mean_padded.reserve(x.size());
      std::fill_n(std::back_inserter(moving_mean_padded), pad_width, moving_mean[0]);
      std::copy(moving_mean.begin(), moving_mean.end(), std::back_inserter(moving_mean_padded));
      std::fill_n(std::back_inserter(moving_mean_padded), pad_width, moving_mean.back());

      // ����в�
      vector<float> res;
      res.reserve(x.size());
      for (size_t i = 0; i < x.size(); ++i) {
          res.push_back(x[i] - moving_mean_padded[i]);
      }

      return {res, moving_mean_padded};
  }

  std::chrono::steady_clock::time_point last_time;

public:
  unsigned seq_len,pred_len,kernel_size, batchsize;
  float tr_rate;
  int tr_num;
  bool tr_enable;

  //Expression eLinear_Seasonal_W, eLinear_Seasonal_b, eLinear_Trend_W, eLinear_Trend_b, eOnline_layer_Seasonal_W, eOnline_layer_Seasonal_b, eOnline_layer_Trend_W, eOnline_layer_Trend_b;
  //Parameter pLinear_Seasonal_W, pLinear_Seasonal_b, pLinear_Trend_W, pLinear_Trend_b, pOnline_layer_Seasonal_W, pOnline_layer_Seasonal_b, pOnline_layer_Trend_W, pOnline_layer_Trend_b;
  vector<float> vLinear_Seasonal_W, vLinear_Seasonal_b, vLinear_Trend_W, vLinear_Trend_b;
  vector<float> vOnline_layer_Seasonal_W, vOnline_layer_Seasonal_b, vOnline_layer_Trend_W, vOnline_layer_Trend_b;
  vector<float> vOnline_layer_Seasonal_W_Tr, vOnline_layer_Seasonal_b_Tr, vOnline_layer_Trend_W_Tr, vOnline_layer_Trend_b_Tr;
  vector<float> vOnline_layer_Seasonal_W_Tmp, vOnline_layer_Seasonal_b_Tmp, vOnline_layer_Trend_W_Tmp, vOnline_layer_Trend_b_Tmp;

  std::vector<std::vector<float>> sample_X;
  std::vector<std::vector<float>> sample_y;
  std::vector<float> loss_mape_batch;
  unsigned sample_curindex;
  unsigned onlineTrainCnt;
  unsigned sample_period;


  // It is important to have a null default constructor for the class, as
  // we would first need to read the class object from the file, followed by
  // the dynet model which has saved parameters.
  DLinear_mod_Model() {}

  DLinear_mod_Model( unsigned seq_len_init=720, unsigned pred_len_init=72, unsigned kernel_size_init=25, unsigned batchsize_init=64 ): seq_len(seq_len_init), pred_len(pred_len_init), kernel_size(kernel_size_init), 
          batchsize(batchsize_init), sample_curindex(0), onlineTrainCnt(0), sample_period(1), tr_rate(1.0), tr_num(0), tr_enable(false),
          sample_X(batchsize_init, std::vector<float>(seq_len_init, 0.0f)), 
          sample_y(batchsize_init, std::vector<float>(pred_len_init, 0.0f)),
          loss_mape_batch(batchsize_init, 0.0f) {
      last_time = std::chrono::steady_clock::now();
  }
 
    /*
    bool isElapsedOverSamplePeriod() {
        auto current_time = std::chrono::steady_clock::now();
        auto elapsed_time = std::chrono::duration_cast<std::chrono::seconds>(current_time - last_time).count();
        return elapsed_time >= sample_period;
    }
    */
    
    bool isElapsedOverSamplePeriod() {
        auto current_time = std::chrono::steady_clock::now();
        auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(current_time - last_time).count();
        //return elapsed_time >= sample_period*1000;
        return elapsed_time >= 0.05*1000;
    }

    void updateLastTime() {
        last_time = std::chrono::steady_clock::now();
    }

    void adjustSamplePeriod(std::vector<float>& loss_mape_batch) {
        return;
        int batch_size = loss_mape_batch.size();
        int count_le_002 = std::count_if(loss_mape_batch.begin(), loss_mape_batch.end(), [](float val) {
            return val <= 0.02;
        });
        int count_ge_003 = std::count_if(loss_mape_batch.begin(), loss_mape_batch.end(), [](float val) {
            return val >= 0.03;
        });
        int count_ge_005 = std::count_if(loss_mape_batch.begin(), loss_mape_batch.end(), [](float val) {
            return val >= 0.05;
        });

        // Check conditions
        if (static_cast<float>(count_le_002) / batch_size > 0.8) {
            sample_period = std::min(sample_period + 5, static_cast<unsigned int>(600));
        } else if (static_cast<float>(count_ge_003) / batch_size > 0.7) {
            sample_period = std::max(sample_period - 5, static_cast<unsigned int>(5));
        }

        // This condition has priority and should be checked separately
        if (static_cast<float>(count_ge_005) / batch_size > 0.7) {
            sample_period = std::max(sample_period - 5, static_cast<unsigned int>(5));
            sample_period = std::min(sample_period, static_cast<unsigned int>(30));
        }
    }

    unsigned getCurrentIndex() const {
        return sample_curindex;
    }

    // Function to evaluate how many times predict_tr is better than predict
    int evaluatePredictions(std::vector<std::vector<float>>& sample_X,
                            std::vector<std::vector<float>>& sample_y) {
        int better_count = 0;

        for (size_t i = 0; i < sample_X.size(); ++i) {
            // Calculate predictions
            std::vector<float> pred = predict(sample_X[i]);
            std::vector<float> pred_tr = predict_tr(sample_X[i]);

            // Calculate MSE for each prediction
            double mse_pred = MSE(pred, sample_y[i]);
            double mse_pred_tr = MSE(pred_tr, sample_y[i]);

            // Compare the MSEs
            if (mse_pred_tr < mse_pred) {
                ++better_count;
            }
        }

        return better_count;
    }


    void assignToSample(const std::vector<float>& data, float loss_mape, int modelid_tr) {
        //cout << "assignToSample, loss_mape =" << loss_mape << endl;
        if (sample_curindex >= batchsize) {
            std::cerr << "No more space to assign data." << std::endl;
            return;
        }

        if (data.size() != seq_len + pred_len) {
            std::cerr << "Data length must be " << seq_len + pred_len << std::endl;
            return;
        }

        if (sample_curindex >= batchsize) {
            std::cerr << "No more space to assign data." << std::endl;
            return;
        }

        std::copy(data.begin(), data.begin() + seq_len, sample_X[sample_curindex].begin());
        std::copy(data.begin() + seq_len, data.end(), sample_y[sample_curindex].begin());
        loss_mape_batch[sample_curindex] = loss_mape;
        sample_curindex++;

        if (sample_curindex >= batchsize) { 
            if ( train(sample_X, sample_y, 1, 0.01) ) {
                
                int better_cnt = evaluatePredictions(sample_X,sample_y);
                cout << "Do a train, modelid_tr=" << modelid_tr << ", onlineCnt=" << onlineTrainCnt << ", better_cnt = " << better_cnt << endl;   
                if (better_cnt > 16) {
                    vOnline_layer_Seasonal_W_Tmp = vOnline_layer_Seasonal_W_Tr;
                    vOnline_layer_Seasonal_b_Tmp = vOnline_layer_Seasonal_b_Tr;
                    vOnline_layer_Trend_W_Tmp = vOnline_layer_Trend_W_Tr;
                    vOnline_layer_Trend_b_Tmp = vOnline_layer_Trend_b_Tr;
                }
                else {
                    vOnline_layer_Seasonal_W_Tr = vOnline_layer_Seasonal_W_Tmp;
                    vOnline_layer_Seasonal_b_Tr = vOnline_layer_Seasonal_b_Tmp;
                    vOnline_layer_Trend_W_Tr = vOnline_layer_Trend_W_Tmp;
                    vOnline_layer_Trend_b_Tr = vOnline_layer_Trend_b_Tmp;            
                }
            
                onlineTrainCnt++;
                /*
                if (onlineTrainCnt==50) {
                    int better_cnt = evaluatePredictions(sample_X,sample_y);
                    if (better_cnt > 16 ) {
                        vOnline_layer_Seasonal_W = vOnline_layer_Seasonal_W_Tr;
                        vOnline_layer_Seasonal_b = vOnline_layer_Seasonal_b_Tr;
                        vOnline_layer_Trend_W = vOnline_layer_Trend_W_Tr;
                        vOnline_layer_Trend_b = vOnline_layer_Trend_b_Tr;
                    }
                
                    cout << "onlineTrainCnt==50, better_cnt = " << better_cnt << endl; 
                
                    adjustSamplePeriod(loss_mape_batch);
                    onlineTrainCnt = 0;
               }
               */
            }
            else {
                vOnline_layer_Seasonal_W_Tr = vOnline_layer_Seasonal_W_Tmp;
                vOnline_layer_Seasonal_b_Tr = vOnline_layer_Seasonal_b_Tmp;
                vOnline_layer_Trend_W_Tr = vOnline_layer_Trend_W_Tmp;
                vOnline_layer_Trend_b_Tr = vOnline_layer_Trend_b_Tmp;  
            }
            
            sample_curindex = 0;
        }
    }
    
    void forceUpdateOnlineLayer() {
        vOnline_layer_Seasonal_W = vOnline_layer_Seasonal_W_Tr;
        vOnline_layer_Seasonal_b = vOnline_layer_Seasonal_b_Tr;
        vOnline_layer_Trend_W = vOnline_layer_Trend_W_Tr;
        vOnline_layer_Trend_b = vOnline_layer_Trend_b_Tr;
    }    

    // load parameters from checkpoint file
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

            // ���Parameter���
            if (line.find("#Parameter#") != std::string::npos) {
                for (const auto& pair : param_map) {
                    if (line.find(pair.first) != std::string::npos) {
                        current_vector = pair.second;
                        break;
                    }
                }
                continue; // ��������
            }

            // �����ǰ���ڶ�ȡĳ����������ȡֵ���洢����Ӧ��vector��
            if (current_vector) {
                float value;
                while (iss >> value) {
                    current_vector->push_back(value);
                }
            }
        }

        vOnline_layer_Seasonal_W_Tr = vOnline_layer_Seasonal_W;
        vOnline_layer_Seasonal_b_Tr = vOnline_layer_Seasonal_b;
        vOnline_layer_Trend_W_Tr = vOnline_layer_Trend_W;
        vOnline_layer_Trend_b_Tr = vOnline_layer_Trend_b;
        
        vOnline_layer_Seasonal_W_Tmp = vOnline_layer_Seasonal_W;
        vOnline_layer_Seasonal_b_Tmp = vOnline_layer_Seasonal_b;
        vOnline_layer_Trend_W_Tmp = vOnline_layer_Trend_W;
        vOnline_layer_Trend_b_Tmp = vOnline_layer_Trend_b;
    }    


    void PrintParamValues() {
        std::cout << "Size of vLinear_Seasonal_W: " << vLinear_Seasonal_W.size() << std::endl;
        std::cout << "Size of vLinear_Seasonal_b: " << vLinear_Seasonal_b.size() << std::endl;
        std::cout << "Size of vLinear_Trend_W: " << vLinear_Trend_W.size() << std::endl;
        std::cout << "Size of vLinear_Trend_b: " << vLinear_Trend_b.size() << std::endl;
        std::cout << "Size of vOnline_layer_Seasonal_W: " << vOnline_layer_Seasonal_W.size() << std::endl;
        std::cout << "Size of vOnline_layer_Seasonal_b: " << vOnline_layer_Seasonal_b.size() << std::endl;
        std::cout << "Size of vOnline_layer_Trend_W: " << vOnline_layer_Trend_W.size() << std::endl;
        std::cout << "Size of vOnline_layer_Trend_b: " << vOnline_layer_Trend_b.size() << std::endl;
    }


  #if 0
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
  #endif

  vector<float> predict(vector<float>& input) {
    auto series_decomp_result = series_decomp(input);
    vector<float>& input_season = std::get<0>(series_decomp_result);
    vector<float>& input_trend = std::get<1>(series_decomp_result);
    
    vector<float>seasonal_output = vLinear_Seasonal_b;
    vector<float>trend_output = vLinear_Trend_b;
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
    }
	
	  vector<float>online_seasonal_output = vOnline_layer_Seasonal_b;
    vector<float>online_trend_output = vOnline_layer_Trend_b;
    vector<float>y_pred(72, 0.0f);
    for (size_t i = 0; i < 72; ++i) 
    {
        float a = 0;
        float b = 0;
        for (size_t j = 0; j < 72; ++j) {
            a += vOnline_layer_Seasonal_W[i+j*72]*seasonal_output[j];
            b += vOnline_layer_Trend_W[i+j*72]*trend_output[j];
        }
        online_seasonal_output[i] += a;
        online_trend_output[i] += b;
        y_pred[i] = online_seasonal_output[i]+online_trend_output[i];
    }	
    
    return y_pred;    
  }
  
  vector<float> predict_tr(vector<float>& input) {
    auto series_decomp_result = series_decomp(input);
    vector<float>& input_season = std::get<0>(series_decomp_result);
    vector<float>& input_trend = std::get<1>(series_decomp_result);
    
    vector<float>seasonal_output = vLinear_Seasonal_b;
    vector<float>trend_output = vLinear_Trend_b;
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
    }
	
	  vector<float>online_seasonal_output_tr = vOnline_layer_Seasonal_b_Tr;
    vector<float>online_trend_output_tr = vOnline_layer_Trend_b_Tr;
	  vector<float>y_pred(72, 0.0f);
    for (size_t i = 0; i < 72; ++i) 
    {
        float a = 0;
        float b = 0;
        for (size_t j = 0; j < 72; ++j) {
            a += vOnline_layer_Seasonal_W_Tr[i+j*72]*seasonal_output[j];
            b += vOnline_layer_Trend_W_Tr[i+j*72]*trend_output[j];
        }
        online_seasonal_output_tr[i] += a;
        online_trend_output_tr[i] += b;
        y_pred[i] = online_seasonal_output_tr[i]+online_trend_output_tr[i];
    }	
    
    return y_pred;    
  }


    bool train(vector<vector<float>>& X, vector<vector<float>>& y, int epochs = 100, float lr = 0.0001) {
        tr_num++;
        
        if ( tr_num % 10 == 0 ) {
            tr_rate = tr_rate * 0.95;            
        }
        
        lr = lr * tr_rate;

        if (tr_num == global_DLinear_OnlineTraining_Num ) {
            tr_enable = false;
        }       
        
        for (int epoch = 0; epoch < epochs; ++epoch) {
            float total_loss = 0.0;

            for (size_t k = 0; k < X.size(); ++k) {
                vector<float> prediction = predict_tr(X[k]);

                vector<float> error(72, 0.0f);
                vector<float> error_square(pred_len, 0.0f);
                for (size_t i = 0; i < 72; ++i) {
                    float diff = prediction[i] - y[k][i];
                    error[i] = diff; // MSE 
                    error_square[i]=diff * diff;
                }
                
                for (size_t i = 0; i < 72; ++i) {
                    for (size_t j = 0; j < 72; ++j) {
                        vOnline_layer_Seasonal_W_Tr[i + j * 72] -= lr * 2 * error[i] * prediction[j] / 72;
                        vOnline_layer_Trend_W_Tr[i + j * 72] -= lr * 2 * error[i] * prediction[j] / 72;
                    }
                    vOnline_layer_Seasonal_b_Tr[i] -= lr * 2 * error[i] / 72;
                    vOnline_layer_Trend_b_Tr[i] -= lr * 2 * error[i] / 72;
                }
                
                float sample_loss = 0.0;
                for (float e : error_square) {
                    sample_loss += e;
                }
                total_loss += sample_loss / 72;  
            }

            cout << "Epoch " << epoch + 1 << ", Loss: " << total_loss / X.size() << ", LR = "  << lr << ", BatchSize = "  << X.size() << endl;
            if (std::isnan(total_loss) || std::isinf(total_loss)) {
                cout << "Invalid value detected, abandon this train, total_loss = " << total_loss << ", X.size() = "  << X.size() << endl;
                return false;
            }   
        }
        
        return true;
    }


/*   
bool train(vector<vector<float>>& X, vector<vector<float>>& y, int epochs = 100, float lr = 0.0001, float beta1 = 0.9, float beta2 = 0.999, float weight_decay = 0.01, float epsilon = 1e-8) {
    size_t num_params = 72 * 72;

    vector<float> m_W_S(num_params, 0.0), v_W_S(num_params, 0.0);
    vector<float> m_W_T(num_params, 0.0), v_W_T(num_params, 0.0);
    vector<float> m_b_S(vOnline_layer_Seasonal_b_Tr.size(), 0.0), v_b_S(vOnline_layer_Seasonal_b_Tr.size(), 0.0);
    vector<float> m_b_T(vOnline_layer_Trend_b_Tr.size(), 0.0), v_b_T(vOnline_layer_Trend_b_Tr.size(), 0.0);

    for (int epoch = 0; epoch < epochs; ++epoch) {
        float total_loss = 0.0;

        for (size_t k = 0; k < X.size(); ++k) {
            vector<float> prediction = predict_tr(X[k]);

            vector<float> error(72, 0.0f);
            vector<float> error_square(72, 0.0f);
            for (size_t i = 0; i < 72; ++i) {
                float diff = prediction[i] - y[k][i];
                error[i] = diff;
                error_square[i] = diff * diff;
            }
            
            for (size_t i = 0; i < 72; ++i) {
                for (size_t j = 0; j < 72; ++j) {
                    size_t idx = i * 72 + j;

                    // Update seasonal weights
                    m_W_S[idx] = beta1 * m_W_S[idx] + (1 - beta1) * (2 * error[i] * prediction[j] / 72);
                    v_W_S[idx] = beta2 * v_W_S[idx] + (1 - beta2) * pow(2 * error[i] * prediction[j] / 72, 2);
                    float corrected_m_W_S = m_W_S[idx] / (1 - pow(beta1, epoch + 1));
                    float corrected_v_W_S = v_W_S[idx] / (1 - pow(beta2, epoch + 1));
                    vOnline_layer_Seasonal_W_Tr[idx] -= lr * corrected_m_W_S / (sqrt(corrected_v_W_S) + epsilon);
                    vOnline_layer_Seasonal_W_Tr[idx] *= (1 - lr * weight_decay);

                    // Update trend weights
                    m_W_T[idx] = beta1 * m_W_T[idx] + (1 - beta1) * (2 * error[i] * prediction[j] / 72);
                    v_W_T[idx] = beta2 * v_W_T[idx] + (1 - beta2) * pow(2 * error[i] * prediction[j] / 72, 2);
                    float corrected_m_W_T = m_W_T[idx] / (1 - pow(beta1, epoch + 1));
                    float corrected_v_W_T = v_W_T[idx] / (1 - pow(beta2, epoch + 1));
                    vOnline_layer_Trend_W_Tr[idx] -= lr * corrected_m_W_T / (sqrt(corrected_v_W_T) + epsilon);
                    vOnline_layer_Trend_W_Tr[idx] *= (1 - lr * weight_decay);
                }

                // Update seasonal biases
                m_b_S[i] = beta1 * m_b_S[i] + (1 - beta1) * (2 * error[i] / 72);
                v_b_S[i] = beta2 * v_b_S[i] + (1 - beta2) * pow(2 * error[i] / 72, 2);
                float corrected_m_b_S = m_b_S[i] / (1 - pow(beta1, epoch + 1));
                float corrected_v_b_S = v_b_S[i] / (1 - pow(beta2, epoch + 1));
                vOnline_layer_Seasonal_b_Tr[i] -= lr * corrected_m_b_S / (sqrt(corrected_v_b_S) + epsilon);
                vOnline_layer_Seasonal_b_Tr[i] *= (1 - lr * weight_decay);

                // Update trend biases
                m_b_T[i] = beta1 * m_b_T[i] + (1 - beta1) * (2 * error[i] / 72);
                v_b_T[i] = beta2 * v_b_T[i] + (1 - beta2) * pow(2 * error[i] / 72, 2);
                float corrected_m_b_T = m_b_T[i] / (1 - pow(beta1, epoch + 1));
                float corrected_v_b_T = v_b_T[i] / (1 - pow(beta2, epoch + 1));
                vOnline_layer_Trend_b_Tr[i] -= lr * corrected_m_b_T / (sqrt(corrected_v_b_T) + epsilon);
                vOnline_layer_Trend_b_Tr[i] *= (1 - lr * weight_decay);
            }
            
            float sample_loss = 0.0;
            for (float e : error_square) {
                sample_loss += e;
            }
            total_loss += sample_loss / 72;  
        }

        cout << "Epoch " << epoch + 1 << ", Loss: " << total_loss / X.size() << endl;
        if (isnan(total_loss) || isinf(total_loss)) {
            cout << "Invalid value detected, abandon this training, total_loss = " << total_loss << ", number of samples = "  << X.size() << endl;
            return false;
        }   
    }
    
    return true;
}
*/

/*
    void train(vector<vector<float>>& X, vector<vector<float>>& y, int epochs = 1, float lr = 0.001, int batch_size = 32) {
        size_t num_samples = X.size();
        
        for (int epoch = 0; epoch < epochs; ++epoch) {
            float total_loss = 0.0f;

            for (size_t batch_start = 0; batch_start < num_samples; batch_start += batch_size) {
                size_t batch_end = min(batch_start + batch_size, num_samples);

                vector<float> grad_Online_Seasonal_W(pred_len * pred_len, 0.0f);
                vector<float> grad_Online_Seasonal_b(pred_len, 0.0f);
                vector<float> grad_Online_Trend_W(pred_len * pred_len, 0.0f);
                vector<float> grad_Online_Trend_b(pred_len, 0.0f);
                
                for (size_t k = batch_start; k < batch_end; ++k) {
                    vector<float> prediction = predict_tr(X[k]);

                    vector<float> error(pred_len, 0.0f);
                    for (size_t i = 0; i < pred_len; ++i) {
                        float diff = prediction[i] - y[k][i];
                        error[i] = diff * diff;
                    }

                    for (size_t i = 0; i < pred_len; ++i) {
                        for (size_t j = 0; j < pred_len; ++j) {
                            float online_gradient = 2 * error[i] * prediction[j] / pred_len;
                            grad_Online_Seasonal_W[i + j * 72] += online_gradient;
                            grad_Online_Trend_W[i + j * 72] += online_gradient;
                        }
                        grad_Online_Seasonal_b[i] += 2 * error[i] / pred_len;
                        grad_Online_Trend_b[i] += 2 * error[i] / pred_len;
                    }

                }

                for (size_t i = 0; i < grad_Online_Seasonal_W.size(); ++i) {
                    vOnline_layer_Seasonal_W_Tr[i] -= lr * grad_Online_Seasonal_W[i] / (batch_end - batch_start);
                    vOnline_layer_Trend_W_Tr[i] -= lr * grad_Online_Trend_W[i] / (batch_end - batch_start);
                }
                for (size_t i = 0; i < grad_Online_Seasonal_b.size(); ++i) {
                    vOnline_layer_Seasonal_b_Tr[i] -= lr * grad_Online_Seasonal_b[i] / (batch_end - batch_start);
                    vOnline_layer_Trend_b_Tr[i] -= lr * grad_Online_Trend_b[i] / (batch_end - batch_start);
                }

                float batch_loss = 0.0f; 
                for (float e : error) {
                    batch_loss += e;
                }
                total_loss += batch_loss / 72;
            }

            cout << "Epoch " << epoch + 1 << ", Loss: " << total_loss / (num_samples / batch_size) << endl;
        }
    }


    
    void train(vector<vector<float>>& X, vector<vector<float>>& y, int epochs = 1, float lr = 0.01 ) {
        size_t num_samples = X.size();      
        int batch_size = 32;  
        
        for (int epoch = 0; epoch < epochs; ++epoch) {
            float total_loss = 0.0f;

            for (size_t batch_start = 0; batch_start < num_samples; batch_start += batch_size) {
                size_t batch_end = min(batch_start + batch_size, num_samples);

                vector<float> grad_Online_Seasonal_W(pred_len * pred_len, 0.0f);
                vector<float> grad_Online_Seasonal_b(pred_len, 0.0f);
                vector<float> grad_Online_Trend_W(pred_len * pred_len, 0.0f);
                vector<float> grad_Online_Trend_b(pred_len, 0.0f);

                float batch_loss = 0.0f;

                for (size_t k = batch_start; k < batch_end; ++k) {
                    vector<float> prediction = predict_tr(X[k]);

                    vector<float> error(pred_len, 0.0f);
                    vector<float> error_square(pred_len, 0.0f);
                    for (size_t i = 0; i < pred_len; ++i) {
                        float diff = prediction[i] - y[k][i];
                        error_square[i] = diff * diff;
                        error[i] = diff;
                    }

                    for (size_t i = 0; i < pred_len; ++i) {
                        for (size_t j = 0; j < pred_len; ++j) {
                            float online_gradient = 2 * error[i] * prediction[j] / pred_len;
                            grad_Online_Seasonal_W[i + j * pred_len] += online_gradient;
                            grad_Online_Trend_W[i + j * pred_len] += online_gradient;
                        }
                        grad_Online_Seasonal_b[i] += 2 * error[i] / pred_len;
                        grad_Online_Trend_b[i] += 2 * error[i] / pred_len;
                    }

                    for (float e : error_square) {
                        batch_loss += e;
                    }
                }

                for (size_t i = 0; i < grad_Online_Seasonal_W.size(); ++i) {
                    vOnline_layer_Seasonal_W_Tr[i] -= lr * grad_Online_Seasonal_W[i] / (batch_end - batch_start);
                    vOnline_layer_Trend_W_Tr[i] -= lr * grad_Online_Trend_W[i] / (batch_end - batch_start);
                }
                for (size_t i = 0; i < grad_Online_Seasonal_b.size(); ++i) {
                    vOnline_layer_Seasonal_b_Tr[i] -= lr * grad_Online_Seasonal_b[i] / (batch_end - batch_start);
                    vOnline_layer_Trend_b_Tr[i] -= lr * grad_Online_Trend_b[i] / (batch_end - batch_start);
                }

                total_loss += batch_loss / (batch_end - batch_start);
            }

            cout << "Epoch " << epoch + 1 << ", Loss: " << total_loss / (num_samples / batch_size) << endl;
        }
    }
*/

};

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

int global_DLinear_OnlineTraining_state = LINSEER_ONLINETRAINING_DISABLE;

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
        //std::cerr << "Error: Standard deviation is zero." << std::endl;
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
            outputs = DLinear_model.predict(input_data);  
            //outputs = DLinear_model.predict_mulply(input_data);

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
            outputs = DLinear_model.predict(input_data);
            //outputs = DLinear_model.predict_mulply(input_data);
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

bool file_exists(const std::string& path) {
    struct stat buffer;
    return (stat(path.c_str(), &buffer) == 0);
}

bool is_directory(const std::string& path) {
    struct stat info;
    if (stat(path.c_str(), &info) != 0)
        return false;
    return (info.st_mode & S_IFDIR) != 0;
}

int count_subdirectories(const std::string& path) {
    int subdir_count = 0;
    struct dirent *entry;
    DIR *dp = opendir(path.c_str());

    if (dp == nullptr) {
        std::cerr << "Error opening directory: " << path << std::endl;
        return -1;
    }

    while ((entry = readdir(dp))) {
        std::string entry_path = path + "/" + entry->d_name;
        if (is_directory(entry_path) && entry->d_name[0] != '.') {
            ++subdir_count;
        }
    }

    closedir(dp);
    return subdir_count;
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

        int subdir_count = count_subdirectories(Model_Path);
        if (subdir_count > 0) {
            std::cout << "set global_DLinear_model_num=" << subdir_count << std::endl;
            global_DLinear_model_num = subdir_count;
        }

        for (int i = 1; i <= global_DLinear_model_num; ++i) {
            std::string setting = "DLinear_mod_Standard_Class" + std::to_string(i) + "_" + std::to_string(model_his_len) + "_" + std::to_string(model_pred_len) ;
            //std::string current_directory = getExecutableDir(); 
            std::string path = Model_Path + setting;
            //assert(std::filesystem::exists(path) && "model path does not exist");
            assert(file_exists(path) && "model path does not exist");

            //ParameterCollection m;
            global_DLinear_model_list[i-1] = new  DLinear_mod_Model( model_his_len, model_pred_len, 25);

            std::string filePath = path + "/checkpoint-c.model";
            //std::string filePath = path + "/checkpoint.model";
            //ReadFromFile(filePath, m);  // Reading from file
            //global_DLinear_model_list[i-1]->SetParaValue();
            global_DLinear_model_list[i-1]->read_parameters(filePath);
            
            if ( global_DLinear_OnlineTraining_state == LINSEER_ONLINETRAINING_ENABLE ) {
                global_DLinear_model_list[i-1]->tr_enable = true;
                global_DLinear_model_list[i-1]->tr_num = 0;
                global_DLinear_model_list[i-1]->tr_rate = 1.0;
            }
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

    DLinear_mod_Model& DLinear_model = *global_DLinear_model_list[modelid];
    //if ( global_DLinear_OnlineTraining_state == LINSEER_ONLINETRAINING_ENABLE ) {
    if ( DLinear_model.tr_enable == true ) {
        //std::cout << "global_DLinear_OnlineTraining_state == LINSEER_ONLINETRAINING_ENABLE" << std::endl; 
        if (DLinear_model.isElapsedOverSamplePeriod()) {
             
            /* choose a training sample */
            std::vector<float> data_tr(data.begin(), data.begin() + model_his_len + model_pred_len);

            /* check sample valid and assign to the model */
            if ( detectOutliers(data_tr) == false ) {
                /* map to the MSE-Min model */
                /*
                std::vector<float> loss_list, loss_list_mape;
                std::vector<float> data_in(data_tr.begin(), data_tr.begin() + model_his_len);
                std::vector<float> groundtruth(data_tr.begin() + model_his_len, data_tr.begin() + model_his_len + model_pred_len);
                for (int i = 0; i < global_DLinear_model_num; ++i) {
                    auto result = dlinear_mod_720_72(i, model_his_len, data_in, model_pred_len, scale, "Standard");
                    std::vector<float> yhat = std::get<0>(result);
                    float loss = MSE(yhat, groundtruth);
                    float loss_mape = MAPE(yhat, groundtruth);
                    loss_list.push_back(loss);
                    loss_list_mape.push_back(loss_mape);
                }
        
                auto min_it = std::min_element(loss_list.begin(), loss_list.end());
                int index = std::distance(loss_list.begin(), min_it);
                */
                //int modelid_tr = modelid; //modelid; //index;

                float mape = 0; //loss_list_mape[modelid_tr]; //loss_list_mape[modelid]; //loss_list_mape[index];

                /* assign sample to the refered model */
                //DLinear_mod_Model& DLinear_model_tr = *global_DLinear_model_list[modelid_tr];
                
                
                float means = mean(data_tr);
                float stdev = stddev(data_tr);
                if (stdev != 0) {
                    for (auto& d : data_tr) {
                        d = (d - means) / stdev;
                    }
                    DLinear_model.assignToSample(data_tr, mape, modelid);
                    DLinear_model.updateLastTime();
                }
  
            #if 0
                /* map to the MSE-Min model */
                std::vector<std::tuple<float, float>> loss_list; // Use std::tuple instead of std::pair if you need more values
                std::vector<float> data_in(data_tr.begin(), data_tr.begin() + model_his_len);
                std::vector<float> groundtruth(data_tr.begin() + model_his_len, data_tr.begin() + model_his_len + model_pred_len);

                for (int i = 0; i < global_DLinear_model_num; ++i) {
                    auto result = dlinear_mod_720_72(i, model_his_len, data_in, model_pred_len, scale, "Standard");
                    std::vector<float> yhat = std::get<0>(result);
                    float loss = MSE(yhat, groundtruth);
                    float loss_mape = MAPE(yhat, groundtruth);
                    loss_list.emplace_back(loss, loss_mape);
                }
                
                auto min_it = std::min_element(loss_list.begin(), loss_list.end(),
                    [](const auto& a, const auto& b) {
                        return std::get<0>(a) < std::get<0>(b); // Compare by MSE
                    });
                
                int index = std::distance(loss_list.begin(), min_it);
                modelid_tr = index;

                float mape = std::get<1>(*min_it); // Get MAPE of the best model

                /* assign sample to the refered model */
                DLinear_mod_Model& DLinear_model_tr = *global_DLinear_model_list[modelid_tr];
                DLinear_model_tr.assignToSample(data_tr, mape, modelid_tr);
                DLinear_model.updateLastTime();

            #endif 
            }
        }
    }


    std::vector<float> data_in(data.end() - model_his_len, data.end());
    //std::cout << "uuid =  " << uuid << uuid << std::endl;  
    auto result = dlinear_mod_720_72(modelid, model_his_len, data_in, pred_length, scale, "Standard");
   
    return result;
}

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
            if (global_DLinear_Init == 1) {
                for (int i = 0; i < global_DLinear_model_num; ++i) {
                    DLinear_mod_Model& DLinear_model = *global_DLinear_model_list[i];
                    DLinear_model.tr_enable = true;
                    DLinear_model.tr_num = 0;
                    DLinear_model.tr_rate = 1.0;
                }
            }            
            break;
        case LINSEER_ONLINETRAINING_DISABLE:
            printf("Online training disabled.\n");
            global_DLinear_OnlineTraining_state = LINSEER_ONLINETRAINING_DISABLE;
            if (global_DLinear_Init == 1) {
                for (int i = 0; i < global_DLinear_model_num; ++i) {
                    DLinear_mod_Model& DLinear_model = *global_DLinear_model_list[i];
                    DLinear_model.tr_enable = false;
                    DLinear_model.tr_num = 0;
                    DLinear_model.tr_rate = 1.0;
                }
            }       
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

extern "C" DLL_EXPORT void LinSeer_ClearModelMap() {
    // 清空 global_DLinear_ModelMap_dict
    global_DLinear_ModelMap_dict.clear();

    // 清空 global_DLinear_ModelMap_Cnt_dict
    global_DLinear_ModelMap_Cnt_dict.clear();

    // 清空 global_DLinear_ModelChoose_dist
    global_DLinear_ModelChoose_dist.clear();
}

extern "C" DLL_EXPORT void LinSeer_OnlineTraining_UpdateParameter() {
    for (int i = 0; i < global_DLinear_model_num; ++i) {
        DLinear_mod_Model& DLinear_model = *global_DLinear_model_list[i];
        DLinear_model.forceUpdateOnlineLayer();
    }    

    return;
}
