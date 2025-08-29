#include "LinSeer_TS_Gauss.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <time.h>
#include <cstring>

#include <sys/time.h>
#include <pthread.h>

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <cmath>

#include <filesystem>
#include <regex>

using namespace std;

// 将整数转换为UUID字符串
void convertIntToUUID(long long id, char *uuid) {
    int part1 = (id / 1000000);
    int part2 = (id / 1000) % 1000;
    int part3 = id % 1000;
    sprintf(uuid, "%d-%d-%d", part1, part2, part3);
}

void wait_for_seconds(int seconds) {
    struct timespec ts;
    ts.tv_sec = seconds;
    ts.tv_nsec = 0;
    nanosleep(&ts, NULL); // POSIX nanosleep function
}

void wait_for_milliseconds(int milliseconds) {
    struct timespec ts;
    ts.tv_sec = milliseconds / 1000;        // 秒部分
    ts.tv_nsec = (milliseconds % 1000) * 1000000; // 纳秒部分
    nanosleep(&ts, NULL);                   // 调用POSIX nanosleep函数
}

// 计算均方误差（MSE）
float calculateMSE(const std::vector<float>& result, const std::vector<float>& groundtruth) {
    float mse = 0.0f;
    for (size_t i = 0; i < result.size(); ++i) {
        float diff = result[i] - groundtruth[i];
        mse += diff * diff;
    }
    return mse / result.size();
}

// 计算平均绝对误差（MAE）
float calculateMAE(const std::vector<float>& result, const std::vector<float>& groundtruth) {
    float mae = 0.0f;
    for (size_t i = 0; i < result.size(); ++i) {
        mae += std::abs(result[i] - groundtruth[i]);
    }
    return mae / result.size();
}

vector<float> readCSV(const string& filename, const string& matchfield) {
    vector<float> mullData;
    ifstream file(filename);

    if (!file.is_open()) {
        cerr << "无法打开文件: " << filename << endl;
        return mullData;  // 返回空数据
    }

    string line;
    bool isHeader = true;
    int matchIndex = -1;

    while (getline(file, line)) {
        stringstream ss(line);
        string field;
        vector<string> headers;

        if (isHeader) {
            while (getline(ss, field, ',')) {
                headers.push_back(field);
            }
            for (size_t i = 0; i < headers.size(); ++i) {
                if (headers[i] == matchfield) {
                    matchIndex = i;
                    break;
                }
            }
            
            matchIndex = 1;

            if (matchIndex == -1) {
                cerr << "未找到 matchfield 字段" << matchfield << endl;
                return mullData;  // 返回空数据
            }
            isHeader = false;
        } else {
            int index = 0;
            while (getline(ss, field, ',')) {
                if (index == matchIndex) {
                    try {
                        if (!field.empty()) {
                            mullData.push_back(stof(field));
                        }
                    } catch (const invalid_argument& e) {
                        cerr << "非数字字符: " << field << endl;
                    } catch (const out_of_range& e) {
                        cerr << "数值超出范围: " << field << endl;
                    }
                }
                ++index;
            }
        }
    }

    file.close();
    return mullData;  // 确保总是返回一个结果
}

void processData(const char* uuid, const vector<float>& data, size_t stride) {
    size_t window_size = 792;
    
    //const char* uuid = "0-0-1";
    const char* modelmap = "Trial";
    unsigned seq_len = window_size;
    unsigned pred_len = 72;
    int scale = 0;   

    dynet_real* data_in = (dynet_real*)malloc(seq_len * sizeof(dynet_real));

    if (data_in == nullptr) {
        fprintf(stderr, "Memory allocation failed\n");
        return;
    }

    int end = static_cast<int>(data.size()*0.8); // 0.8);

    //for (size_t i = 0; i + window_size <= data.size(); i += stride) {
    for (size_t i = 0; i + window_size <= end; i += stride) {
        vector<float> segment(data.begin() + i, data.begin() + i + window_size);
        memcpy(data_in, segment.data(), window_size * sizeof(dynet_real));
        
        LinSeer_Result_S result = LinSeer_TS_Gauss_C(uuid, seq_len, data_in, pred_len, scale, modelmap);
        //wait_for_seconds(1);
        wait_for_milliseconds(20);

        free_LinSeerResult(result);
    }

    free(data_in);
}


void collectTestData(const std::vector<float>& data, size_t stride, size_t testnum, std::vector<std::vector<float>>& testData, size_t *index) {
    size_t window_size = 792+72;

    int start = static_cast<int>(data.size()*0.8);
    
    size_t cnt = 0;
    for (size_t i = start; i + window_size <= data.size(); i += stride) {
        std::vector<float> segment(data.begin() + i, data.begin() + i + window_size);
        //std::vector<float> segment(start + i, start + i + window_size);

        // check testData's size
        if (*index >= testData.size()) {
            testData.resize(*index + 1);
        }

        // copy segment to testData[index]
        testData[*index] = segment;
        *index = *index + 1;
        
        cnt++;
        if (cnt >= testnum ) {
            break;
        }
    }
    
    std::cout << "index = " << *index << std::endl;
}

void doBenchMark(std::vector<std::vector<float>>& testData, size_t testnum)   {
    size_t window_size = 792;
    
    const char* modelmap = "Trial";
    unsigned seq_len = window_size;
    unsigned pred_len = 72;
    int scale = 0;   

    float totalMSE = 0.0f;
    float totalMAE = 0.0f;
    float totalMSE_all = 0.0f;
    float totalMAE_all = 0.0f;    
    
    char uuid[20] = "0-0-1";

    dynet_real* data_in = (dynet_real*)malloc(seq_len * sizeof(dynet_real));

    if (data_in == nullptr) {
        fprintf(stderr, "Memory allocation failed\n");
        return;
    }

    int id = 1;
    convertIntToUUID(id, uuid);
    int i = 0;
    for (const auto& vec : testData) {
        std::vector<float> data_test(vec.begin(), vec.begin() + 792);
        std::vector<float> groundtruth(vec.begin() + 792, vec.end());
        
        memcpy(data_in, data_test.data(), window_size * sizeof(dynet_real));
        
        LinSeer_Result_S result_struct = LinSeer_TS_Gauss_C(uuid, seq_len, data_in, pred_len, scale, modelmap);
        i++;
        
        // 将LinSeer_Result_S的结果转换为std::vector<float>
        std::vector<float> result(result_struct.arr_yhat.data, result_struct.arr_yhat.data + result_struct.arr_yhat.size);

        totalMSE += calculateMSE(result, groundtruth);
        totalMSE_all += calculateMSE(result, groundtruth);
        totalMAE += calculateMAE(result, groundtruth);
        totalMAE_all += calculateMAE(result, groundtruth);
        
        if (i%testnum == 0) {
            float averageMSE = totalMSE / testnum;
            float averageMAE = totalMAE / testnum;  
            std::cout << "UUDI=" << uuid << ", Average MSE: " << averageMSE << ", Average MAE: " << averageMAE<< std::endl;      
            
            id++;
            convertIntToUUID(id, uuid);
            totalMSE = 0.0f;
            totalMAE = 0.0f;
        }        
    }
 
 
    float averageMSE = totalMSE_all / testData.size();
    float averageMAE = totalMAE_all / testData.size();

    std::cout << "Average MSE as whole: " << averageMSE << std::endl;
    std::cout << "Average MAE as whole: " << averageMAE << std::endl; 
 
    return;    
}

int main() {

    if (setenv("LINSEER_TS_GAUSS_MODEL_PATH", "/workspace/dynet_workbench/dynet/examples/LinSeer_CMake", 1) != 0)
    {
        perror("Failed to set environment variable LINSEER_TS_GAUSS_MODEL_PATH");
        return 1;
    }

    char uuid[20] = "0-0-1";

    std::vector<std::vector<float>> testData;
    size_t testDataIndex = 0;
    
    size_t filedatanum = 600;

    std::string path = "."; // 当前目录
    //std::regex pattern(R"([^_]+_([^\.]+)\.csv)"); // 正则表达式匹配
    std::regex pattern(R"(us.+_([^_]+)\.csv)");
    std::smatch matches;
    string filename;
    
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
        if (entry.is_regular_file()) {
            std::string filename = entry.path().filename().string();
            if (std::regex_match(filename, matches, pattern)) {
                if (matches.size() > 1) {
                    vector<float> data = readCSV(filename, matches[1]);
                    //cout <<  "Filename: " << filename << ", Extracted part: " << matches[1]  << ", 数据长度（行数）: " << data.size() << endl;
                    if (!data.empty()) {
                        collectTestData(data, 18, filedatanum, testData, &testDataIndex);
                    } else {
                        cout << "数据为空或文件读取失败。" << endl;
                    }            
                }
            }
        }        
        
    }

    std::cout << "Read files, testData num: " << testData.size() << std::endl;    
    
    if (testData.size() == 0) {
       return 1; 
    } 

    doBenchMark(testData, filedatanum);

    //LinSeer_ClearModelMap();

    (void)LinSeer_OnlineTrainingState_Set(LINSEER_ONLINETRAINING_ENABLE);

    /*
    string filename = "ETTm1_MULL.csv";  // 修改为您的文件路径
    vector<float> data = readCSV(filename, "MULL");
    
    cout << "数据长度（行数）: " << data.size() << endl;

    if (!data.empty()) {
        processData(data,72);
    } else {
        cout << "数据为空或文件读取失败。" << endl;
    }    
    */
    int fileID = 1;
    convertIntToUUID(fileID, uuid);
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
        if (entry.is_regular_file()) {
            std::string filename = entry.path().filename().string();
            if (std::regex_match(filename, matches, pattern)) {
                if (matches.size() > 1) {
                    vector<float> data = readCSV(filename, matches[1]);
                    cout <<  "Filename: " << filename << ", Extracted part: " << matches[1]  << ", 数据长度（行数）: " << data.size() << endl;
                    if (!data.empty()) {
                        processData(uuid, data, 16);
                        /*
                        processData(uuid, data, 24);
                        processData(uuid, data, 32);
                        processData(uuid, data, 40);
                        processData(uuid, data, 48);
                        processData(uuid, data, 52);
                        processData(uuid, data, 60);
                        processData(uuid, data, 68);
                        processData(uuid, data, 74);
                        processData(uuid, data, 82);
                        */
                    } else {
                        cout << "数据为空或文件读取失败。" << endl;
                    }    
                    
                    fileID++; 
                    convertIntToUUID(fileID, uuid);       
                }
            }
        }        
        
    }
    
    LinSeer_OnlineTraining_UpdateParameter();
    
    //LinSeer_ClearModelMap();
    
    (void)LinSeer_OnlineTrainingState_Set(LINSEER_ONLINETRAINING_DISABLE);
    
    doBenchMark(testData, filedatanum);

    return 0;
}
