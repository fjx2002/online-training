#include "LinSeer_TS_Gauss_C.h"
#include <stdio.h>
#include <stdlib.h>


void free_LinSeerResult(LinSeer_Result_S stResult) {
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

int main() {
    const char* uuid = "0-0-1";
    char* modelmap = "Trial";
    unsigned seq_len = 792;
    unsigned pred_len = 72;
    unsigned kernel_size = 25;
    int scale = 0;    
    
    
    if (setenv("LINSEER_TS_GAUSS_MODEL_PATH", "/workspace/dynet_workbench/dynet/examples/LinSeer_CMake", 1) != 0) {
        perror("Failed to set environment variable LINSEER_TS_GAUSS_MODEL_PATH");
        return 1;
    }
    
    (void)LinSeer_OnlineTrainingState_Set(LINSEER_ONLINETRAINING_ENABLE);
    
    //malloc a dynet_real array with length 792
    dynet_real *data = (dynet_real *)malloc(seq_len * sizeof(dynet_real));

    if (data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return 1;
    }

    for (int i = 0; i < seq_len; ++i) {
        data[i] = (dynet_real)i;
    }

    //print input
    printf("Input data:\n");
    for (int i = 0; i < seq_len; ++i) {
        printf("%f ", data[i]);
    }
    printf("\n");
    
    LinSeer_Result_S result = LinSeer_TS_Gauss_C(uuid, seq_len, data, pred_len, scale, modelmap);

    //print result
    printf("result y_hat:\n");
    for (int i = 0; i < result.arr_yhat.size; ++i) {
        printf("%f ", result.arr_yhat.data[i]);
    }
    printf("\n");
    
    printf("result y_upper:\n");
    for (int i = 0; i < result.arr_y_upper.size; ++i) {
        printf("%f ", result.arr_y_upper.data[i]);
    }
    printf("\n");
    
    printf("result y_lower:\n");
    for (int i = 0; i < result.arr_y_lower.size; ++i) {
        printf("%f ", result.arr_y_lower.data[i]);
    }
    printf("\n");

    // 释放内存
    free_LinSeerResult(result);

    return 0;
}
