#include "LinSeer_TS_Gauss.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <time.h>

#include <sys/time.h>
#include <pthread.h>

void wait_for_seconds(int seconds) {
    struct timespec ts;
    ts.tv_sec = seconds;
    ts.tv_nsec = 0;
    nanosleep(&ts, NULL); // POSIX nanosleep function
}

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


// 将UUID字符串转换为整数
long long convertUUIDToInt(const char *uuid) {
    int part1, part2, part3;
    sscanf(uuid, "%d-%d-%d", &part1, &part2, &part3);
    return (long long)part1 * 1000000 + (long long)part2 * 1000 + part3;
}

// 将整数转换为UUID字符串
void convertIntToUUID(long long id, char *uuid) {
    int part1 = (id / 1000000);
    int part2 = (id / 1000) % 1000;
    int part3 = id % 1000;
    sprintf(uuid, "%d-%d-%d", part1, part2, part3);
}


#if 1
//int main() {
int iterate_run() {
    const char* uuid = "0-0-1";
    char* modelmap = "Adapt";
    unsigned seq_len = 1000;
    unsigned pred_len = 144;
    unsigned kernel_size = 25;
    int scale = 0;    
    
/*    
    if (setenv("LINSEER_TS_GAUSS_MODEL_PATH", "/workspace/dynet_workbench/dynet/examples/LinSeer_CMake", 1) != 0) {
        perror("Failed to set environment variable LINSEER_TS_GAUSS_MODEL_PATH");
        return 1;
    }
    
    (void)LinSeer_OnlineTrainingState_Set(LINSEER_ONLINETRAINING_ENABLE);
*/    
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

    //PrintParamValues_C(0);
    
    /*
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
    */
    // 释放内存
    free_LinSeerResult(result);

    return 0;
}
#endif 

/*  
int main() {
    char uuid[20] = "0-0-1";
    long long id = convertUUIDToInt(uuid);
    char* modelmap = "Adapt";
    unsigned seq_len = 1000;
    unsigned pred_len = 144;
    unsigned kernel_size = 25;
    int scale = 0;    
    
    
    if (setenv("LINSEER_TS_GAUSS_MODEL_PATH", "/workspace/dynet_workbench/dynet/examples/LinSeer_CMake", 1) != 0) {
        perror("Failed to set environment variable LINSEER_TS_GAUSS_MODEL_PATH");
        return 1;
    }
    
    (void)LinSeer_OnlineTrainingState_Set(LINSEER_ONLINETRAINING_ENABLE);
    
    for (int k = 0; k < 100; ++k) {
        id++;
        convertIntToUUID(id, uuid);
    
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
    
    }

    return 0;
}
*/
/*
int iterate_run()
{
    char uuid[20] = "0-0-1";
    long long id = convertUUIDToInt(uuid);
    // char* modelmap = "Trial";
    // unsigned seq_len = 792;
    // unsigned pred_len = 72;
    unsigned kernel_size = 25;
    int scale = 0;
    const char *modelmap[] = {
        "Trial",
        "Adapt"};
    unsigned seq_len[3] = { 0, 792, 1440};
    unsigned pred_len[4] = { 888888888, 72 , 144, 360};


    for (int q = 0; q < 2; q++) //modelmap
    {
        for (int w = 0; w < 3; w++) //seq_len
        {
            for (int e = 0; e < 4; e++) //pred_len
            {
                //id++;
                convertIntToUUID(id, uuid);
                
                printf("---------------------------------------------------------------------------------\n");
                printf("推荐参数His_len: %u pred_len: %u modelmap: %s \n",seq_len[w],pred_len[e],modelmap[q]);

                printf("---------------------------------------------------------------------------------\n");
                // malloc a dynet_real array with length 792
                dynet_real *data = (dynet_real *)malloc(seq_len[w] * sizeof(dynet_real));

                if (data == NULL)
                {
                    fprintf(stderr, "Memory allocation failed\n");
                    return 1;
                }

                for (int i = 0; i < seq_len[w]; ++i)
                {
                    data[i] = (dynet_real)i;
                }
                #if 0
                // print input
                printf("Input data:\n");
                for (int i = 0; i < seq_len[w]; ++i)
                {
                    printf("%f ", data[i]);
                }
                printf("\n");
                #endif
                LinSeer_Result_S result = LinSeer_TS_Gauss_C(uuid, seq_len[w], data, pred_len[e], scale, modelmap[q]);

                // print result
                printf("result y_hat:\n");
                for (int i = 0; i < result.arr_yhat.size; ++i)
                {
                    printf("%f ", result.arr_yhat.data[i]);
                }
                printf("\n");

                //PrintParamValues_C(0);

            #if 0
                printf("result y_upper:\n");
                for (int i = 0; i < result.arr_y_upper.size; ++i)
                {
                    printf("%f ", result.arr_y_upper.data[i]);
                }
                printf("\n");

                printf("result y_lower:\n");
                for (int i = 0; i < result.arr_y_lower.size; ++i)
                {
                    printf("%f ", result.arr_y_lower.data[i]);
                }
                printf("\n");
            #endif 

                // 释放内存
                free_LinSeerResult(result);
                free(data);
            }
        }
    }

    return 0;
}
*/

#if 0
int main()
{
    if (setenv("LINSEER_TS_GAUSS_MODEL_PATH", "/workspace/dynet_workbench/dynet/examples/LinSeer_CMake_new", 1) != 0)
    {
        perror("Failed to set environment variable LINSEER_TS_GAUSS_MODEL_PATH");
        return 1;
    }

    (void)LinSeer_OnlineTrainingState_Set(LINSEER_ONLINETRAINING_ENABLE);

    printf("\n******************************************************\n");
    printf("\n******************************************************\n");
    printf("\n******************************************************\n");

   for (int i = 0; i < 10; ++i) 
   {
       iterate_run();
       printf("end of %d run\n \n", i);
       wait_for_seconds(2);
       
   }

   cleanupModels();
   return 0;
}
#endif

#if 0
#define DATA_NUMBER 900U

int main()
{
    char uuid[20] = "0-0-1";
    long long id = convertUUIDToInt(uuid);
    // char* modelmap = "Trial";
    // unsigned seq_len = 792;
    // unsigned pred_len = 72;
    unsigned kernel_size = 25;
    int scale = 0;
    const char *modelmap[] = {
        "NULL",
        "XXX"
        };
    unsigned seq_len[2] = {0, -100};
    unsigned pred_len[3] = {0,-100,3000};
    
    if (setenv("LINSEER_TS_GAUSS_MODEL_PATH", "/workspace/dynet_workbench/dynet/examples/LinSeer_CMake", 1) != 0)
    {
        perror("Failed to set environment variable LINSEER_TS_GAUSS_MODEL_PATH");
        return 1;
    }

    (void)LinSeer_OnlineTrainingState_Set(LINSEER_ONLINETRAINING_ENABLE);
    for (int q = 0; q < 2; q++) //modelmap
    {
        for (int w = 0; w < 2; w++) //seq_len
        {
            for (int e = 0; e < 3; e++) //pred_len
            {
                id++;
                convertIntToUUID(id, uuid);
                
                printf("---------------------------------------------------------------------------------\n");
                printf("推荐参数His_len: %u pred_len: %u modelmap: %s uuid: %s \n",seq_len[w],pred_len[e],modelmap[q],uuid);

                printf("---------------------------------------------------------------------------------\n");
                // malloc a dynet_real array with length 792
                dynet_real *data = (dynet_real *)malloc(DATA_NUMBER * sizeof(dynet_real));
                if (data == NULL)
                {
                    fprintf(stderr, "Memory allocation failed\n");
                    return 1;
                }
                for (int i = 0; i < DATA_NUMBER; ++i)
                {
                    data[i] = (dynet_real)i;
                }
                // print input
                /*
                printf("Input data:\n");
                for (int i = 0; i < DATA_NUMBER; ++i)
                {
                    printf("%f ", data[i]);
                }
                printf("\n");*/
                LinSeer_Result_S result = LinSeer_TS_Gauss_C(uuid, seq_len[w], data, pred_len[e], scale, modelmap[q]);
                // print result
                printf("result y_hat:\n");
                for (int i = 0; i < result.arr_yhat.size; ++i)
                {
                    printf("%f ", result.arr_yhat.data[i]);
                }
                printf("\n");

                printf("result y_upper:\n");
                for (int i = 0; i < result.arr_y_upper.size; ++i)
                {
                    printf("%f ", result.arr_y_upper.data[i]);
                }
                printf("\n");

                printf("result y_lower:\n");
                for (int i = 0; i < result.arr_y_lower.size; ++i)
                {
                    printf("%f ", result.arr_y_lower.data[i]);
                }
                printf("\n");

                // 释放内存
                free_LinSeerResult(result);
                free(data);
            }
        }
    }

    return 0;
}
#endif

#if 0
int main() {
    char uuid[20] = "0-0-1";
    long long id = convertUUIDToInt(uuid);
    char* modelmap = "Adapt";
    unsigned seq_len = 792;
    unsigned pred_len = 72;
    unsigned kernel_size = 25;
    int scale = 0;    
    
    struct timespec start, end;
    double time_taken;
    
    if (setenv("LINSEER_TS_GAUSS_MODEL_PATH", "/workspace/dynet_workbench/dynet/examples/LinSeer_CMake_Eigen", 1) != 0) {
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
    
    convertIntToUUID(id, uuid);
    
    for (int k = 0; k < 50; ++k) {

        LinSeer_Result_S result = LinSeer_TS_Gauss_C(uuid, seq_len, data, pred_len, scale, modelmap);
        free_LinSeerResult(result);   
    }
    
    
    clock_gettime(CLOCK_MONOTONIC, &start);  
    
    for (int k = 0; k < 1000; ++k) {
        //id++;
        //convertIntToUUID(id, uuid);
    
        /*  
        //print input
        printf("Input data:\n");
        for (int i = 0; i < seq_len; ++i) {
            printf("%f ", data[i]);
        }
        printf("\n");
        */
        LinSeer_Result_S result = LinSeer_TS_Gauss_C(uuid, seq_len, data, pred_len, scale, modelmap);

        /*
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
        */
        // 释放内存
        free_LinSeerResult(result);   
    }

    clock_gettime(CLOCK_MONOTONIC, &end); 
    time_taken = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9; 
    printf("Operation (1000 predicts) took %f seconds to execute \n", time_taken);

    return 0;
}
#endif

#define NUM_THREADS 5  //线程数量
#define NUM_ITERATIONS 10 //每个线程循环的次数


//线程执行函数
void *thread_function(void *arg) {
    //测试数据
    const char* uuid = "0-0-1";
    char* modelmap = "Trial";
    unsigned seq_len = 792;
    unsigned pred_len = 72;
    unsigned kernel_size = 25;
    int scale = 0;    

    int thread_id = *((int *)arg);
    struct timeval start, end;


    //malloc a dynet_real array with length 792
    dynet_real *data = (dynet_real *)malloc(seq_len * sizeof(dynet_real));

    if (data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return (void*)1;
    }

    for (int i = 0; i < seq_len; ++i) {
        data[i] = (dynet_real)i;
    }

    for (int i = 0; i < NUM_ITERATIONS; ++i) {
        // Get start time
        gettimeofday(&start, NULL);

        // Call the function
        LinSeer_Result_S result = LinSeer_TS_Gauss_C(uuid, seq_len, data, pred_len, scale, modelmap);

        // Get end time
        gettimeofday(&end, NULL);

        // Calculate time difference in microseconds
        long seconds = end.tv_sec - start.tv_sec;
        long microseconds = end.tv_usec - start.tv_usec;
        double elapsed = seconds + microseconds * 1e-6;

        // Print the elapsed time
        printf("Thread %d iteration %d: elapsed time = %f s\n", thread_id, i, elapsed);
        free_LinSeerResult(result);

    }
    free(data);
    pthread_exit(NULL);
}

#if 1
int main() {
    //多线程参数
    pthread_t threads[NUM_THREADS];
    int thread_ids[NUM_THREADS];
    int rc;
    
    if (setenv("LINSEER_TS_GAUSS_MODEL_PATH", "/workspace/dynet_workbench/dynet/examples/LinSeer_CMake", 1) != 0) {
        perror("Failed to set environment variable LINSEER_TS_GAUSS_MODEL_PATH");
        return 1;
    }
    
    (void)LinSeer_OnlineTrainingState_Set(LINSEER_ONLINETRAINING_ENABLE);
    
    //多线程主体函数
    for (int t = 0; t < NUM_THREADS; t++) {
        thread_ids[t] = t;
        printf("Creating thread %d\n", t);
        rc = pthread_create(&threads[t], NULL, thread_function, (void *)&thread_ids[t]);

        if (rc) {
            printf("ERROR; return code from pthread_create() is %d\n", rc);
            exit(-1);
        }
        
        //wait_for_seconds(2);
    }

    // Wait for all threads to complete
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(threads[t], NULL);
    }

    printf("All threads completed.\n");

    /*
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
    */


    return 0;
}
#endif



