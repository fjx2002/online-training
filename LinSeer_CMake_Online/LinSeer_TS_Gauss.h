#ifdef _WIN32
    #ifdef BUILDING_DLL
        #define DLL_EXPORT __declspec(dllexport)
    #else
        #define DLL_EXPORT __declspec(dllimport)
    #endif
#else
    #define DLL_EXPORT
#endif


#ifdef __cplusplus
extern "C" {
#endif

typedef float dynet_real;

typedef struct {
    dynet_real* data;
    int size;
} LinSeer_RealArray_S;

typedef struct {
    LinSeer_RealArray_S arr_yhat;
    LinSeer_RealArray_S arr_y_upper;
    LinSeer_RealArray_S arr_y_lower;
} LinSeer_Result_S;

typedef enum {
    LINSEER_ONLINETRAINING_ENABLE = 0,   //enable online traing
    LINSEER_ONLINETRAINING_DISABLE = 1,  //disable online traing, change online layer to intial state
    LINSEER_ONLINETRAINING_PAUSE = 2,    //pause online traing, with online layer unchanged
    LINSEER_ONLINETRAINING_RESUME = 3    //resume online traing
} LINSEER_ONLINETRAINING_STATE_ENUM;


DLL_EXPORT LinSeer_Result_S LinSeer_TS_Gauss_C(const char* szUUID, int iWindow, const dynet_real* dyData, int iPred_length, int iScale, const char* szModelmap);

// Currently not support
DLL_EXPORT int LinSeer_OnlineTrainingState_Set(LINSEER_ONLINETRAINING_STATE_ENUM eOnlineState);

DLL_EXPORT void LinSeer_ClearModelMap();

DLL_EXPORT void LinSeer_OnlineTraining_UpdateParameter();

DLL_EXPORT void free_LinSeerResult(LinSeer_Result_S stResult);

DLL_EXPORT dynet_real* LinSeer_AllocateMemory(int size);

DLL_EXPORT void LinSeer_FreeMemory(dynet_real * pData);

DLL_EXPORT void cleanupModels();

DLL_EXPORT void PrintParamValues_C(int modelid);

#ifdef __cplusplus
}
#endif