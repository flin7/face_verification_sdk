#pragma once
#include <stdint.h>

#if defined(_WIN32)
#define FV_API __declspec(dllexport)
#else
#define FV_API __attribute__((visibility("default"))) __attribute__((used))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct fv_observation {
    int32_t faces;
    int32_t usable;
    float quality;
    float live_score;
    float left_ratio;
    float right_ratio;
    float box[4];
    float embedding[128];
} fv_observation;

FV_API uint32_t fv_abi_version(void);
FV_API void* fv_create(void);
FV_API void fv_destroy(void* engine);
FV_API int32_t fv_load(void* engine, int32_t model, const uint8_t* param,
    uint32_t param_size, const uint8_t* weights, uint32_t weights_size);
FV_API int32_t fv_analyze(void* engine, const uint8_t* rgb, int32_t width,
    int32_t height, int32_t reference, fv_observation* result);

#ifdef __cplusplus
}
#endif
