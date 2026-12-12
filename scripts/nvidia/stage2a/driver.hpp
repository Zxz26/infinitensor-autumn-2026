#pragma once

#include <cuda.h>

#include <stdexcept>
#include <string>

inline void check(CUresult status, const char* operation) {
  if (status != CUDA_SUCCESS) {
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(std::string(operation) + ": " +
                             (message ? message : std::to_string(status)));
  }
}

#define CUDA_CHECK(call) check((call), #call)
