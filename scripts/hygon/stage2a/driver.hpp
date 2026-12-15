#ifndef SCRIPTS_HYGON_STAGE2A_DRIVER_HPP_
#define SCRIPTS_HYGON_STAGE2A_DRIVER_HPP_

#define __HIP_PLATFORM_AMD__
#include <hip/hip_runtime_api.h>

#include <stdexcept>
#include <string>

#define HIP_CHECK(call)                                                       \
  do {                                                                        \
    const hipError_t status = (call);                                         \
    if (status != hipSuccess) {                                               \
      throw std::runtime_error(std::string(#call) + " failed: " +             \
                               std::to_string(static_cast<int>(status)) +     \
                               " (" + hipGetErrorString(status) + ")");       \
    }                                                                         \
  } while (false)

#endif  // SCRIPTS_HYGON_STAGE2A_DRIVER_HPP_
