#include "GPULogger.h"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <ctime>

#ifdef OPENSEES_GPU_ENABLED
#include <cuda_runtime.h>
#endif

// Main logging function - unified log output entry point
void GPULogger::Log(LogLevel level, const std::string& component,
    const std::string& message, const std::string& location) {

    std::ostringstream logMessage;

    // Build log format: [timestamp] [level] [component] message [location]
    logMessage << "[" << GetTimestamp() << "] "
        << "[" << LogLevelToString(level) << "] "
        << "[" << component << "] "
        << message;

    if (!location.empty()) {
        logMessage << " [" << location << "]";
    }

    // Output based on log level
    auto& out = (level >= ERROR)
        ? static_cast<std::ostream&>(std::cerr)
        : static_cast<std::ostream&>(std::clog);
    out << logMessage.str() << '\n';

    // Fatal errors terminate immediately
    if (level == FATAL) {
        std::cerr << "[GPU] Fatal: program will terminate." << '\n';
        std::exit(-1);
    }
}

// Convenience log functions
void GPULogger::Debug(const std::string& component, const std::string& message) {
    Log(DEBUG, component, message);
}

void GPULogger::Info(const std::string& component, const std::string& message) {
    Log(INFO, component, message);
}

void GPULogger::Warning(const std::string& component, const std::string& message) {
    Log(WARNING, component, message);
}

void GPULogger::Error(const std::string& component, const std::string& message) {
    Log(ERROR, component, message);
}

void GPULogger::Fatal(const std::string& component, const std::string& message) {
    Log(FATAL, component, message);
}

// CUDA error logging function
void GPULogger::LogCudaError(int cudaErrorCode, const std::string& operation,
    const std::string& file, int line) {
    std::ostringstream errorMsg;
    errorMsg << "CUDA operation failed: " << operation
        << ", error code: " << cudaErrorCode;

#ifdef OPENSEES_GPU_ENABLED
    errorMsg << " (" << cudaGetErrorString(static_cast<cudaError_t>(cudaErrorCode)) << ")";
#endif

    std::ostringstream location;
    location << file << ":" << line;

    Log(ERROR, "CUDA", errorMsg.str(), location.str());
}

// Convert GPU error code to user-friendly message
std::string GPULogger::GetErrorMessage(GPUErrorCode errorCode) {
    switch (errorCode) {
    case GPU_SUCCESS:
        return "Operation completed successfully";
    case GPU_ERROR_NO_DEVICE:
        return "No available GPU device detected";
    case GPU_ERROR_INSUFFICIENT_MEMORY:
        return "Insufficient GPU memory";
    case GPU_ERROR_DRIVER_VERSION:
        return "Incompatible GPU driver version";
    case GPU_ERROR_COMPUTE_CAPABILITY:
        return "GPU compute capability too low";
    case GPU_ERROR_CONTEXT_CREATION:
        return "Failed to create GPU context";
    case GPU_ERROR_KERNEL_COMPILATION:
        return "Failed to compile GPU kernel";
    case GPU_ERROR_MEMORY_ALLOCATION:
        return "GPU memory allocation failed";
    case GPU_ERROR_CUDA_RUNTIME:
        return "CUDA runtime error";
    default:
        return "Unknown GPU error";
    }
}

// Provide suggestions for resolving the error
std::string GPULogger::GetErrorSolution(GPUErrorCode errorCode) {
    switch (errorCode) {
    case GPU_ERROR_NO_DEVICE:
        return "Check: 1) GPU device is properly installed 2) NVIDIA driver is installed 3) Device is not occupied by another process";
    case GPU_ERROR_INSUFFICIENT_MEMORY:
        return "Suggestions: 1) Reduce model size 2) Close other GPU applications 3) Switch to CPU computation mode";
    case GPU_ERROR_DRIVER_VERSION:
        return "Update NVIDIA driver to the latest version or check CUDA compatibility requirements";
    case GPU_ERROR_COMPUTE_CAPABILITY:
        return "This GPU does not meet the required compute capability, use a GPU with compute capability 3.0 or higher";
    case GPU_ERROR_CONTEXT_CREATION:
        return "GPU may be occupied by other processes, close other GPU applications or restart the system";
    default:
        return "Refer to the detailed error message and contact technical support if needed";
    }
}

// Format error message with details and solutions
std::string GPULogger::FormatError(GPUErrorCode errorCode, const std::string& details) {
    std::ostringstream formatted;
    formatted << "Error: " << GetErrorMessage(errorCode);
    if (!details.empty()) {
        formatted << "\n   Details: " << details;
    }
    formatted << "\n   Suggested Solution: " << GetErrorSolution(errorCode);
    return formatted.str();
}

// Internal utility functions
std::string GPULogger::LogLevelToString(LogLevel level) {
    switch (level) {
    case DEBUG:   return "DEBUG";
    case INFO:    return "INFO";
    case WARNING: return "WARN";
    case ERROR:   return "ERROR";
    case FATAL:   return "FATAL";
    default:      return "UNKNOWN";
    }
}

std::string GPULogger::GetTimestamp() {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;

    // Use thread-safe localtime_s on Windows, localtime_r on other platforms
    std::tm time_info;
#ifdef _WIN32
    localtime_s(&time_info, &time_t);
#else
    localtime_r(&time_t, &time_info);
#endif

    std::ostringstream timestamp;
    timestamp << std::put_time(&time_info, "%H:%M:%S");
    timestamp << "." << std::setfill('0') << std::setw(3) << ms.count();
    return timestamp.str();
}


