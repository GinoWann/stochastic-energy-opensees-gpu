#ifndef GPULogger_h
#define GPULogger_h

#include <string>
#include <sstream>

// GPU Logger - provides unified error handling and debug output
// Design goal: log with levels, convert CUDA errors, and produce user-friendly messages
class GPULogger {
public:
    // Log level definitions
    enum LogLevel {
        DEBUG = 0,    // Detailed debug information
        INFO = 1,     // General information
        WARNING = 2,  // Warning messages
        ERROR = 3,    // Error messages
        FATAL = 4     // Fatal errors
    };

    // GPU error code definitions
    enum GPUErrorCode {
        GPU_SUCCESS = 0,
        GPU_ERROR_NO_DEVICE = 1001,
        GPU_ERROR_INSUFFICIENT_MEMORY = 1002,
        GPU_ERROR_DRIVER_VERSION = 1003,
        GPU_ERROR_COMPUTE_CAPABILITY = 1004,
        GPU_ERROR_CONTEXT_CREATION = 1005,
        GPU_ERROR_KERNEL_COMPILATION = 1006,
        GPU_ERROR_MEMORY_ALLOCATION = 1007,
        GPU_ERROR_CUDA_RUNTIME = 1008,
        GPU_ERROR_UNKNOWN = 1999
    };

    // Main logging interface
    static void Log(LogLevel level, const std::string& component,
        const std::string& message, const std::string& location = "");

    // Convenience logging functions by level
    static void Debug(const std::string& component, const std::string& message);
    static void Info(const std::string& component, const std::string& message);
    static void Warning(const std::string& component, const std::string& message);
    static void Error(const std::string& component, const std::string& message);
    static void Fatal(const std::string& component, const std::string& message);

    // CUDA error logging helper
    static void LogCudaError(int cudaErrorCode, const std::string& operation,
        const std::string& file, int line);

    // Convert GPU error code to user-friendly message
    static std::string GetErrorMessage(GPUErrorCode errorCode);
    static std::string GetErrorSolution(GPUErrorCode errorCode);

    // Format error message with details
    static std::string FormatError(GPUErrorCode errorCode, const std::string& details);

private:
    // Convert log level to string
    static std::string LogLevelToString(LogLevel level);

    // Get current timestamp string
    static std::string GetTimestamp();
};

// CUDA error checking macro - simplifies error handling
#define CUDA_CHECK(call) \
    do { \
        int err = call; \
        if (err != 0) { \
            GPULogger::LogCudaError(err, #call, __FILE__, __LINE__); \
            return false; \
        } \
    } while(0)

// Conditional CUDA check - used for non-critical operations
#define CUDA_CHECK_WARN(call) \
    do { \
        int err = call; \
        if (err != 0) { \
            GPULogger::LogCudaError(err, #call, __FILE__, __LINE__); \
        } \
    } while(0)

#endif


