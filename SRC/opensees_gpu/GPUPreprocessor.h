#ifndef GPUPreprocessor_h
#define GPUPreprocessor_h

#include "GPULogger.h"
#include <string>
#include <memory>
#include <vector>
#include <map>
#include <set>          // For std::set
#include <cstddef>
#include <chrono>       // For performance monitoring
#include <algorithm>    // For std::min etc
#include <sstream>      // For string formatting

// AoS structure for CMU damage parameters in global memory
// Energy-based damage model: 8 float32 fields matching txt file format
struct CMUDamageParams {
    float strain0_pos;       // Column 1: positive backbone characteristic strain
    float strain0_neg;       // Column 2: negative backbone characteristic strain
    float alpha_pos;         // Column 3: positive backbone shape parameter
    float alpha_neg;         // Column 4: negative backbone shape parameter
    float W_total_pos;       // Column 5: total energy capacity (positive)
    float W_total_neg;       // Column 6: total energy capacity (negative)
    float f_peak_pos_init;   // Column 7: initial peak force
    float strain_peak_pos;   // Column 8: strain threshold for peak update
};

extern "C" {
    // Updated damage-plasticity kernel interface (SoA layout, multi-parameter set support)
    bool launchDamagePlasticity2DSectionKernel(
        int numSecCells,
        int numCMUs,
        double* d_secCellGeometry,
        void* soa_states_ptr,           // CMUStatesSoA* (using void* to avoid header dependencies)
        double* d_secCellStrainPrev,
        double* d_secCellStrainPrevCommitted,  // Committed strain history (read-only in kernel)
        double eps0, double kappa,
        double* d_secCellStress,
        double* d_sectionResults,
        const int* d_fiberParamSetIDs,  // paramSetID for each SecCell (NEW)
        const CMUDamageParams* d_allParamSets  // All parameter sets in global memory (NEW)
    );

    // 3D damage-plasticity kernel interface (SoA layout, multi-parameter set support)
    // CORRECTED: Parameter names match OpenSees convention (d1=deforms(1), d2=deforms(2))
    bool launchDamagePlasticity3DSectionKernel(
        int numSecCells,
        int numCMUs,
        double* d_secCellGeometry,      // [y, z, area, E0_base] per SecCell
        void* soa_states_ptr,           // CMUStatesSoA* (using void* to avoid header dependencies)
        double* d_secCellStrainPrev,
        double* d_secCellStrainPrevCommitted,  // Committed strain history (read-only in kernel)
        double eps0, double d1, double d2,  // 3D section deformation: d1=deforms(1), d2=deforms(2)
        double* d_secCellStress,
        double* d_sectionResults,       // [N, Mz, My, K11, K12, K13, K22, K23, K33] - matches OpenSees
        const int* d_fiberParamSetIDs,  // paramSetID for each SecCell (NEW)
        const CMUDamageParams* d_allParamSets  // All parameter sets in global memory (NEW)
    );

    // Constant memory management functions (energy-based model)
    bool uploadDamageParameters(
        double s_c, double s_t,
        double s_friction_pos, double s_friction_neg,
        double s_u_pl_pos, double s_u_pl_neg,
        double p_decay
    );

    // State management functions (SoA layout, multi-parameter set support)
    bool initializeCMUStates2D(
        void* soa_states_ptr,           // CMUStatesSoA*
        int numSecCells,
        int numCMUs,
        const double* d_cellElasticModuli,
        const int* d_fiberParamSetIDs,      // paramSetID for each SecCell (NEW)
        const CMUDamageParams* d_allParamSets  // All parameter sets in global memory (NEW)
    );

    bool initializeCMUStates3D(
        void* soa_states_ptr,           // CMUStatesSoA*
        int numSecCells,
        int numCMUs,
        const double* d_cellElasticModuli,
        const int* d_fiberParamSetIDs,      // paramSetID for each SecCell (NEW)
        const CMUDamageParams* d_allParamSets  // All parameter sets in global memory (NEW)
    );

    bool commitCMUStates(
        void* soa_statesP_ptr,          // CMUStatesSoA* (committed)
        const void* soa_states_ptr,     // CMUStatesSoA* (trial)
        int numSecCells,
        int numCMUs
    );

    bool revertToLastCommitCMUStates(
        void* soa_states_ptr,           // CMUStatesSoA* (trial - destination)
        const void* soa_statesP_ptr,    // CMUStatesSoA* (committed - source)
        int numSecCells,
        int numCMUs
    );

    bool revertToStartCMUStates2D(
        void* soa_states_ptr,           // CMUStatesSoA* (trial)
        void* soa_statesP_ptr,          // CMUStatesSoA* (committed)
        int numSecCells,
        int numCMUs,
        const double* d_cellElasticModuli,
        const int* d_fiberParamSetIDs,      // paramSetID for each SecCell (NEW)
        const CMUDamageParams* d_allParamSets  // All parameter sets in global memory (NEW)
    );

    bool revertToStartCMUStates3D(
        void* soa_states_ptr,           // CMUStatesSoA* (trial)
        void* soa_statesP_ptr,          // CMUStatesSoA* (committed)
        int numSecCells,
        int numCMUs,
        const double* d_cellElasticModuli,
        const int* d_fiberParamSetIDs,      // paramSetID for each SecCell (NEW)
        const CMUDamageParams* d_allParamSets  // All parameter sets in global memory (NEW)
    );

    // SecCell strain history state management functions
    bool commitSecCellStrainHistory(
        double* d_secCellStrainPrevCommitted,
        const double* d_secCellStrainPrev,
        int numSecCells
    );

    bool revertSecCellStrainHistory(
        double* d_secCellStrainPrev,
        const double* d_secCellStrainPrevCommitted,
        int numSecCells
    );
}

class FiberSection2dHybrid;
class FiberSection3dHybrid;

// Forward declaration and data structures
struct GPUSectionData {
    int sectionID;
    int numSecCells;                     // Number of SecCells (corresponds to kernel numSecCells)
    int numCMUs;                         // CMUs per SecCell (corresponds to kernel numCMUs)
    FiberSection2dHybrid* hostSection;

    // Geometry data (shared template)
    std::vector<double> secCellGeometry; // [y, area, E0_base] per SecCell

    // Parameter set ID mapping for multi-parameter set support
    std::vector<int> fiberParamSetIDs;   // paramSetID for each SecCell (host-side)
    int* d_fiberParamSetIDs = nullptr;   // paramSetID for each SecCell (device-side)

    // GPU memory pointers - SoA layout for CMU states
    double* d_secCellGeometry = nullptr;

    // Trial CMU states (19 arrays in SoA layout) - Energy-based damage model
    // Original 10 states (float32 for bandwidth efficiency)
    float* d_cmuStates_d_c = nullptr;
    float* d_cmuStates_d_t = nullptr;
    float* d_cmuStates_u_pl = nullptr;
    float* d_cmuStates_u_pl_max = nullptr;
    float* d_cmuStates_u_pl_min = nullptr;
    float* d_cmuStates_x_max = nullptr;
    float* d_cmuStates_x_min = nullptr;
    float* d_cmuStates_f_thre_max = nullptr;
    float* d_cmuStates_f_thre_min = nullptr;
    float* d_cmuStates_F_prev = nullptr;
    // NEW 9 energy states (7 float + 2 int)
    float* d_cmuStates_W_dissipated_pos = nullptr;
    float* d_cmuStates_W_dissipated_neg = nullptr;
    float* d_cmuStates_W_friction_pos = nullptr;
    float* d_cmuStates_W_friction_neg = nullptr;
    float* d_cmuStates_W_plastic_pos = nullptr;
    float* d_cmuStates_W_plastic_neg = nullptr;
    int* d_cmuStates_energy_direction = nullptr;
    float* d_cmuStates_f_peak_pos = nullptr;
    int* d_cmuStates_e_state_prev = nullptr;

    // Committed CMU states (19 arrays in SoA layout) - OpenSees trial/commit pattern
    // Original 10 states (float32 for bandwidth efficiency)
    float* d_cmuStatesP_d_c = nullptr;
    float* d_cmuStatesP_d_t = nullptr;
    float* d_cmuStatesP_u_pl = nullptr;
    float* d_cmuStatesP_u_pl_max = nullptr;
    float* d_cmuStatesP_u_pl_min = nullptr;
    float* d_cmuStatesP_x_max = nullptr;
    float* d_cmuStatesP_x_min = nullptr;
    float* d_cmuStatesP_f_thre_max = nullptr;
    float* d_cmuStatesP_f_thre_min = nullptr;
    float* d_cmuStatesP_F_prev = nullptr;
    // NEW 9 energy states (7 float + 2 int)
    float* d_cmuStatesP_W_dissipated_pos = nullptr;
    float* d_cmuStatesP_W_dissipated_neg = nullptr;
    float* d_cmuStatesP_W_friction_pos = nullptr;
    float* d_cmuStatesP_W_friction_neg = nullptr;
    float* d_cmuStatesP_W_plastic_pos = nullptr;
    float* d_cmuStatesP_W_plastic_neg = nullptr;
    int* d_cmuStatesP_energy_direction = nullptr;
    float* d_cmuStatesP_f_peak_pos = nullptr;
    int* d_cmuStatesP_e_state_prev = nullptr;

    double* d_secCellStress = nullptr;
    double* d_sectionResults = nullptr;
    double* d_secCellStrainPrev = nullptr;
    double* d_secCellStrainPrevCommitted = nullptr;

    bool gpuDataUploaded = false;
    bool geometryTemplateShared = false;  // Whether geometry template is shared
};

// 3D section data structure - extends 2D architecture to 3D
struct GPUSection3DData {
    int sectionID;
    int numSecCells;                     // Number of SecCells (same as 2D)
    int numCMUs;                         // CMUs per SecCell (same as 2D: 1000)
    FiberSection3dHybrid* hostSection;

    // 3D geometry data: [y, z, area, E0_base] per SecCell (4 values vs 2D's 3 values)
    std::vector<double> secCellGeometry;

    // Parameter set ID mapping for multi-parameter set support (identical to 2D)
    std::vector<int> fiberParamSetIDs;   // paramSetID for each SecCell (host-side)
    int* d_fiberParamSetIDs = nullptr;   // paramSetID for each SecCell (device-side)

    // GPU memory pointers - SoA layout for CMU states (identical to 2D)
    double* d_secCellGeometry = nullptr;  // [y, z, area, E0_base] layout

    // Trial CMU states (19 arrays in SoA layout) - Energy-based damage model, identical to 2D
    // Original 10 states (float32 for bandwidth efficiency)
    float* d_cmuStates_d_c = nullptr;
    float* d_cmuStates_d_t = nullptr;
    float* d_cmuStates_u_pl = nullptr;
    float* d_cmuStates_u_pl_max = nullptr;
    float* d_cmuStates_u_pl_min = nullptr;
    float* d_cmuStates_x_max = nullptr;
    float* d_cmuStates_x_min = nullptr;
    float* d_cmuStates_f_thre_max = nullptr;
    float* d_cmuStates_f_thre_min = nullptr;
    float* d_cmuStates_F_prev = nullptr;
    // NEW 9 energy states (7 float + 2 int)
    float* d_cmuStates_W_dissipated_pos = nullptr;
    float* d_cmuStates_W_dissipated_neg = nullptr;
    float* d_cmuStates_W_friction_pos = nullptr;
    float* d_cmuStates_W_friction_neg = nullptr;
    float* d_cmuStates_W_plastic_pos = nullptr;
    float* d_cmuStates_W_plastic_neg = nullptr;
    int* d_cmuStates_energy_direction = nullptr;
    float* d_cmuStates_f_peak_pos = nullptr;
    int* d_cmuStates_e_state_prev = nullptr;

    // Committed CMU states (19 arrays in SoA layout)
    // Original 10 states (float32 for bandwidth efficiency)
    float* d_cmuStatesP_d_c = nullptr;
    float* d_cmuStatesP_d_t = nullptr;
    float* d_cmuStatesP_u_pl = nullptr;
    float* d_cmuStatesP_u_pl_max = nullptr;
    float* d_cmuStatesP_u_pl_min = nullptr;
    float* d_cmuStatesP_x_max = nullptr;
    float* d_cmuStatesP_x_min = nullptr;
    float* d_cmuStatesP_f_thre_max = nullptr;
    float* d_cmuStatesP_f_thre_min = nullptr;
    float* d_cmuStatesP_F_prev = nullptr;
    // NEW 9 energy states (7 float + 2 int)
    float* d_cmuStatesP_W_dissipated_pos = nullptr;
    float* d_cmuStatesP_W_dissipated_neg = nullptr;
    float* d_cmuStatesP_W_friction_pos = nullptr;
    float* d_cmuStatesP_W_friction_neg = nullptr;
    float* d_cmuStatesP_W_plastic_pos = nullptr;
    float* d_cmuStatesP_W_plastic_neg = nullptr;
    int* d_cmuStatesP_energy_direction = nullptr;
    float* d_cmuStatesP_f_peak_pos = nullptr;
    int* d_cmuStatesP_e_state_prev = nullptr;

    double* d_secCellStress = nullptr;    // [total_stress, total_tangent] per SecCell (same as 2D)
    double* d_sectionResults = nullptr;   // [N, Mz, My, K11, K12, K13, K22, K23, K33] (9 values) - matches OpenSees sData order
    double* d_secCellStrainPrev = nullptr; // trial strain history (same as 2D)
    double* d_secCellStrainPrevCommitted = nullptr; // committed strain history (same as 2D)

    bool gpuDataUploaded = false;
    bool geometryTemplateShared = false;  // Whether geometry template is shared
};

// GPU Preprocessor - Core controller and lifecycle manager for the GPU system
// Responsibilities: device detection, initialization, state management, resource cleanup
// Design Pattern: Singleton + State Machine
class GPUPreprocessor {
public:
    // GPU system state enumeration
    enum GPUState {
        UNINITIALIZED = 0,  // Not initialized
        DETECTING = 1,      // Detecting devices
        INITIALIZING = 2,   // Initializing
        READY = 3,          // Ready for use
        ERROR = 4           // Error state
    };

    // GPU device information structure
    struct GPUDeviceInfo {
        int deviceCount = 0;                    // Number of devices
        int selectedDevice = -1;                // Selected device ID
        std::string deviceName;                 // Device name
        std::string computeCapability;          // Compute capability version string
        size_t totalMemory = 0;                 // Total memory size (MB)
        size_t availableMemory = 0;             // Available memory size (MB)
        int cudaRuntimeVersion = 0;             // CUDA runtime version
        int cudaDriverVersion = 0;              // CUDA driver version
        bool isInitialized = false;             // Initialization flag
        std::string lastError;                  // Last error message
        int computeCapabilityMajor = 0;         // Compute capability major version
        int computeCapabilityMinor = 0;         // Compute capability minor version
        int multiprocessorCount = 0;            // Number of multiprocessors
        int maxThreadsPerBlock = 0;             // Maximum threads per block
        int warpSize = 0;                       // Warp size
    };

    // ============ Public Interface ============

    // Main initialization entry point for the GPU system
    static bool CheckAndInitializeGPU();

    // Query interface for GPU state
    static bool IsGPUEnabled();
    static GPUState GetGPUState();
    static GPUDeviceInfo GetDeviceInfo();

    // Device information queries
    static std::string GetDeviceName();
    static std::string GetComputeCapability();
    static std::string GetLastError();
    static size_t GetDeviceMemoryMB();

    // GPU Detail information queries
    static int GetComputeCapabilityMajor();
    static int GetComputeCapabilityMinor();
    static int GetMultiprocessorCount();
    static int GetMaxThreadsPerBlock();
    static int GetWarpSize();

    // Resource cleanup interface
    static void CleanupGPU();

    // Health check interface - verify if GPU system works correctly
    static bool PerformHealthCheck();

    // section management
    static int RegisterSection2D(FiberSection2dHybrid* section);
    static void ComputeSection2D(int sectionID, double eps0, double kappa,
        double* N, double* M, double* K11, double* K12, double* K22);
    static bool UnregisterSection2D(int sectionID);

    // 3D section management - parallel to 2D interface
    static int RegisterSection3D(FiberSection3dHybrid* section);
    static void ComputeSection3D(int sectionID, double eps0, double kappa_y, double kappa_z,
        double* N, double* My, double* Mz,
        double* K11, double* K12, double* K13, double* K22, double* K23, double* K33);
    static bool UnregisterSection3D(int sectionID);
    static const std::map<int, GPUSection3DData>& GetRegisteredSections3D();

    // State management for OpenSees integration
    static bool CommitCMUStates(double* d_cmuStatesP, const double* d_cmuStates, int numSecCells, int numCMUs);
    static bool RevertToLastCommitCMUStates(double* d_cmuStates, const double* d_cmuStatesP, int numSecCells, int numCMUs);
    static bool CommitSecCellStrainHistory(double* d_secCellStrainPrevCommitted, const double* d_secCellStrainPrev, int numSecCells);
    static bool RevertSecCellStrainHistory(double* d_secCellStrainPrev, const double* d_secCellStrainPrevCommitted, int numSecCells);
    static void MarkSectionForReinitialization(int sectionID);
    static void ClearSectionInitializationFlag(int sectionID);
    static const std::map<int, GPUSectionData>& GetRegisteredSections();

    // Constant memory management (energy-based model parameters)
    static void UploadDamageParameters(
        double s_c, double s_t,
        double s_friction_pos, double s_friction_neg,
        double s_u_pl_pos, double s_u_pl_neg,
        double p_decay
    );
    static bool IsConstantMemoryInitialized() { return constantMemoryInitialized; }

    // Multi-parameter set management (global memory)
    static void LoadDamageParametersFromFile(int paramSetID, const std::string& filename, int maxCMUs = 1000);
    static std::vector<int> GetLoadedParamSetIDs();
    static bool IsParamSetLoaded(int paramSetID);

private:
    // ============ Singleton Implementation ============
    GPUPreprocessor() = default;
    ~GPUPreprocessor() = default;
    GPUPreprocessor(const GPUPreprocessor&) = delete;
    GPUPreprocessor& operator=(const GPUPreprocessor&) = delete;

    // Get the singleton instance
    static GPUPreprocessor& GetInstance();

    // ============ Private State Management ============

    // Static state variables
    static GPUState currentState;
    static GPUDeviceInfo deviceInfo;
    static bool initializationAttempted;

    // ============ Private Initialization Steps ============

    // Step 1: CUDA environment detection
    static bool DetectCudaEnvironment();

    // Step 2: Enumerate and evaluate GPU devices
    static bool EnumerateAndEvaluateDevices();

    // Step 3: Select the optimal device
    static bool SelectOptimalDevice();

    // Step 4: Create CUDA context
    static bool CreateCudaContext();

    // Step 5: Perform initialization verification tests
    static bool PerformInitializationTests();

    // ============ Utility Functions ============

    // Device capability evaluation
    static int EvaluateDeviceScore(int deviceId);

    // Memory requirement check
    static bool CheckMemoryRequirements(int deviceId);

    // Compute capability validation
    static bool ValidateComputeCapability(int deviceId);

    // State transition management
    static void SetState(GPUState newState);
    static void SetError(GPULogger::GPUErrorCode errorCode, const std::string& details);

    // Reset state and cleanup
    static void ResetState();

	// section management - Updated to match GPUKernels.cu interface exactly

    static std::map<int, GPUSectionData> registeredSections;
    static std::map<int, GPUSection3DData> registeredSections3D;  // 3D section registry
    static int nextSectionID;
    static int nextSection3DID;  // Separate ID counter for 3D sections

    // Section initialization tracking for state management
    static std::set<int> initializedSections;

    // New: constant memory management variables
    static bool constantMemoryInitialized;
    static int maxSupportedCMUs;

    // Multi-parameter set storage (global memory)
    static std::map<int, std::vector<CMUDamageParams>> hostParamSets;  // Host-side storage: paramSetID â†’ 1000 CMUs
    static CMUDamageParams* d_allParamSets;                            // Device-side storage: all parameter sets contiguous
    static int totalAllocatedParamSets;                                // Total number of parameter sets on GPU

    // P1 FIX: paramSetID to array index mapping
    static std::map<int, int> paramSetIDToIndexMap;  // Host-side mapping: paramSetID â†’ contiguous array index
    static int* d_paramSetIDMapping;                  // Device-side mapping: [paramSetID] â†’ array index
};

#endif


