#include "GPUPreprocessor.h"
#include <OPS_Globals.h>
#include "../material/uniaxial/Concrete_gpu.h" 
#include "FiberSection2dHybrid.h"
#include "FiberSection3dHybrid.h"  // 3D section support

#ifdef OPENSEES_GPU_ENABLED
#include <cuda_runtime.h>
#include <cuda.h>

// SoA structure for CMU states (must match GPUKernels.cu definition)
// Energy-based damage-plasticity model with 19 state variables
struct CMUStatesSoA {
    // Original 10 states (float32 for bandwidth efficiency)
    float* d_c;           // Compression damage [totalCMUs]
    float* d_t;           // Tension damage [totalCMUs]
    float* u_pl;          // Plastic strain [totalCMUs]
    float* u_pl_max;      // Maximum plastic strain [totalCMUs]
    float* u_pl_min;      // Minimum plastic strain [totalCMUs]
    float* x_max;         // Maximum strain envelope [totalCMUs]
    float* x_min;         // Minimum strain envelope [totalCMUs]
    float* f_thre_max;    // Maximum force threshold [totalCMUs]
    float* f_thre_min;    // Minimum force threshold [totalCMUs]
    float* F_prev;        // Previous force [totalCMUs]
    // NEW 9 energy states for energy-based damage calculation
    float* W_dissipated_pos;  // Positive dissipated energy [totalCMUs]
    float* W_dissipated_neg;  // Negative dissipated energy [totalCMUs]
    float* W_friction_pos;    // Positive friction energy [totalCMUs]
    float* W_friction_neg;    // Negative friction energy [totalCMUs]
    float* W_plastic_pos;     // Positive plastic energy [totalCMUs]
    float* W_plastic_neg;     // Negative plastic energy [totalCMUs]
    int* energy_direction;    // Energy direction flag [totalCMUs]
    float* f_peak_pos;        // Peak positive force [totalCMUs]
    int* e_state_prev;        // Previous energy state [totalCMUs]
};
#endif

#include <algorithm>
#include <vector>
#include <map>
#include <sstream>
#include <fstream>     // For file I/O
#include <set>         // For CMU initialization tracking

// ============ Static Member Variable Initialization ============
GPUPreprocessor::GPUState GPUPreprocessor::currentState = UNINITIALIZED;
GPUPreprocessor::GPUDeviceInfo GPUPreprocessor::deviceInfo = {};
bool GPUPreprocessor::initializationAttempted = false;

// Section management static variables
std::map<int, GPUSectionData> GPUPreprocessor::registeredSections;
std::map<int, GPUSection3DData> GPUPreprocessor::registeredSections3D;  // 3D section registry
int GPUPreprocessor::nextSectionID = 1;
int GPUPreprocessor::nextSection3DID = 1000;  // Start from 1000 to avoid ID conflicts with 2D
std::set<int> GPUPreprocessor::initializedSections;

// ============ Helper Functions for SoA Memory Management ============

#ifdef OPENSEES_GPU_ENABLED
// Helper function: Allocate SoA arrays for CMU states (2D sections) - Energy-based model (double precision)
static bool AllocateSoAStates(GPUSectionData& sectionData) {
    size_t totalCMUs = static_cast<size_t>(sectionData.numSecCells) * static_cast<size_t>(sectionData.numCMUs);
    size_t floatStateSize = totalCMUs * sizeof(float);    // 17 float32 arrays
    size_t intStateSize = totalCMUs * sizeof(int);        // 2 int arrays

    try {
        cudaError_t err;

        // Allocate 10 original trial state arrays (double precision)
        err = cudaMalloc(&sectionData.d_cmuStates_d_c, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_d_c");
        err = cudaMalloc(&sectionData.d_cmuStates_d_t, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_d_t");
        err = cudaMalloc(&sectionData.d_cmuStates_u_pl, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_u_pl");
        err = cudaMalloc(&sectionData.d_cmuStates_u_pl_max, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_u_pl_max");
        err = cudaMalloc(&sectionData.d_cmuStates_u_pl_min, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_u_pl_min");
        err = cudaMalloc(&sectionData.d_cmuStates_x_max, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_x_max");
        err = cudaMalloc(&sectionData.d_cmuStates_x_min, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_x_min");
        err = cudaMalloc(&sectionData.d_cmuStates_f_thre_max, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_f_thre_max");
        err = cudaMalloc(&sectionData.d_cmuStates_f_thre_min, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_f_thre_min");
        err = cudaMalloc(&sectionData.d_cmuStates_F_prev, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_F_prev");

        // Allocate 7 NEW double energy trial state arrays
        err = cudaMalloc(&sectionData.d_cmuStates_W_dissipated_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_W_dissipated_pos");
        err = cudaMalloc(&sectionData.d_cmuStates_W_dissipated_neg, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_W_dissipated_neg");
        err = cudaMalloc(&sectionData.d_cmuStates_W_friction_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_W_friction_pos");
        err = cudaMalloc(&sectionData.d_cmuStates_W_friction_neg, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_W_friction_neg");
        err = cudaMalloc(&sectionData.d_cmuStates_W_plastic_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_W_plastic_pos");
        err = cudaMalloc(&sectionData.d_cmuStates_W_plastic_neg, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_W_plastic_neg");
        err = cudaMalloc(&sectionData.d_cmuStates_f_peak_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_f_peak_pos");

        // Allocate 2 NEW int energy trial state arrays
        err = cudaMalloc(&sectionData.d_cmuStates_energy_direction, intStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_energy_direction");
        err = cudaMalloc(&sectionData.d_cmuStates_e_state_prev, intStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_e_state_prev");

        // Allocate 10 original committed state arrays (double precision)
        err = cudaMalloc(&sectionData.d_cmuStatesP_d_c, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_d_c");
        err = cudaMalloc(&sectionData.d_cmuStatesP_d_t, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_d_t");
        err = cudaMalloc(&sectionData.d_cmuStatesP_u_pl, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_u_pl");
        err = cudaMalloc(&sectionData.d_cmuStatesP_u_pl_max, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_u_pl_max");
        err = cudaMalloc(&sectionData.d_cmuStatesP_u_pl_min, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_u_pl_min");
        err = cudaMalloc(&sectionData.d_cmuStatesP_x_max, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_x_max");
        err = cudaMalloc(&sectionData.d_cmuStatesP_x_min, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_x_min");
        err = cudaMalloc(&sectionData.d_cmuStatesP_f_thre_max, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_f_thre_max");
        err = cudaMalloc(&sectionData.d_cmuStatesP_f_thre_min, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_f_thre_min");
        err = cudaMalloc(&sectionData.d_cmuStatesP_F_prev, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_F_prev");

        // Allocate 7 NEW double energy committed state arrays
        err = cudaMalloc(&sectionData.d_cmuStatesP_W_dissipated_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_W_dissipated_pos");
        err = cudaMalloc(&sectionData.d_cmuStatesP_W_dissipated_neg, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_W_dissipated_neg");
        err = cudaMalloc(&sectionData.d_cmuStatesP_W_friction_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_W_friction_pos");
        err = cudaMalloc(&sectionData.d_cmuStatesP_W_friction_neg, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_W_friction_neg");
        err = cudaMalloc(&sectionData.d_cmuStatesP_W_plastic_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_W_plastic_pos");
        err = cudaMalloc(&sectionData.d_cmuStatesP_W_plastic_neg, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_W_plastic_neg");
        err = cudaMalloc(&sectionData.d_cmuStatesP_f_peak_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_f_peak_pos");

        // Allocate 2 NEW int energy committed state arrays
        err = cudaMalloc(&sectionData.d_cmuStatesP_energy_direction, intStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_energy_direction");
        err = cudaMalloc(&sectionData.d_cmuStatesP_e_state_prev, intStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_e_state_prev");

        // Initialize all 17 float trial arrays to zero
        cudaMemset(sectionData.d_cmuStates_d_c, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_d_t, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_u_pl, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_u_pl_max, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_u_pl_min, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_x_max, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_x_min, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_f_thre_max, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_f_thre_min, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_F_prev, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_W_dissipated_pos, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_W_dissipated_neg, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_W_friction_pos, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_W_friction_neg, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_W_plastic_pos, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_W_plastic_neg, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_f_peak_pos, 0, floatStateSize);

        // Initialize 2 int trial arrays
        cudaMemset(sectionData.d_cmuStates_energy_direction, 0, intStateSize);
        cudaMemset(sectionData.d_cmuStates_e_state_prev, 0, intStateSize);

        // Initialize all 17 float committed arrays to zero
        cudaMemset(sectionData.d_cmuStatesP_d_c, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_d_t, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_u_pl, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_u_pl_max, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_u_pl_min, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_x_max, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_x_min, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_f_thre_max, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_f_thre_min, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_F_prev, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_W_dissipated_pos, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_W_dissipated_neg, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_W_friction_pos, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_W_friction_neg, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_W_plastic_pos, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_W_plastic_neg, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_f_peak_pos, 0, floatStateSize);

        // Initialize 2 int committed arrays
        cudaMemset(sectionData.d_cmuStatesP_energy_direction, 0, intStateSize);
        cudaMemset(sectionData.d_cmuStatesP_e_state_prev, 0, intStateSize);

        return true;
    }
    catch (const std::exception& e) {
        // Cleanup on failure - free all successfully allocated arrays
        // Original 10 trial arrays
        if (sectionData.d_cmuStates_d_c) cudaFree(sectionData.d_cmuStates_d_c);
        if (sectionData.d_cmuStates_d_t) cudaFree(sectionData.d_cmuStates_d_t);
        if (sectionData.d_cmuStates_u_pl) cudaFree(sectionData.d_cmuStates_u_pl);
        if (sectionData.d_cmuStates_u_pl_max) cudaFree(sectionData.d_cmuStates_u_pl_max);
        if (sectionData.d_cmuStates_u_pl_min) cudaFree(sectionData.d_cmuStates_u_pl_min);
        if (sectionData.d_cmuStates_x_max) cudaFree(sectionData.d_cmuStates_x_max);
        if (sectionData.d_cmuStates_x_min) cudaFree(sectionData.d_cmuStates_x_min);
        if (sectionData.d_cmuStates_f_thre_max) cudaFree(sectionData.d_cmuStates_f_thre_max);
        if (sectionData.d_cmuStates_f_thre_min) cudaFree(sectionData.d_cmuStates_f_thre_min);
        if (sectionData.d_cmuStates_F_prev) cudaFree(sectionData.d_cmuStates_F_prev);
        // NEW 9 trial energy arrays
        if (sectionData.d_cmuStates_W_dissipated_pos) cudaFree(sectionData.d_cmuStates_W_dissipated_pos);
        if (sectionData.d_cmuStates_W_dissipated_neg) cudaFree(sectionData.d_cmuStates_W_dissipated_neg);
        if (sectionData.d_cmuStates_W_friction_pos) cudaFree(sectionData.d_cmuStates_W_friction_pos);
        if (sectionData.d_cmuStates_W_friction_neg) cudaFree(sectionData.d_cmuStates_W_friction_neg);
        if (sectionData.d_cmuStates_W_plastic_pos) cudaFree(sectionData.d_cmuStates_W_plastic_pos);
        if (sectionData.d_cmuStates_W_plastic_neg) cudaFree(sectionData.d_cmuStates_W_plastic_neg);
        if (sectionData.d_cmuStates_energy_direction) cudaFree(sectionData.d_cmuStates_energy_direction);
        if (sectionData.d_cmuStates_f_peak_pos) cudaFree(sectionData.d_cmuStates_f_peak_pos);
        if (sectionData.d_cmuStates_e_state_prev) cudaFree(sectionData.d_cmuStates_e_state_prev);

        // Original 10 committed arrays
        if (sectionData.d_cmuStatesP_d_c) cudaFree(sectionData.d_cmuStatesP_d_c);
        if (sectionData.d_cmuStatesP_d_t) cudaFree(sectionData.d_cmuStatesP_d_t);
        if (sectionData.d_cmuStatesP_u_pl) cudaFree(sectionData.d_cmuStatesP_u_pl);
        if (sectionData.d_cmuStatesP_u_pl_max) cudaFree(sectionData.d_cmuStatesP_u_pl_max);
        if (sectionData.d_cmuStatesP_u_pl_min) cudaFree(sectionData.d_cmuStatesP_u_pl_min);
        if (sectionData.d_cmuStatesP_x_max) cudaFree(sectionData.d_cmuStatesP_x_max);
        if (sectionData.d_cmuStatesP_x_min) cudaFree(sectionData.d_cmuStatesP_x_min);
        if (sectionData.d_cmuStatesP_f_thre_max) cudaFree(sectionData.d_cmuStatesP_f_thre_max);
        if (sectionData.d_cmuStatesP_f_thre_min) cudaFree(sectionData.d_cmuStatesP_f_thre_min);
        if (sectionData.d_cmuStatesP_F_prev) cudaFree(sectionData.d_cmuStatesP_F_prev);
        // NEW 9 committed energy arrays
        if (sectionData.d_cmuStatesP_W_dissipated_pos) cudaFree(sectionData.d_cmuStatesP_W_dissipated_pos);
        if (sectionData.d_cmuStatesP_W_dissipated_neg) cudaFree(sectionData.d_cmuStatesP_W_dissipated_neg);
        if (sectionData.d_cmuStatesP_W_friction_pos) cudaFree(sectionData.d_cmuStatesP_W_friction_pos);
        if (sectionData.d_cmuStatesP_W_friction_neg) cudaFree(sectionData.d_cmuStatesP_W_friction_neg);
        if (sectionData.d_cmuStatesP_W_plastic_pos) cudaFree(sectionData.d_cmuStatesP_W_plastic_pos);
        if (sectionData.d_cmuStatesP_W_plastic_neg) cudaFree(sectionData.d_cmuStatesP_W_plastic_neg);
        if (sectionData.d_cmuStatesP_energy_direction) cudaFree(sectionData.d_cmuStatesP_energy_direction);
        if (sectionData.d_cmuStatesP_f_peak_pos) cudaFree(sectionData.d_cmuStatesP_f_peak_pos);
        if (sectionData.d_cmuStatesP_e_state_prev) cudaFree(sectionData.d_cmuStatesP_e_state_prev);

        GPULogger::Error("AllocateSoAStates", std::string("SoA allocation failed: ") + e.what());
        return false;
    }
}

// Helper function: Free SoA arrays for CMU states (2D sections)
static void FreeSoAStates(GPUSectionData& sectionData) {
    // Free trial states
    if (sectionData.d_cmuStates_d_c) { cudaFree(sectionData.d_cmuStates_d_c); sectionData.d_cmuStates_d_c = nullptr; }
    if (sectionData.d_cmuStates_d_t) { cudaFree(sectionData.d_cmuStates_d_t); sectionData.d_cmuStates_d_t = nullptr; }
    if (sectionData.d_cmuStates_u_pl) { cudaFree(sectionData.d_cmuStates_u_pl); sectionData.d_cmuStates_u_pl = nullptr; }
    if (sectionData.d_cmuStates_u_pl_max) { cudaFree(sectionData.d_cmuStates_u_pl_max); sectionData.d_cmuStates_u_pl_max = nullptr; }
    if (sectionData.d_cmuStates_u_pl_min) { cudaFree(sectionData.d_cmuStates_u_pl_min); sectionData.d_cmuStates_u_pl_min = nullptr; }
    if (sectionData.d_cmuStates_x_max) { cudaFree(sectionData.d_cmuStates_x_max); sectionData.d_cmuStates_x_max = nullptr; }
    if (sectionData.d_cmuStates_x_min) { cudaFree(sectionData.d_cmuStates_x_min); sectionData.d_cmuStates_x_min = nullptr; }
    if (sectionData.d_cmuStates_f_thre_max) { cudaFree(sectionData.d_cmuStates_f_thre_max); sectionData.d_cmuStates_f_thre_max = nullptr; }
    if (sectionData.d_cmuStates_f_thre_min) { cudaFree(sectionData.d_cmuStates_f_thre_min); sectionData.d_cmuStates_f_thre_min = nullptr; }
    if (sectionData.d_cmuStates_F_prev) { cudaFree(sectionData.d_cmuStates_F_prev); sectionData.d_cmuStates_F_prev = nullptr; }

    // Free committed states
    if (sectionData.d_cmuStatesP_d_c) { cudaFree(sectionData.d_cmuStatesP_d_c); sectionData.d_cmuStatesP_d_c = nullptr; }
    if (sectionData.d_cmuStatesP_d_t) { cudaFree(sectionData.d_cmuStatesP_d_t); sectionData.d_cmuStatesP_d_t = nullptr; }
    if (sectionData.d_cmuStatesP_u_pl) { cudaFree(sectionData.d_cmuStatesP_u_pl); sectionData.d_cmuStatesP_u_pl = nullptr; }
    if (sectionData.d_cmuStatesP_u_pl_max) { cudaFree(sectionData.d_cmuStatesP_u_pl_max); sectionData.d_cmuStatesP_u_pl_max = nullptr; }
    if (sectionData.d_cmuStatesP_u_pl_min) { cudaFree(sectionData.d_cmuStatesP_u_pl_min); sectionData.d_cmuStatesP_u_pl_min = nullptr; }
    if (sectionData.d_cmuStatesP_x_max) { cudaFree(sectionData.d_cmuStatesP_x_max); sectionData.d_cmuStatesP_x_max = nullptr; }
    if (sectionData.d_cmuStatesP_x_min) { cudaFree(sectionData.d_cmuStatesP_x_min); sectionData.d_cmuStatesP_x_min = nullptr; }
    if (sectionData.d_cmuStatesP_f_thre_max) { cudaFree(sectionData.d_cmuStatesP_f_thre_max); sectionData.d_cmuStatesP_f_thre_max = nullptr; }
    if (sectionData.d_cmuStatesP_f_thre_min) { cudaFree(sectionData.d_cmuStatesP_f_thre_min); sectionData.d_cmuStatesP_f_thre_min = nullptr; }
    if (sectionData.d_cmuStatesP_F_prev) { cudaFree(sectionData.d_cmuStatesP_F_prev); sectionData.d_cmuStatesP_F_prev = nullptr; }
}

// Helper function: Allocate SoA arrays for 3D sections (same structure as 2D, double precision)
// Energy-based model: 19 trial + 19 committed = 38 state arrays (17 double + 2 int each)
static bool AllocateSoAStates3D(GPUSection3DData& sectionData) {
    size_t totalCMUs = static_cast<size_t>(sectionData.numSecCells) * static_cast<size_t>(sectionData.numCMUs);
    size_t floatStateSize = totalCMUs * sizeof(float);
    size_t intStateSize = totalCMUs * sizeof(int);

    try {
        // Allocate 10 original double trial state arrays
        cudaError_t err;
        err = cudaMalloc(&sectionData.d_cmuStates_d_c, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_d_c");
        err = cudaMalloc(&sectionData.d_cmuStates_d_t, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_d_t");
        err = cudaMalloc(&sectionData.d_cmuStates_u_pl, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_u_pl");
        err = cudaMalloc(&sectionData.d_cmuStates_u_pl_max, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_u_pl_max");
        err = cudaMalloc(&sectionData.d_cmuStates_u_pl_min, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_u_pl_min");
        err = cudaMalloc(&sectionData.d_cmuStates_x_max, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_x_max");
        err = cudaMalloc(&sectionData.d_cmuStates_x_min, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_x_min");
        err = cudaMalloc(&sectionData.d_cmuStates_f_thre_max, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_f_thre_max");
        err = cudaMalloc(&sectionData.d_cmuStates_f_thre_min, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_f_thre_min");
        err = cudaMalloc(&sectionData.d_cmuStates_F_prev, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_F_prev");

        // Allocate 7 NEW double energy trial state arrays
        err = cudaMalloc(&sectionData.d_cmuStates_W_dissipated_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_W_dissipated_pos");
        err = cudaMalloc(&sectionData.d_cmuStates_W_dissipated_neg, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_W_dissipated_neg");
        err = cudaMalloc(&sectionData.d_cmuStates_W_friction_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_W_friction_pos");
        err = cudaMalloc(&sectionData.d_cmuStates_W_friction_neg, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_W_friction_neg");
        err = cudaMalloc(&sectionData.d_cmuStates_W_plastic_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_W_plastic_pos");
        err = cudaMalloc(&sectionData.d_cmuStates_W_plastic_neg, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_W_plastic_neg");
        err = cudaMalloc(&sectionData.d_cmuStates_f_peak_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_f_peak_pos");

        // Allocate 2 NEW int energy trial state arrays
        err = cudaMalloc(&sectionData.d_cmuStates_energy_direction, intStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_energy_direction");
        err = cudaMalloc(&sectionData.d_cmuStates_e_state_prev, intStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStates_e_state_prev");

        // Allocate 10 original committed state arrays (double precision)
        err = cudaMalloc(&sectionData.d_cmuStatesP_d_c, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_d_c");
        err = cudaMalloc(&sectionData.d_cmuStatesP_d_t, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_d_t");
        err = cudaMalloc(&sectionData.d_cmuStatesP_u_pl, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_u_pl");
        err = cudaMalloc(&sectionData.d_cmuStatesP_u_pl_max, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_u_pl_max");
        err = cudaMalloc(&sectionData.d_cmuStatesP_u_pl_min, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_u_pl_min");
        err = cudaMalloc(&sectionData.d_cmuStatesP_x_max, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_x_max");
        err = cudaMalloc(&sectionData.d_cmuStatesP_x_min, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_x_min");
        err = cudaMalloc(&sectionData.d_cmuStatesP_f_thre_max, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_f_thre_max");
        err = cudaMalloc(&sectionData.d_cmuStatesP_f_thre_min, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_f_thre_min");
        err = cudaMalloc(&sectionData.d_cmuStatesP_F_prev, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_F_prev");

        // Allocate 7 NEW double energy committed state arrays
        err = cudaMalloc(&sectionData.d_cmuStatesP_W_dissipated_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_W_dissipated_pos");
        err = cudaMalloc(&sectionData.d_cmuStatesP_W_dissipated_neg, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_W_dissipated_neg");
        err = cudaMalloc(&sectionData.d_cmuStatesP_W_friction_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_W_friction_pos");
        err = cudaMalloc(&sectionData.d_cmuStatesP_W_friction_neg, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_W_friction_neg");
        err = cudaMalloc(&sectionData.d_cmuStatesP_W_plastic_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_W_plastic_pos");
        err = cudaMalloc(&sectionData.d_cmuStatesP_W_plastic_neg, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_W_plastic_neg");
        err = cudaMalloc(&sectionData.d_cmuStatesP_f_peak_pos, floatStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_f_peak_pos");

        // Allocate 2 NEW int energy committed state arrays
        err = cudaMalloc(&sectionData.d_cmuStatesP_energy_direction, intStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_energy_direction");
        err = cudaMalloc(&sectionData.d_cmuStatesP_e_state_prev, intStateSize);
        if (err != cudaSuccess) throw std::runtime_error("Failed to allocate d_cmuStatesP_e_state_prev");

        // Initialize all 17 float trial arrays to zero
        cudaMemset(sectionData.d_cmuStates_d_c, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_d_t, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_u_pl, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_u_pl_max, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_u_pl_min, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_x_max, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_x_min, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_f_thre_max, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_f_thre_min, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_F_prev, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_W_dissipated_pos, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_W_dissipated_neg, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_W_friction_pos, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_W_friction_neg, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_W_plastic_pos, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_W_plastic_neg, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStates_f_peak_pos, 0, floatStateSize);

        // Initialize 2 int trial arrays
        cudaMemset(sectionData.d_cmuStates_energy_direction, 0, intStateSize);
        cudaMemset(sectionData.d_cmuStates_e_state_prev, 0, intStateSize);

        // Initialize all 17 float committed arrays to zero
        cudaMemset(sectionData.d_cmuStatesP_d_c, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_d_t, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_u_pl, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_u_pl_max, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_u_pl_min, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_x_max, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_x_min, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_f_thre_max, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_f_thre_min, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_F_prev, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_W_dissipated_pos, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_W_dissipated_neg, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_W_friction_pos, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_W_friction_neg, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_W_plastic_pos, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_W_plastic_neg, 0, floatStateSize);
        cudaMemset(sectionData.d_cmuStatesP_f_peak_pos, 0, floatStateSize);

        // Initialize 2 int committed arrays
        cudaMemset(sectionData.d_cmuStatesP_energy_direction, 0, intStateSize);
        cudaMemset(sectionData.d_cmuStatesP_e_state_prev, 0, intStateSize);

        return true;
    }
    catch (const std::exception& e) {
        // Cleanup on failure - free all successfully allocated arrays
        // Original 10 trial arrays
        if (sectionData.d_cmuStates_d_c) cudaFree(sectionData.d_cmuStates_d_c);
        if (sectionData.d_cmuStates_d_t) cudaFree(sectionData.d_cmuStates_d_t);
        if (sectionData.d_cmuStates_u_pl) cudaFree(sectionData.d_cmuStates_u_pl);
        if (sectionData.d_cmuStates_u_pl_max) cudaFree(sectionData.d_cmuStates_u_pl_max);
        if (sectionData.d_cmuStates_u_pl_min) cudaFree(sectionData.d_cmuStates_u_pl_min);
        if (sectionData.d_cmuStates_x_max) cudaFree(sectionData.d_cmuStates_x_max);
        if (sectionData.d_cmuStates_x_min) cudaFree(sectionData.d_cmuStates_x_min);
        if (sectionData.d_cmuStates_f_thre_max) cudaFree(sectionData.d_cmuStates_f_thre_max);
        if (sectionData.d_cmuStates_f_thre_min) cudaFree(sectionData.d_cmuStates_f_thre_min);
        if (sectionData.d_cmuStates_F_prev) cudaFree(sectionData.d_cmuStates_F_prev);
        // NEW 7 float energy trial arrays
        if (sectionData.d_cmuStates_W_dissipated_pos) cudaFree(sectionData.d_cmuStates_W_dissipated_pos);
        if (sectionData.d_cmuStates_W_dissipated_neg) cudaFree(sectionData.d_cmuStates_W_dissipated_neg);
        if (sectionData.d_cmuStates_W_friction_pos) cudaFree(sectionData.d_cmuStates_W_friction_pos);
        if (sectionData.d_cmuStates_W_friction_neg) cudaFree(sectionData.d_cmuStates_W_friction_neg);
        if (sectionData.d_cmuStates_W_plastic_pos) cudaFree(sectionData.d_cmuStates_W_plastic_pos);
        if (sectionData.d_cmuStates_W_plastic_neg) cudaFree(sectionData.d_cmuStates_W_plastic_neg);
        if (sectionData.d_cmuStates_f_peak_pos) cudaFree(sectionData.d_cmuStates_f_peak_pos);
        // NEW 2 int energy trial arrays
        if (sectionData.d_cmuStates_energy_direction) cudaFree(sectionData.d_cmuStates_energy_direction);
        if (sectionData.d_cmuStates_e_state_prev) cudaFree(sectionData.d_cmuStates_e_state_prev);
        // Original 10 committed arrays
        if (sectionData.d_cmuStatesP_d_c) cudaFree(sectionData.d_cmuStatesP_d_c);
        if (sectionData.d_cmuStatesP_d_t) cudaFree(sectionData.d_cmuStatesP_d_t);
        if (sectionData.d_cmuStatesP_u_pl) cudaFree(sectionData.d_cmuStatesP_u_pl);
        if (sectionData.d_cmuStatesP_u_pl_max) cudaFree(sectionData.d_cmuStatesP_u_pl_max);
        if (sectionData.d_cmuStatesP_u_pl_min) cudaFree(sectionData.d_cmuStatesP_u_pl_min);
        if (sectionData.d_cmuStatesP_x_max) cudaFree(sectionData.d_cmuStatesP_x_max);
        if (sectionData.d_cmuStatesP_x_min) cudaFree(sectionData.d_cmuStatesP_x_min);
        if (sectionData.d_cmuStatesP_f_thre_max) cudaFree(sectionData.d_cmuStatesP_f_thre_max);
        if (sectionData.d_cmuStatesP_f_thre_min) cudaFree(sectionData.d_cmuStatesP_f_thre_min);
        if (sectionData.d_cmuStatesP_F_prev) cudaFree(sectionData.d_cmuStatesP_F_prev);
        // NEW 7 float energy committed arrays
        if (sectionData.d_cmuStatesP_W_dissipated_pos) cudaFree(sectionData.d_cmuStatesP_W_dissipated_pos);
        if (sectionData.d_cmuStatesP_W_dissipated_neg) cudaFree(sectionData.d_cmuStatesP_W_dissipated_neg);
        if (sectionData.d_cmuStatesP_W_friction_pos) cudaFree(sectionData.d_cmuStatesP_W_friction_pos);
        if (sectionData.d_cmuStatesP_W_friction_neg) cudaFree(sectionData.d_cmuStatesP_W_friction_neg);
        if (sectionData.d_cmuStatesP_W_plastic_pos) cudaFree(sectionData.d_cmuStatesP_W_plastic_pos);
        if (sectionData.d_cmuStatesP_W_plastic_neg) cudaFree(sectionData.d_cmuStatesP_W_plastic_neg);
        if (sectionData.d_cmuStatesP_f_peak_pos) cudaFree(sectionData.d_cmuStatesP_f_peak_pos);
        // NEW 2 int energy committed arrays
        if (sectionData.d_cmuStatesP_energy_direction) cudaFree(sectionData.d_cmuStatesP_energy_direction);
        if (sectionData.d_cmuStatesP_e_state_prev) cudaFree(sectionData.d_cmuStatesP_e_state_prev);

        GPULogger::Error("AllocateSoAStates3D", std::string("SoA allocation failed: ") + e.what());
        return false;
    }
}

// Helper function: Free SoA arrays for 3D sections
// Energy-based model: 19 trial + 19 committed = 38 state arrays
static void FreeSoAStates3D(GPUSection3DData& sectionData) {
    // Free original 10 trial states
    if (sectionData.d_cmuStates_d_c) { cudaFree(sectionData.d_cmuStates_d_c); sectionData.d_cmuStates_d_c = nullptr; }
    if (sectionData.d_cmuStates_d_t) { cudaFree(sectionData.d_cmuStates_d_t); sectionData.d_cmuStates_d_t = nullptr; }
    if (sectionData.d_cmuStates_u_pl) { cudaFree(sectionData.d_cmuStates_u_pl); sectionData.d_cmuStates_u_pl = nullptr; }
    if (sectionData.d_cmuStates_u_pl_max) { cudaFree(sectionData.d_cmuStates_u_pl_max); sectionData.d_cmuStates_u_pl_max = nullptr; }
    if (sectionData.d_cmuStates_u_pl_min) { cudaFree(sectionData.d_cmuStates_u_pl_min); sectionData.d_cmuStates_u_pl_min = nullptr; }
    if (sectionData.d_cmuStates_x_max) { cudaFree(sectionData.d_cmuStates_x_max); sectionData.d_cmuStates_x_max = nullptr; }
    if (sectionData.d_cmuStates_x_min) { cudaFree(sectionData.d_cmuStates_x_min); sectionData.d_cmuStates_x_min = nullptr; }
    if (sectionData.d_cmuStates_f_thre_max) { cudaFree(sectionData.d_cmuStates_f_thre_max); sectionData.d_cmuStates_f_thre_max = nullptr; }
    if (sectionData.d_cmuStates_f_thre_min) { cudaFree(sectionData.d_cmuStates_f_thre_min); sectionData.d_cmuStates_f_thre_min = nullptr; }
    if (sectionData.d_cmuStates_F_prev) { cudaFree(sectionData.d_cmuStates_F_prev); sectionData.d_cmuStates_F_prev = nullptr; }
    // Free NEW 7 float energy trial states
    if (sectionData.d_cmuStates_W_dissipated_pos) { cudaFree(sectionData.d_cmuStates_W_dissipated_pos); sectionData.d_cmuStates_W_dissipated_pos = nullptr; }
    if (sectionData.d_cmuStates_W_dissipated_neg) { cudaFree(sectionData.d_cmuStates_W_dissipated_neg); sectionData.d_cmuStates_W_dissipated_neg = nullptr; }
    if (sectionData.d_cmuStates_W_friction_pos) { cudaFree(sectionData.d_cmuStates_W_friction_pos); sectionData.d_cmuStates_W_friction_pos = nullptr; }
    if (sectionData.d_cmuStates_W_friction_neg) { cudaFree(sectionData.d_cmuStates_W_friction_neg); sectionData.d_cmuStates_W_friction_neg = nullptr; }
    if (sectionData.d_cmuStates_W_plastic_pos) { cudaFree(sectionData.d_cmuStates_W_plastic_pos); sectionData.d_cmuStates_W_plastic_pos = nullptr; }
    if (sectionData.d_cmuStates_W_plastic_neg) { cudaFree(sectionData.d_cmuStates_W_plastic_neg); sectionData.d_cmuStates_W_plastic_neg = nullptr; }
    if (sectionData.d_cmuStates_f_peak_pos) { cudaFree(sectionData.d_cmuStates_f_peak_pos); sectionData.d_cmuStates_f_peak_pos = nullptr; }
    // Free NEW 2 int energy trial states
    if (sectionData.d_cmuStates_energy_direction) { cudaFree(sectionData.d_cmuStates_energy_direction); sectionData.d_cmuStates_energy_direction = nullptr; }
    if (sectionData.d_cmuStates_e_state_prev) { cudaFree(sectionData.d_cmuStates_e_state_prev); sectionData.d_cmuStates_e_state_prev = nullptr; }

    // Free original 10 committed states
    if (sectionData.d_cmuStatesP_d_c) { cudaFree(sectionData.d_cmuStatesP_d_c); sectionData.d_cmuStatesP_d_c = nullptr; }
    if (sectionData.d_cmuStatesP_d_t) { cudaFree(sectionData.d_cmuStatesP_d_t); sectionData.d_cmuStatesP_d_t = nullptr; }
    if (sectionData.d_cmuStatesP_u_pl) { cudaFree(sectionData.d_cmuStatesP_u_pl); sectionData.d_cmuStatesP_u_pl = nullptr; }
    if (sectionData.d_cmuStatesP_u_pl_max) { cudaFree(sectionData.d_cmuStatesP_u_pl_max); sectionData.d_cmuStatesP_u_pl_max = nullptr; }
    if (sectionData.d_cmuStatesP_u_pl_min) { cudaFree(sectionData.d_cmuStatesP_u_pl_min); sectionData.d_cmuStatesP_u_pl_min = nullptr; }
    if (sectionData.d_cmuStatesP_x_max) { cudaFree(sectionData.d_cmuStatesP_x_max); sectionData.d_cmuStatesP_x_max = nullptr; }
    if (sectionData.d_cmuStatesP_x_min) { cudaFree(sectionData.d_cmuStatesP_x_min); sectionData.d_cmuStatesP_x_min = nullptr; }
    if (sectionData.d_cmuStatesP_f_thre_max) { cudaFree(sectionData.d_cmuStatesP_f_thre_max); sectionData.d_cmuStatesP_f_thre_max = nullptr; }
    if (sectionData.d_cmuStatesP_f_thre_min) { cudaFree(sectionData.d_cmuStatesP_f_thre_min); sectionData.d_cmuStatesP_f_thre_min = nullptr; }
    if (sectionData.d_cmuStatesP_F_prev) { cudaFree(sectionData.d_cmuStatesP_F_prev); sectionData.d_cmuStatesP_F_prev = nullptr; }
    // Free NEW 7 float energy committed states
    if (sectionData.d_cmuStatesP_W_dissipated_pos) { cudaFree(sectionData.d_cmuStatesP_W_dissipated_pos); sectionData.d_cmuStatesP_W_dissipated_pos = nullptr; }
    if (sectionData.d_cmuStatesP_W_dissipated_neg) { cudaFree(sectionData.d_cmuStatesP_W_dissipated_neg); sectionData.d_cmuStatesP_W_dissipated_neg = nullptr; }
    if (sectionData.d_cmuStatesP_W_friction_pos) { cudaFree(sectionData.d_cmuStatesP_W_friction_pos); sectionData.d_cmuStatesP_W_friction_pos = nullptr; }
    if (sectionData.d_cmuStatesP_W_friction_neg) { cudaFree(sectionData.d_cmuStatesP_W_friction_neg); sectionData.d_cmuStatesP_W_friction_neg = nullptr; }
    if (sectionData.d_cmuStatesP_W_plastic_pos) { cudaFree(sectionData.d_cmuStatesP_W_plastic_pos); sectionData.d_cmuStatesP_W_plastic_pos = nullptr; }
    if (sectionData.d_cmuStatesP_W_plastic_neg) { cudaFree(sectionData.d_cmuStatesP_W_plastic_neg); sectionData.d_cmuStatesP_W_plastic_neg = nullptr; }
    if (sectionData.d_cmuStatesP_f_peak_pos) { cudaFree(sectionData.d_cmuStatesP_f_peak_pos); sectionData.d_cmuStatesP_f_peak_pos = nullptr; }
    // Free NEW 2 int energy committed states
    if (sectionData.d_cmuStatesP_energy_direction) { cudaFree(sectionData.d_cmuStatesP_energy_direction); sectionData.d_cmuStatesP_energy_direction = nullptr; }
    if (sectionData.d_cmuStatesP_e_state_prev) { cudaFree(sectionData.d_cmuStatesP_e_state_prev); sectionData.d_cmuStatesP_e_state_prev = nullptr; }
}
#endif // OPENSEES_GPU_ENABLED

// Constant memory management static variables
bool GPUPreprocessor::constantMemoryInitialized = false;
int GPUPreprocessor::maxSupportedCMUs = 0;

// Multi-parameter set storage static variables
std::map<int, std::vector<CMUDamageParams>> GPUPreprocessor::hostParamSets;
CMUDamageParams* GPUPreprocessor::d_allParamSets = nullptr;
int GPUPreprocessor::totalAllocatedParamSets = 0;

// P1 FIX: paramSetID to array index mapping static variables
std::map<int, int> GPUPreprocessor::paramSetIDToIndexMap;
int* GPUPreprocessor::d_paramSetIDMapping = nullptr;

// ============ Main Public Interface Implementation ============

bool GPUPreprocessor::CheckAndInitializeGPU() {
    GPULogger::Info("GPUPreprocessor", "Starting GPU system initialization process");

    // Prevent repeated initialization
    if (initializationAttempted) {
        if (currentState == READY) {
            GPULogger::Info("GPUPreprocessor", "GPU system is already initialized");
            return true;
        }
        else if (currentState == ERROR) {
            GPULogger::Warning("GPUPreprocessor", "Previous GPU initialization failed, retrying");
            ResetState();
        }
    }

    initializationAttempted = true;

    // Five-step initialization process
    try {
        // Step 1: CUDA environment detection
        SetState(DETECTING);
        if (!DetectCudaEnvironment()) {
            SetError(GPULogger::GPU_ERROR_CUDA_RUNTIME, "CUDA environment detection failed");
            return false;
        }
        GPULogger::Info("GPUPreprocessor", "Step 1: CUDA environment detection successful");

        // Step 2: Device enumeration and evaluation
        if (!EnumerateAndEvaluateDevices()) {
            SetError(GPULogger::GPU_ERROR_NO_DEVICE, "GPU device enumeration failed");
            return false;
        }
        GPULogger::Info("GPUPreprocessor", "Step 2: GPU device enumeration successful");

        // Step 3: Select optimal device
        SetState(INITIALIZING);
        if (!SelectOptimalDevice()) {
            SetError(GPULogger::GPU_ERROR_COMPUTE_CAPABILITY, "No suitable GPU device found");
            return false;
        }
        GPULogger::Info("GPUPreprocessor", "Step 3: Optimal device selection complete");

        // Step 4: Create CUDA context
        if (!CreateCudaContext()) {
            SetError(GPULogger::GPU_ERROR_CONTEXT_CREATION, "CUDA context creation failed");
            return false;
        }
        GPULogger::Info("GPUPreprocessor", "Step 4: CUDA context created successfully");

        // Step 5: Initialization verification tests
        if (!PerformInitializationTests()) {
            SetError(GPULogger::GPU_ERROR_KERNEL_COMPILATION, "GPU functional verification failed");
            return false;
        }
        GPULogger::Info("GPUPreprocessor", "Step 5: GPU functional verification passed");

        // Initialization successful
        SetState(READY);
        deviceInfo.isInitialized = true;

        GPULogger::Info("GPUPreprocessor", "GPU system initialization completed successfully");
        GPULogger::Info("GPUPreprocessor", "Device name: " + deviceInfo.deviceName);
        GPULogger::Info("GPUPreprocessor", "Compute capability: " + deviceInfo.computeCapability);
        GPULogger::Info("GPUPreprocessor", "Available memory: " + std::to_string(deviceInfo.availableMemory) + " MB");

        return true;

    }
    catch (const std::exception& e) {
        SetError(GPULogger::GPU_ERROR_UNKNOWN, std::string("Exception: ") + e.what());
        return false;
    }
    catch (...) {
        SetError(GPULogger::GPU_ERROR_UNKNOWN, "Unknown exception");
        return false;
    }
}

// ============ State Query Interface Implementation ============

bool GPUPreprocessor::IsGPUEnabled() {
    return (currentState == READY && deviceInfo.isInitialized);
}

GPUPreprocessor::GPUState GPUPreprocessor::GetGPUState() {
    return currentState;
}

GPUPreprocessor::GPUDeviceInfo GPUPreprocessor::GetDeviceInfo() {
    return deviceInfo;
}

std::string GPUPreprocessor::GetDeviceName() {
    return deviceInfo.deviceName;
}

std::string GPUPreprocessor::GetComputeCapability() {
    return deviceInfo.computeCapability;
}

std::string GPUPreprocessor::GetLastError() {
    return deviceInfo.lastError;
}

// ============ Private Initialization Step Implementations ============

bool GPUPreprocessor::DetectCudaEnvironment() {
    GPULogger::Debug("GPUPreprocessor", "Detecting CUDA runtime environment");

#ifndef OPENSEES_GPU_ENABLED
    GPULogger::Error("GPUPreprocessor", "GPU support was not enabled at compile time");
    return false;
#else
    // Check CUDA runtime version
    int runtimeVersion = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtimeVersion));
    deviceInfo.cudaRuntimeVersion = runtimeVersion;

    // Check CUDA driver version
    int driverVersion = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driverVersion));
    deviceInfo.cudaDriverVersion = driverVersion;

    GPULogger::Info("GPUPreprocessor", "CUDA runtime version: " + std::to_string(runtimeVersion));
    GPULogger::Info("GPUPreprocessor", "CUDA driver version: " + std::to_string(driverVersion));

    // Version compatibility check
    if (runtimeVersion > driverVersion) {
        GPULogger::Warning("GPUPreprocessor", "CUDA runtime version is newer than driver version, potential compatibility issues may occur");
    }

    return true;
#endif
}

bool GPUPreprocessor::EnumerateAndEvaluateDevices() {
    GPULogger::Debug("GPUPreprocessor", "Enumerating and evaluating GPU devices");

#ifdef OPENSEES_GPU_ENABLED
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    deviceInfo.deviceCount = deviceCount;

    if (deviceCount == 0) {
        GPULogger::Error("GPUPreprocessor", "No CUDA-compatible GPU devices detected");
        return false;
    }

    GPULogger::Info("GPUPreprocessor", "Detected " + std::to_string(deviceCount) + " GPU devices");

    // Evaluate each device
    for (int i = 0; i < deviceCount; i++) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));

        int score = EvaluateDeviceScore(i);
        GPULogger::Debug("GPUPreprocessor", "Device " + std::to_string(i) +
            ": " + prop.name + ", score: " + std::to_string(score));
    }

    return true;
#else
    return false;
#endif
}

bool GPUPreprocessor::SelectOptimalDevice() {
    GPULogger::Debug("GPUPreprocessor", "Selecting optimal GPU device");

#ifdef OPENSEES_GPU_ENABLED
    int bestDevice = -1;
    int bestScore = -1;

    for (int i = 0; i < deviceInfo.deviceCount; i++) {
        int score = EvaluateDeviceScore(i);
        if (score > bestScore) {
            bestScore = score;
            bestDevice = i;
        }
    }

    if (bestDevice == -1) {
        GPULogger::Error("GPUPreprocessor", "No suitable GPU device found");
        return false;
    }

    deviceInfo.selectedDevice = bestDevice;

    // Retrieve selected device details
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, bestDevice));

    deviceInfo.deviceName = prop.name;
    deviceInfo.computeCapability = std::to_string(prop.major) + "." + std::to_string(prop.minor);
    deviceInfo.totalMemory = prop.totalGlobalMem / (1024 * 1024); // Convert to MB

    deviceInfo.computeCapabilityMajor = prop.major;
    deviceInfo.computeCapabilityMinor = prop.minor;
    deviceInfo.multiprocessorCount = prop.multiProcessorCount;
    deviceInfo.maxThreadsPerBlock = prop.maxThreadsPerBlock;
    deviceInfo.warpSize = prop.warpSize;

    // Check available memory
    size_t free, total;
    CUDA_CHECK(cudaSetDevice(bestDevice));
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    deviceInfo.availableMemory = free / (1024 * 1024); // Convert to MB

    GPULogger::Info("GPUPreprocessor", "Selected device: " + deviceInfo.deviceName);
    GPULogger::Info("GPUPreprocessor", "Compute capability: " + deviceInfo.computeCapability);

    return true;
#else
    return false;
#endif
}

bool GPUPreprocessor::CreateCudaContext() {
    GPULogger::Debug("GPUPreprocessor", "Creating CUDA context");

#ifdef OPENSEES_GPU_ENABLED
    // Set the current device
    CUDA_CHECK(cudaSetDevice(deviceInfo.selectedDevice));

    // Force context creation by allocating small memory
    void* testPtr = nullptr;
    CUDA_CHECK(cudaMalloc(&testPtr, 1024));
    CUDA_CHECK(cudaFree(testPtr));

    // Synchronize to ensure context is created
    CUDA_CHECK(cudaDeviceSynchronize());

    GPULogger::Info("GPUPreprocessor", "CUDA context created successfully");
    return true;
#else
    return false;
#endif
}

bool GPUPreprocessor::PerformInitializationTests() {
    GPULogger::Debug("GPUPreprocessor", "Performing GPU functionality verification tests");

#ifdef OPENSEES_GPU_ENABLED
    // Test 1: Memory allocation and release
    void* testMemory = nullptr;
    size_t testSize = 1024 * 1024; // 1MB test allocation

    CUDA_CHECK(cudaMalloc(&testMemory, testSize));
    CUDA_CHECK(cudaMemset(testMemory, 0, testSize));
    CUDA_CHECK(cudaFree(testMemory));

    // Test 2: Device synchronization
    CUDA_CHECK(cudaDeviceSynchronize());

    // Test 3: Basic computation verification (e.g., vector addition)
    // A simple kernel can be added here to verify computation capability

    GPULogger::Info("GPUPreprocessor", "GPU functionality verification passed");
    return true;
#else
    return false;
#endif
}

// ============ Utility Function Implementations ============

int GPUPreprocessor::EvaluateDeviceScore(int deviceId) {
#ifdef OPENSEES_GPU_ENABLED
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, deviceId) != cudaSuccess) {
        return -1;
    }

    int score = 0;

    // Compute capability score (weight: 40%)
    int computeScore = prop.major * 10 + prop.minor;
    if (computeScore >= 30) score += 40; // 3.0+
    else if (computeScore >= 20) score += 20; // 2.0+
    else score += 0; // Not supported

    // Memory size score (weight: 30%)
    size_t memoryGB = prop.totalGlobalMem / (1024 * 1024 * 1024);
    if (memoryGB >= 8) score += 30;
    else if (memoryGB >= 4) score += 20;
    else if (memoryGB >= 2) score += 10;
    else score += 0;

    // Number of multiprocessors score (weight: 20%)
    if (prop.multiProcessorCount >= 20) score += 20;
    else if (prop.multiProcessorCount >= 10) score += 15;
    else if (prop.multiProcessorCount >= 5) score += 10;
    else score += 5;

    // Additional features score (weight: 10%)
    if (prop.canMapHostMemory) score += 5;
    if (prop.deviceOverlap) score += 5;

    return score;
#else
    return -1;
#endif
}

void GPUPreprocessor::SetState(GPUState newState) {
    currentState = newState;
    GPULogger::Debug("GPUPreprocessor", "State changed to: " + std::to_string(static_cast<int>(newState)));
}

void GPUPreprocessor::SetError(GPULogger::GPUErrorCode errorCode, const std::string& details) {
    currentState = ERROR;
    deviceInfo.lastError = GPULogger::FormatError(errorCode, details);
    GPULogger::Error("GPUPreprocessor", deviceInfo.lastError);
}

void GPUPreprocessor::ResetState() {
    currentState = UNINITIALIZED;
    deviceInfo = {};
    initializationAttempted = false;
}

void GPUPreprocessor::CleanupGPU() {
    if (currentState == READY) {
#ifdef OPENSEES_GPU_ENABLED
        // Free global parameter sets (multi-parameter set support)
        if (d_allParamSets) {
            cudaError_t err = cudaFree(d_allParamSets);
            if (err != cudaSuccess) {
                GPULogger::Error("GPUPreprocessor", "Failed to free GPU parameter sets: " +
                    std::string(cudaGetErrorString(err)));
            }
            d_allParamSets = nullptr;
        }
        hostParamSets.clear();
        totalAllocatedParamSets = 0;

        cudaDeviceReset();
#endif
        ResetState();
        GPULogger::Info("GPUPreprocessor", "GPU resources have been cleaned up");
    }
}

bool GPUPreprocessor::PerformHealthCheck() {
    if (!IsGPUEnabled()) {
        return false;
    }

#ifdef OPENSEES_GPU_ENABLED
    // Simple health check: device synchronization
    return (cudaDeviceSynchronize() == cudaSuccess);
#else
    return false;
#endif
}

int GPUPreprocessor::GetComputeCapabilityMajor() {
    if (!IsGPUEnabled()) return 0;
    return deviceInfo.computeCapabilityMajor;
}

int GPUPreprocessor::GetComputeCapabilityMinor() {
    if (!IsGPUEnabled()) return 0;
    return deviceInfo.computeCapabilityMinor;
}

int GPUPreprocessor::GetMultiprocessorCount() {
    if (!IsGPUEnabled()) return 0;
    return deviceInfo.multiprocessorCount;
}

int GPUPreprocessor::GetMaxThreadsPerBlock() {
    if (!IsGPUEnabled()) return 0;
    return deviceInfo.maxThreadsPerBlock;
}

int GPUPreprocessor::GetWarpSize() {
    if (!IsGPUEnabled()) return 0;
    return deviceInfo.warpSize;
}

size_t GPUPreprocessor::GetDeviceMemoryMB() {
    if (!IsGPUEnabled()) return 0;
    return deviceInfo.totalMemory;
}

// ============ Section Management Implementation ============

int GPUPreprocessor::RegisterSection2D(FiberSection2dHybrid* section) {
    if (!IsGPUEnabled()) {
        GPULogger::Warning("GPUPreprocessor", "GPU not enabled, cannot register section");
        return -1;
    }

    // Ensure constant memory is initialized - user must call gpuLoadDamageData first
    if (!constantMemoryInitialized) {
        opserr << "ERROR: GPU constant memory not initialized. Please call 'gpuLoadDamageData <filename>' before creating GPU materials." << endln;
        return -1;
    }

    try {
        int sectionID = nextSectionID++;
        GPUSectionData sectionData;
        sectionData.sectionID = sectionID;
        sectionData.hostSection = section;
        sectionData.numCMUs = 1000;  // Fixed: 1000 CMUs per SecCell (matching GPUKernels.cu)

        // Ensure material classification is complete
        section->ensureMaterialClassification();
        const std::vector<int>& gpuFiberIndices = section->getGPUFiberIndices(); // OpenSees fiber indices

        // Safe size_t to int conversion with boundary check
        size_t fiberCount = gpuFiberIndices.size();
        if (fiberCount > static_cast<size_t>(INT_MAX)) {
            throw std::runtime_error("Number of GPU fibers (" + std::to_string(fiberCount) +
                                    ") exceeds maximum supported count (" + std::to_string(INT_MAX) + ")");
        }
        sectionData.numSecCells = static_cast<int>(fiberCount);  // Mapping: each OpenSees Concrete_gpu fiber â†’ one GPU SecCell

        // Extract SecCell geometry data from OpenSees fibers: [y, area, E0_base] per SecCell
        sectionData.secCellGeometry.clear();
        sectionData.secCellGeometry.reserve(sectionData.numSecCells * 3);

        int secCellIdx = 0;  // GPU SecCell index
        for (int openSeesFiberIdx : gpuFiberIndices) {
            // Get geometry from OpenSees fiber
            double y = section->getFiberY(openSeesFiberIdx);
            double A = section->getFiberArea(openSeesFiberIdx);

            // Extract CMU base elastic modulus from OpenSees Concrete_gpu material
            UniaxialMaterial* mat = section->getFiberMaterial(openSeesFiberIdx);
            Concrete_gpu* concreteMat = dynamic_cast<Concrete_gpu*>(mat);
            if (concreteMat == nullptr) {
                GPULogger::Error("GPUPreprocessor", "OpenSees fiber is not Concrete_gpu at index " +
                    std::to_string(openSeesFiberIdx) + " (SecCell " + std::to_string(secCellIdx) + ")");
                return -1;
            }
            double E0_base = concreteMat->getE0();  // Base elastic modulus for CMUs in this SecCell

            // Store SecCell geometry data: [y, area, E0_base]
            sectionData.secCellGeometry.push_back(y);
            sectionData.secCellGeometry.push_back(A);
            sectionData.secCellGeometry.push_back(E0_base);

            secCellIdx++;
        }

#ifdef OPENSEES_GPU_ENABLED
        if (sectionData.numSecCells > 0) {
            // Allocate GPU memory for three-layer architecture
            size_t secCellGeomSize = sectionData.numSecCells * 3 * sizeof(double);
            size_t totalCMUs = static_cast<size_t>(sectionData.numSecCells) * static_cast<size_t>(sectionData.numCMUs);
            size_t secCellStressSize = sectionData.numSecCells * 2 * sizeof(double);
            size_t secCellStrainSize = sectionData.numSecCells * sizeof(double);  // strain history per SecCell
            size_t sectionResultsSize = 5 * sizeof(double);

            // Allocate geometry buffer
            cudaMalloc(&sectionData.d_secCellGeometry, secCellGeomSize);

            // Allocate SoA CMU state arrays (20 arrays: 10 trial + 10 committed)
            if (!AllocateSoAStates(sectionData)) {
                GPULogger::Error("GPUPreprocessor", "Failed to allocate SoA state arrays for section " + std::to_string(sectionID));
                cudaFree(sectionData.d_secCellGeometry);
                return -1;
            }

            // Allocate other buffers
            cudaMalloc(&sectionData.d_secCellStress, secCellStressSize);
            cudaMalloc(&sectionData.d_secCellStrainPrev, secCellStrainSize); // SecCell strain history - trial
            cudaMalloc(&sectionData.d_secCellStrainPrevCommitted, secCellStrainSize); // SecCell strain history - committed
            cudaMalloc(&sectionData.d_sectionResults, sectionResultsSize);

            // Upload geometry data
            cudaMemcpy(sectionData.d_secCellGeometry, sectionData.secCellGeometry.data(),
                secCellGeomSize, cudaMemcpyHostToDevice);

            // Upload fiberParamSetIDs (multi-parameter set support)
            sectionData.fiberParamSetIDs = section->getFiberParamSetIDs();

            // P0 FIX: Validate all paramSetIDs are loaded
            for (int i = 0; i < sectionData.fiberParamSetIDs.size(); i++) {
                int paramID = sectionData.fiberParamSetIDs[i];
                if (paramID == 0) {
                    opserr << "ERROR: Fiber " << i << " in section " << sectionID
                           << " has paramSetID=0 (not initialized)" << endln;
                    return -1;
                }
                if (hostParamSets.find(paramID) == hostParamSets.end()) {
                    opserr << "ERROR: Fiber " << i << " in section " << sectionID
                           << " uses paramSetID=" << paramID
                           << " which has not been loaded via gpuLoadDamageData" << endln;
                    opserr << "Please load parameter set " << paramID
                           << " before registering section" << endln;
                    return -1;
                }
            }

            // P1 FIX: Map paramSetID to contiguous array index (1-indexed for GPU compatibility)
            std::vector<int> mappedParamSetIDs(sectionData.fiberParamSetIDs.size());
            for (int i = 0; i < sectionData.fiberParamSetIDs.size(); i++) {
                int originalParamSetID = sectionData.fiberParamSetIDs[i];
                int arrayIndex = paramSetIDToIndexMap[originalParamSetID];
                mappedParamSetIDs[i] = arrayIndex + 1;  // Convert to 1-indexed for kernel compatibility
            }

            size_t paramSetIDsSize = sectionData.numSecCells * sizeof(int);
            cudaMalloc(&sectionData.d_fiberParamSetIDs, paramSetIDsSize);
            cudaMemcpy(sectionData.d_fiberParamSetIDs, mappedParamSetIDs.data(),
                paramSetIDsSize, cudaMemcpyHostToDevice);

            // Initialize SecCell strain history to zero
            cudaMemset(sectionData.d_secCellStrainPrev, 0, secCellStrainSize);
            cudaMemset(sectionData.d_secCellStrainPrevCommitted, 0, secCellStrainSize);

            sectionData.gpuDataUploaded = true;

            // User-visible upload completion message (SoA layout: 20 arrays for CMU states)
            size_t singleStateSize = totalCMUs * sizeof(double);
            size_t totalSoASize = 20 * singleStateSize;  // 20 arrays in SoA layout
            std::ostringstream oss;
            oss << "GPU Upload: Section " << sectionID
                << " with " << sectionData.numSecCells << " SecCells ("
                << totalCMUs << " CMUs) uploaded (SoA layout: "
                << (secCellGeomSize + totalSoASize + secCellStrainSize * 2) / 1024ULL << " KB)";
            opserr << oss.str().c_str() << endln;
        }
#endif

        registeredSections[sectionID] = sectionData;
        GPULogger::Info("GPUPreprocessor", "Section registered with ID: " + std::to_string(sectionID));
        return sectionID;
    }
    catch (const std::exception& e) {
        GPULogger::Error("GPUPreprocessor", "Section registration failed: " + std::string(e.what()));
        return -1;
    }
}

void GPUPreprocessor::ComputeSection2D(int sectionID, double eps0, double kappa,
                                    double* N, double* M, double* K11, double* K12, double* K22) {
    if (!IsGPUEnabled()) {
        GPULogger::Error("GPUPreprocessor", "GPU not enabled, cannot compute section " +
            std::to_string(sectionID));
        throw std::runtime_error("GPU computation required but GPU not enabled");
    }

    auto it = registeredSections.find(sectionID);
    if (it == registeredSections.end()) {
        GPULogger::Error("GPUPreprocessor", "Section ID not found: " + std::to_string(sectionID));
        throw std::runtime_error("GPU section not registered: " + std::to_string(sectionID));
    }

    const GPUSectionData& sectionData = it->second;

    if (!sectionData.gpuDataUploaded) {
        GPULogger::Error("GPUPreprocessor", "GPU data not uploaded for section " + std::to_string(sectionID));
        throw std::runtime_error("GPU data not ready for section " + std::to_string(sectionID));
    }

    if (sectionData.numSecCells == 0) {
        *N = 0.0; *M = 0.0;
        *K11 = 0.0; *K12 = 0.0; *K22 = 0.0;
        return;
    }

    try {
#ifdef OPENSEES_GPU_ENABLED
        // Check if section needs initialization using class static member
        bool needsInitialization = (initializedSections.find(sectionID) == initializedSections.end());

        // Construct SoA structures from device pointers (trial states)
        CMUStatesSoA soa_states;
        soa_states.d_c = sectionData.d_cmuStates_d_c;
        soa_states.d_t = sectionData.d_cmuStates_d_t;
        soa_states.u_pl = sectionData.d_cmuStates_u_pl;
        soa_states.u_pl_max = sectionData.d_cmuStates_u_pl_max;
        soa_states.u_pl_min = sectionData.d_cmuStates_u_pl_min;
        soa_states.x_max = sectionData.d_cmuStates_x_max;
        soa_states.x_min = sectionData.d_cmuStates_x_min;
        soa_states.f_thre_max = sectionData.d_cmuStates_f_thre_max;
        soa_states.f_thre_min = sectionData.d_cmuStates_f_thre_min;
        soa_states.F_prev = sectionData.d_cmuStates_F_prev;
        // NEW 9 energy states
        soa_states.W_dissipated_pos = sectionData.d_cmuStates_W_dissipated_pos;
        soa_states.W_dissipated_neg = sectionData.d_cmuStates_W_dissipated_neg;
        soa_states.W_friction_pos = sectionData.d_cmuStates_W_friction_pos;
        soa_states.W_friction_neg = sectionData.d_cmuStates_W_friction_neg;
        soa_states.W_plastic_pos = sectionData.d_cmuStates_W_plastic_pos;
        soa_states.W_plastic_neg = sectionData.d_cmuStates_W_plastic_neg;
        soa_states.energy_direction = sectionData.d_cmuStates_energy_direction;
        soa_states.f_peak_pos = sectionData.d_cmuStates_f_peak_pos;
        soa_states.e_state_prev = sectionData.d_cmuStates_e_state_prev;

        // Construct SoA structures from device pointers (committed states)
        CMUStatesSoA soa_statesP;
        soa_statesP.d_c = sectionData.d_cmuStatesP_d_c;
        soa_statesP.d_t = sectionData.d_cmuStatesP_d_t;
        soa_statesP.u_pl = sectionData.d_cmuStatesP_u_pl;
        soa_statesP.u_pl_max = sectionData.d_cmuStatesP_u_pl_max;
        soa_statesP.u_pl_min = sectionData.d_cmuStatesP_u_pl_min;
        soa_statesP.x_max = sectionData.d_cmuStatesP_x_max;
        soa_statesP.x_min = sectionData.d_cmuStatesP_x_min;
        soa_statesP.f_thre_max = sectionData.d_cmuStatesP_f_thre_max;
        soa_statesP.f_thre_min = sectionData.d_cmuStatesP_f_thre_min;
        soa_statesP.F_prev = sectionData.d_cmuStatesP_F_prev;
        // NEW 9 energy states
        soa_statesP.W_dissipated_pos = sectionData.d_cmuStatesP_W_dissipated_pos;
        soa_statesP.W_dissipated_neg = sectionData.d_cmuStatesP_W_dissipated_neg;
        soa_statesP.W_friction_pos = sectionData.d_cmuStatesP_W_friction_pos;
        soa_statesP.W_friction_neg = sectionData.d_cmuStatesP_W_friction_neg;
        soa_statesP.W_plastic_pos = sectionData.d_cmuStatesP_W_plastic_pos;
        soa_statesP.W_plastic_neg = sectionData.d_cmuStatesP_W_plastic_neg;
        soa_statesP.energy_direction = sectionData.d_cmuStatesP_energy_direction;
        soa_statesP.f_peak_pos = sectionData.d_cmuStatesP_f_peak_pos;
        soa_statesP.e_state_prev = sectionData.d_cmuStatesP_e_state_prev;

        if (needsInitialization) {
            // First computation: initialize CMU states using elastic moduli (SoA layout)
            if (!initializeCMUStates2D(
                &soa_states,  // void* cast to CMUStatesSoA* in kernel
                sectionData.numSecCells,
                sectionData.numCMUs,
                sectionData.d_secCellGeometry,  // E0_base values
                sectionData.d_fiberParamSetIDs, // paramSetID mapping (NEW)
                d_allParamSets                  // Global parameter sets (NEW)
            )) {
                throw std::runtime_error("CMU state initialization failed for 2D section " + std::to_string(sectionID));
            }

            // Copy initialized states to committed states (SoA layout)
            if (!commitCMUStates(&soa_statesP, &soa_states,
                                sectionData.numSecCells, sectionData.numCMUs)) {
                throw std::runtime_error("CMU state commit failed for section " + std::to_string(sectionID));
            }

            initializedSections.insert(sectionID);
            GPULogger::Debug("GPUPreprocessor", "CMU states initialized for section " + std::to_string(sectionID));
        }

        // CRITICAL: Restore trial states from committed states before each computation
        // This ensures setTrialStrain() is idempotent (required by OpenSees framework)
        size_t totalCMUs = static_cast<size_t>(sectionData.numSecCells) * static_cast<size_t>(sectionData.numCMUs);
        size_t floatStateSize2D = totalCMUs * sizeof(float);
        size_t intStateSize = totalCMUs * sizeof(int);

        // Copy 17 float state arrays from committed to trial
        cudaMemcpy(sectionData.d_cmuStates_d_c, sectionData.d_cmuStatesP_d_c, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_d_t, sectionData.d_cmuStatesP_d_t, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_u_pl, sectionData.d_cmuStatesP_u_pl, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_u_pl_max, sectionData.d_cmuStatesP_u_pl_max, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_u_pl_min, sectionData.d_cmuStatesP_u_pl_min, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_x_max, sectionData.d_cmuStatesP_x_max, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_x_min, sectionData.d_cmuStatesP_x_min, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_f_thre_max, sectionData.d_cmuStatesP_f_thre_max, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_f_thre_min, sectionData.d_cmuStatesP_f_thre_min, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_F_prev, sectionData.d_cmuStatesP_F_prev, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_W_dissipated_pos, sectionData.d_cmuStatesP_W_dissipated_pos, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_W_dissipated_neg, sectionData.d_cmuStatesP_W_dissipated_neg, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_W_friction_pos, sectionData.d_cmuStatesP_W_friction_pos, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_W_friction_neg, sectionData.d_cmuStatesP_W_friction_neg, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_W_plastic_pos, sectionData.d_cmuStatesP_W_plastic_pos, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_W_plastic_neg, sectionData.d_cmuStatesP_W_plastic_neg, floatStateSize2D, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_f_peak_pos, sectionData.d_cmuStatesP_f_peak_pos, floatStateSize2D, cudaMemcpyDeviceToDevice);
        // Copy 2 int state arrays
        cudaMemcpy(sectionData.d_cmuStates_energy_direction, sectionData.d_cmuStatesP_energy_direction, intStateSize, cudaMemcpyDeviceToDevice);
        cudaMemcpy(sectionData.d_cmuStates_e_state_prev, sectionData.d_cmuStatesP_e_state_prev, intStateSize, cudaMemcpyDeviceToDevice);

        // Clear intermediate result buffers
        cudaMemset(sectionData.d_secCellStress, 0, sectionData.numSecCells * 2 * sizeof(double));
        cudaMemset(sectionData.d_sectionResults, 0, 5 * sizeof(double));

        // Launch 2D damage-plasticity two-stage kernel computation (SoA layout, multi-parameter set support)
        if (!launchDamagePlasticity2DSectionKernel(
            sectionData.numSecCells,      // Number of SecCells
            sectionData.numCMUs,          // CMUs per SecCell
            sectionData.d_secCellGeometry, // [y, area, E0_base] per SecCell
            &soa_states,                  // SoA CMU trial states (void* cast)
            sectionData.d_secCellStrainPrev, // SecCell strain history (trial)
            sectionData.d_secCellStrainPrevCommitted, // SecCell strain history (committed, read-only)
            eps0, kappa,                  // Section deformations
            sectionData.d_secCellStress,  // Intermediate SecCell results
            sectionData.d_sectionResults, // Final section results
            sectionData.d_fiberParamSetIDs, // paramSetID for each SecCell (NEW)
            d_allParamSets                // All parameter sets in global memory (NEW)
        )) {
            throw std::runtime_error("GPU damage-plasticity kernel failed for section " + std::to_string(sectionID));
        }

        // Transfer final computation results from GPU to CPU
        double h_results[5];
        cudaMemcpy(h_results, sectionData.d_sectionResults, 5 * sizeof(double), cudaMemcpyDeviceToHost);

        // Check for CUDA errors
        cudaError_t cudaStatus = cudaGetLastError();
        if (cudaStatus != cudaSuccess) {
            GPULogger::Error("GPUPreprocessor", "CUDA kernel execution failed: " +
                std::string(cudaGetErrorString(cudaStatus)));
            throw std::runtime_error("GPU computation failed for section " + std::to_string(sectionID) + ": " +
                cudaGetErrorString(cudaStatus));
        }

        // Extract GPU computation results
        *N = h_results[0];
        *M = h_results[1];
        *K11 = h_results[2];
        *K12 = h_results[3];
        *K22 = h_results[4];
#else
        GPULogger::Error("GPUPreprocessor", "GPU support not compiled, cannot compute section " +
            std::to_string(sectionID));
        throw std::runtime_error("GPU computation requested but not compiled with CUDA support");
#endif

    }
    catch (const std::exception& e) {
        GPULogger::Error("GPUPreprocessor", "GPU section computation failed: " + std::string(e.what()));
        // Rethrow the exception to ensure computation stops
        throw;
    }

}

bool GPUPreprocessor::UnregisterSection2D(int sectionID) {
    auto it = registeredSections.find(sectionID);
    if (it != registeredSections.end()) {
#ifdef OPENSEES_GPU_ENABLED
        GPUSectionData& sectionData = it->second;

        // Free geometry buffer
        if (sectionData.d_secCellGeometry) {
            cudaError_t err1 = cudaFree(sectionData.d_secCellGeometry);
            if (err1 != cudaSuccess) {
                GPULogger::Error("GPUPreprocessor", "Failed to free GPU SecCell geometry memory for section " +
                    std::to_string(sectionID) + ": " + cudaGetErrorString(err1));
            }
        }

        // Free SoA CMU state arrays (20 arrays: 10 trial + 10 committed)
        FreeSoAStates(sectionData);

        // Free other buffers
        if (sectionData.d_secCellStress) {
            cudaError_t err4 = cudaFree(sectionData.d_secCellStress);
            if (err4 != cudaSuccess) {
                GPULogger::Error("GPUPreprocessor", "Failed to free GPU SecCell stress memory for section " +
                    std::to_string(sectionID) + ": " + cudaGetErrorString(err4));
            }
        }

        if (sectionData.d_secCellStrainPrev) {
            cudaError_t err5 = cudaFree(sectionData.d_secCellStrainPrev);
            if (err5 != cudaSuccess) {
                GPULogger::Error("GPUPreprocessor", "Failed to free GPU SecCell strain history trial memory for section " +
                    std::to_string(sectionID) + ": " + cudaGetErrorString(err5));
            }
        }

        if (sectionData.d_secCellStrainPrevCommitted) {
            cudaError_t err6 = cudaFree(sectionData.d_secCellStrainPrevCommitted);
            if (err6 != cudaSuccess) {
                GPULogger::Error("GPUPreprocessor", "Failed to free GPU SecCell strain history committed memory for section " +
                    std::to_string(sectionID) + ": " + cudaGetErrorString(err6));
            }
        }

        if (sectionData.d_sectionResults) {
            cudaError_t err7 = cudaFree(sectionData.d_sectionResults);
            if (err7 != cudaSuccess) {
                GPULogger::Error("GPUPreprocessor", "Failed to free GPU section results memory for section " +
                    std::to_string(sectionID) + ": " + cudaGetErrorString(err7));
            }
        }

        // Free parameter set ID mapping (multi-parameter set support)
        if (sectionData.d_fiberParamSetIDs) {
            cudaError_t err8 = cudaFree(sectionData.d_fiberParamSetIDs);
            if (err8 != cudaSuccess) {
                GPULogger::Error("GPUPreprocessor", "Failed to free GPU fiberParamSetIDs memory for section " +
                    std::to_string(sectionID) + ": " + cudaGetErrorString(err8));
            }
        }

        GPULogger::Debug("GPUPreprocessor", "GPU memory freed for section " + std::to_string(sectionID) +
            " (SecCells: " + std::to_string(sectionData.numSecCells) +
            ", Total CMUs: " + std::to_string(sectionData.numSecCells * sectionData.numCMUs) + ")");
#endif
        registeredSections.erase(it);
        GPULogger::Info("GPUPreprocessor", "Section unregistered: " + std::to_string(sectionID));
        return true;
    }
    return false;
}

// ============ State Management Implementation ============

bool GPUPreprocessor::CommitCMUStates(double* d_cmuStatesP, const double* d_cmuStates, int numSecCells, int numCMUs) {
    if (!IsGPUEnabled()) {
        GPULogger::Warning("GPUPreprocessor", "GPU not enabled, cannot commit CMU states");
        return false;
    }

#ifdef OPENSEES_GPU_ENABLED
    try {
        size_t totalCMUs = numSecCells * numCMUs;
        size_t cmuStatesSize = totalCMUs * 10 * sizeof(double);

        cudaError_t result = cudaMemcpy(d_cmuStatesP, d_cmuStates, cmuStatesSize, cudaMemcpyDeviceToDevice);
        if (result != cudaSuccess) {
            GPULogger::Error("GPUPreprocessor", "CUDA memcpy failed during CMU state commit: " +
                std::string(cudaGetErrorString(result)));
            return false;
        }

        return true;
    }
    catch (const std::exception& e) {
        GPULogger::Error("GPUPreprocessor", "Exception during CMU state commit: " + std::string(e.what()));
        return false;
    }
#else
    return false;
#endif
}

bool GPUPreprocessor::RevertToLastCommitCMUStates(double* d_cmuStates, const double* d_cmuStatesP, int numSecCells, int numCMUs) {
    if (!IsGPUEnabled()) {
        GPULogger::Warning("GPUPreprocessor", "GPU not enabled, cannot revert CMU states");
        return false;
    }

#ifdef OPENSEES_GPU_ENABLED
    try {
        size_t totalCMUs = numSecCells * numCMUs;
        size_t cmuStatesSize = totalCMUs * 10 * sizeof(double);

        cudaError_t result = cudaMemcpy(d_cmuStates, d_cmuStatesP, cmuStatesSize, cudaMemcpyDeviceToDevice);
        if (result != cudaSuccess) {
            GPULogger::Error("GPUPreprocessor", "CUDA memcpy failed during CMU state revert: " +
                std::string(cudaGetErrorString(result)));
            return false;
        }

        return true;
    }
    catch (const std::exception& e) {
        GPULogger::Error("GPUPreprocessor", "Exception during CMU state revert: " + std::string(e.what()));
        return false;
    }
#else
    return false;
#endif
}

// ============ SecCell Strain History State Management Implementation ============

bool GPUPreprocessor::CommitSecCellStrainHistory(double* d_secCellStrainPrevCommitted, const double* d_secCellStrainPrev, int numSecCells) {
    if (!IsGPUEnabled()) {
        GPULogger::Warning("GPUPreprocessor", "GPU not enabled, cannot commit SecCell strain history");
        return false;
    }

#ifdef OPENSEES_GPU_ENABLED
    try {
        size_t strainHistorySize = numSecCells * sizeof(double);

        cudaError_t result = cudaMemcpy(d_secCellStrainPrevCommitted, d_secCellStrainPrev, strainHistorySize, cudaMemcpyDeviceToDevice);
        if (result != cudaSuccess) {
            GPULogger::Error("GPUPreprocessor", "CUDA memcpy failed during SecCell strain history commit: " +
                std::string(cudaGetErrorString(result)));
            return false;
        }

        return true;
    }
    catch (const std::exception& e) {
        GPULogger::Error("GPUPreprocessor", "Exception during SecCell strain history commit: " + std::string(e.what()));
        return false;
    }
#else
    GPULogger::Warning("GPUPreprocessor", "GPU support not compiled, cannot commit SecCell strain history");
    return false;
#endif
}

bool GPUPreprocessor::RevertSecCellStrainHistory(double* d_secCellStrainPrev, const double* d_secCellStrainPrevCommitted, int numSecCells) {
    if (!IsGPUEnabled()) {
        GPULogger::Warning("GPUPreprocessor", "GPU not enabled, cannot revert SecCell strain history");
        return false;
    }

#ifdef OPENSEES_GPU_ENABLED
    try {
        size_t strainHistorySize = numSecCells * sizeof(double);

        cudaError_t result = cudaMemcpy(d_secCellStrainPrev, d_secCellStrainPrevCommitted, strainHistorySize, cudaMemcpyDeviceToDevice);
        if (result != cudaSuccess) {
            GPULogger::Error("GPUPreprocessor", "CUDA memcpy failed during SecCell strain history revert: " +
                std::string(cudaGetErrorString(result)));
            return false;
        }

        return true;
    }
    catch (const std::exception& e) {
        GPULogger::Error("GPUPreprocessor", "Exception during SecCell strain history revert: " + std::string(e.what()));
        return false;
    }
#else
    GPULogger::Warning("GPUPreprocessor", "GPU support not compiled, cannot revert SecCell strain history");
    return false;
#endif
}

void GPUPreprocessor::MarkSectionForReinitialization(int sectionID) {
    // Remove from initialized sections set to force reinitialization on next computation
    auto it = registeredSections.find(sectionID);
    if (it != registeredSections.end()) {
        GPULogger::Debug("GPUPreprocessor", "Section " + std::to_string(sectionID) + " marked for reinitialization");

        // Clear the initialization tracking for this section
        ClearSectionInitializationFlag(sectionID);
    }
}

void GPUPreprocessor::ClearSectionInitializationFlag(int sectionID) {
    // Remove this sectionID from the class static set to force reinitialization
    initializedSections.erase(sectionID);
    GPULogger::Debug("GPUPreprocessor", "Initialization flag cleared for section " + std::to_string(sectionID));
}

const std::map<int, GPUSectionData>& GPUPreprocessor::GetRegisteredSections() {
    return registeredSections;
}

// ============ Constant Memory Management Implementation ============

// Upload global damage parameters to GPU constant memory (energy-based model)
void GPUPreprocessor::UploadDamageParameters(
    double s_c, double s_t,
    double s_friction_pos, double s_friction_neg,
    double s_u_pl_pos, double s_u_pl_neg,
    double p_decay
) {
    if (!IsGPUEnabled()) {
        GPULogger::Warning("GPUPreprocessor", "GPU not enabled");
        return;
    }

#ifdef OPENSEES_GPU_ENABLED
    if (!uploadDamageParameters(s_c, s_t, s_friction_pos, s_friction_neg, s_u_pl_pos, s_u_pl_neg, p_decay)) {
        throw std::runtime_error("Failed to upload damage parameters to GPU constant memory");
    }
#endif

    constantMemoryInitialized = true;
    GPULogger::Info("GPUPreprocessor", "Energy-based damage parameters uploaded to constant memory");
}

// ============ Multi-Parameter Set Management Implementation ============

void GPUPreprocessor::LoadDamageParametersFromFile(int paramSetID, const std::string& filename, int maxCMUs) {
    if (!IsGPUEnabled()) {
        GPULogger::Warning("GPUPreprocessor", "GPU not enabled, cannot load damage parameters");
        return;
    }

    // Validate paramSetID range
    if (paramSetID < 1 || paramSetID > 1000) {
        throw std::runtime_error("paramSetID must be between 1 and 1000");
    }

    try {
        // Load parameters from file
        std::vector<CMUDamageParams> params(maxCMUs);
        std::ifstream file(filename);

        if (!file.is_open()) {
            throw std::runtime_error("Could not open parameter file: " + filename);
        }

        std::string line;
        int lineCount = 0;

        // Energy-based model: 8 columns per CMU
        // Col 1: strain0_pos, Col 2: strain0_neg, Col 3: alpha_pos, Col 4: alpha_neg
        // Col 5: W_total_pos, Col 6: W_total_neg, Col 7: f_peak_pos_init, Col 8: strain_peak_pos
        while (std::getline(file, line) && lineCount < maxCMUs) {
            std::istringstream iss(line);
            double strain0_pos, strain0_neg, alpha_pos, alpha_neg;
            double W_total_pos, W_total_neg, f_peak_pos_init, strain_peak_pos;

            if (iss >> strain0_pos >> strain0_neg >> alpha_pos >> alpha_neg
                   >> W_total_pos >> W_total_neg >> f_peak_pos_init >> strain_peak_pos) {
                params[lineCount].strain0_pos = strain0_pos;
                params[lineCount].strain0_neg = strain0_neg;
                params[lineCount].alpha_pos = alpha_pos;
                params[lineCount].alpha_neg = alpha_neg;
                params[lineCount].W_total_pos = W_total_pos;
                params[lineCount].W_total_neg = W_total_neg;
                params[lineCount].f_peak_pos_init = f_peak_pos_init;
                params[lineCount].strain_peak_pos = strain_peak_pos;
                lineCount++;
            }
        }

        file.close();

        if (lineCount == 0) {
            throw std::runtime_error("No valid data loaded from " + filename);
        }

        if (lineCount < maxCMUs) {
            GPULogger::Warning("GPUPreprocessor", "File contains only " + std::to_string(lineCount) +
                " CMU parameters, padding with zeros");
            // Pad with zeros (all 8 fields)
            for (int i = lineCount; i < maxCMUs; i++) {
                params[i].strain0_pos = 0.0;
                params[i].strain0_neg = 0.0;
                params[i].alpha_pos = 0.0;
                params[i].alpha_neg = 0.0;
                params[i].W_total_pos = 0.0;
                params[i].W_total_neg = 0.0;
                params[i].f_peak_pos_init = 0.0;
                params[i].strain_peak_pos = 0.0;
            }
        }

        // Store in host-side map
        hostParamSets[paramSetID] = params;

        // P1 FIX: Build paramSetID -> index mapping for contiguous GPU memory
        int currentIndex = 0;
        paramSetIDToIndexMap.clear();  // Rebuild mapping for all loaded sets
        for (auto& [id, paramSet] : hostParamSets) {
            paramSetIDToIndexMap[id] = currentIndex;
            currentIndex++;
        }

#ifdef OPENSEES_GPU_ENABLED
        // P3 FIX: Pre-allocation strategy with capacity management
        static int allocatedCapacity = 0;  // Track allocated capacity
        int totalSets = static_cast<int>(hostParamSets.size());
        size_t requiredSize = totalSets * maxCMUs * sizeof(CMUDamageParams);

        // Only reallocate if current capacity is insufficient
        cudaError_t err;
        if (totalSets > allocatedCapacity) {
            int newCapacity = totalSets * 2;  // Double capacity for growth
            if (newCapacity > 1000) newCapacity = 1000;  // Cap at max 1000 sets

            if (d_allParamSets) {
                cudaFree(d_allParamSets);
            }
            size_t allocSize = newCapacity * maxCMUs * sizeof(CMUDamageParams);
            err = cudaMalloc(&d_allParamSets, allocSize);
            if (err != cudaSuccess) {
                throw std::runtime_error("Failed to allocate GPU memory for parameter sets: " +
                    std::string(cudaGetErrorString(err)));
            }
            allocatedCapacity = newCapacity;

            GPULogger::Info("GPUPreprocessor", "GPU parameter memory reallocated: capacity " +
                std::to_string(newCapacity) + " sets (" + std::to_string(allocSize / 1024) + " KB)");
        }

        // Upload all parameter sets contiguously
        int offset = 0;
        for (auto& [id, paramSet] : hostParamSets) {
            cudaMemcpy(d_allParamSets + offset, paramSet.data(),
                       maxCMUs * sizeof(CMUDamageParams), cudaMemcpyHostToDevice);
            offset += maxCMUs;
        }

        totalAllocatedParamSets = totalSets;

        // P1 FIX: Upload paramSetID -> index mapping to GPU
        std::vector<int> hostMapping(1001, -1);  // Support paramSetID 1-1000, index 0 unused
        for (auto& [id, idx] : paramSetIDToIndexMap) {
            hostMapping[id] = idx;
        }
        if (d_paramSetIDMapping) {
            cudaFree(d_paramSetIDMapping);
        }
        err = cudaMalloc(&d_paramSetIDMapping, 1001 * sizeof(int));
        if (err != cudaSuccess) {
            throw std::runtime_error("Failed to allocate GPU memory for paramSetID mapping: " +
                std::string(cudaGetErrorString(err)));
        }
        err = cudaMemcpy(d_paramSetIDMapping, hostMapping.data(), 1001 * sizeof(int), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error("Failed to upload paramSetID mapping to GPU: " +
                std::string(cudaGetErrorString(err)));
        }
#endif

        // Mark constant memory as initialized (for compatibility with registration checks)
        constantMemoryInitialized = true;

        GPULogger::Info("GPUPreprocessor", "Loaded parameter set " + std::to_string(paramSetID) +
            " from " + filename + " (" + std::to_string(lineCount) + " CMUs)");
    }
    catch (const std::exception& e) {
        GPULogger::Error("GPUPreprocessor", "Failed to load parameter set " + std::to_string(paramSetID) +
            ": " + std::string(e.what()));
        throw;
    }
}

std::vector<int> GPUPreprocessor::GetLoadedParamSetIDs() {
    std::vector<int> ids;
    for (const auto& [id, paramSet] : hostParamSets) {
        ids.push_back(id);
    }
    return ids;
}

bool GPUPreprocessor::IsParamSetLoaded(int paramSetID) {
    return hostParamSets.find(paramSetID) != hostParamSets.end();
}

// ============ 3D Section Management Implementation ============

int GPUPreprocessor::RegisterSection3D(FiberSection3dHybrid* section) {
    if (!IsGPUEnabled()) {
        GPULogger::Warning("GPUPreprocessor", "GPU not enabled, cannot register 3D section");
        return -1;
    }

    // Ensure constant memory is initialized - user must call gpuLoadDamageData first
    if (!constantMemoryInitialized) {
        opserr << "ERROR: GPU constant memory not initialized. Please call 'gpuLoadDamageData <filename>' before creating GPU materials." << endln;
        return -1;
    }

    try {
        int sectionID = nextSection3DID++;
        GPUSection3DData sectionData;
        sectionData.sectionID = sectionID;
        sectionData.hostSection = section;
        sectionData.numCMUs = 1000;  // Same as 2D: 1000 CMUs per SecCell

        // Ensure material classification is complete
        section->ensureMaterialClassification();
        const std::vector<int>& gpuFiberIndices = section->getGPUFiberIndices();

        // Create 3D geometry template: [y, z, area, E0_base] per SecCell
        sectionData.numSecCells = static_cast<int>(gpuFiberIndices.size());
        sectionData.secCellGeometry.resize(sectionData.numSecCells * 4);  // 4 values per SecCell

        for (int i = 0; i < sectionData.numSecCells; i++) {
            int fiberIdx = gpuFiberIndices[i];
            sectionData.secCellGeometry[i * 4 + 0] = section->getFiberY(fiberIdx);     // y coordinate
            sectionData.secCellGeometry[i * 4 + 1] = section->getFiberZ(fiberIdx);     // z coordinate
            sectionData.secCellGeometry[i * 4 + 2] = section->getFiberArea(fiberIdx);  // area

            // Extract CMU base elastic modulus from OpenSees Concrete_gpu material (same as 2D)
            UniaxialMaterial* mat = section->getFiberMaterial(fiberIdx);
            Concrete_gpu* concreteMat = dynamic_cast<Concrete_gpu*>(mat);
            if (concreteMat == nullptr) {
                GPULogger::Error("GPUPreprocessor", "OpenSees fiber is not Concrete_gpu at index " +
                    std::to_string(fiberIdx) + " (SecCell " + std::to_string(i) + ")");
                return -1;
            }
            double E0_base = concreteMat->getE0();  // Base elastic modulus for CMUs in this SecCell
            sectionData.secCellGeometry[i * 4 + 3] = E0_base;  // base elastic modulus
        }

#ifdef OPENSEES_GPU_ENABLED
        // Allocate GPU memory for 3D section data
        size_t geometrySize = sectionData.numSecCells * 4 * sizeof(double);        // 4 values per SecCell
        size_t totalCMUs = static_cast<size_t>(sectionData.numSecCells) * static_cast<size_t>(sectionData.numCMUs);
        size_t stressSize = sectionData.numSecCells * 2 * sizeof(double);          // 2 values per SecCell
        size_t resultsSize = 9 * sizeof(double);                                   // 9 section results
        size_t strainHistorySize = sectionData.numSecCells * sizeof(double);       // 1 value per SecCell

        // Allocate geometry buffer
        cudaError_t err1 = cudaMalloc(&sectionData.d_secCellGeometry, geometrySize);
        if (err1 != cudaSuccess) {
            GPULogger::Error("GPUPreprocessor", "Failed to allocate geometry for 3D section " + std::to_string(sectionID));
            return -1;
        }

        // Allocate SoA CMU state arrays (20 arrays: 10 trial + 10 committed)
        if (!AllocateSoAStates3D(sectionData)) {
            GPULogger::Error("GPUPreprocessor", "Failed to allocate SoA state arrays for 3D section " + std::to_string(sectionID));
            cudaFree(sectionData.d_secCellGeometry);
            return -1;
        }

        // Allocate other buffers
        cudaError_t err4 = cudaMalloc(&sectionData.d_secCellStress, stressSize);
        cudaError_t err5 = cudaMalloc(&sectionData.d_sectionResults, resultsSize);
        cudaError_t err6 = cudaMalloc(&sectionData.d_secCellStrainPrev, strainHistorySize);
        cudaError_t err7 = cudaMalloc(&sectionData.d_secCellStrainPrevCommitted, strainHistorySize);

        if (err4 != cudaSuccess || err5 != cudaSuccess || err6 != cudaSuccess || err7 != cudaSuccess) {
            GPULogger::Error("GPUPreprocessor", "GPU memory allocation failed for 3D section " +
                std::to_string(sectionID));
            FreeSoAStates3D(sectionData);
            cudaFree(sectionData.d_secCellGeometry);
            return -1;
        }

        // Upload geometry data
        cudaMemcpy(sectionData.d_secCellGeometry, sectionData.secCellGeometry.data(),
                   geometrySize, cudaMemcpyHostToDevice);

        // Upload fiberParamSetIDs (multi-parameter set support, identical to 2D)
        sectionData.fiberParamSetIDs = section->getFiberParamSetIDs();

        // P0 FIX: Validate all paramSetIDs are loaded
        for (int i = 0; i < sectionData.fiberParamSetIDs.size(); i++) {
            int paramID = sectionData.fiberParamSetIDs[i];
            if (paramID == 0) {
                opserr << "ERROR: Fiber " << i << " in section " << sectionID
                       << " has paramSetID=0 (not initialized)" << endln;
                return -1;
            }
            if (hostParamSets.find(paramID) == hostParamSets.end()) {
                opserr << "ERROR: Fiber " << i << " in section " << sectionID
                       << " uses paramSetID=" << paramID
                       << " which has not been loaded via gpuLoadDamageData" << endln;
                opserr << "Please load parameter set " << paramID
                       << " before registering section" << endln;
                return -1;
            }
        }

        // P1 FIX: Map paramSetID to contiguous array index (1-indexed for GPU compatibility)
        std::vector<int> mappedParamSetIDs(sectionData.fiberParamSetIDs.size());
        for (int i = 0; i < sectionData.fiberParamSetIDs.size(); i++) {
            int originalParamSetID = sectionData.fiberParamSetIDs[i];
            int arrayIndex = paramSetIDToIndexMap[originalParamSetID];
            mappedParamSetIDs[i] = arrayIndex + 1;  // Convert to 1-indexed for kernel compatibility
        }

        size_t paramSetIDsSize = sectionData.numSecCells * sizeof(int);
        cudaMalloc(&sectionData.d_fiberParamSetIDs, paramSetIDsSize);
        cudaMemcpy(sectionData.d_fiberParamSetIDs, mappedParamSetIDs.data(),
            paramSetIDsSize, cudaMemcpyHostToDevice);

        // Initialize CMU states using SoA structures
        CMUStatesSoA soa_states;
        soa_states.d_c = sectionData.d_cmuStates_d_c;
        soa_states.d_t = sectionData.d_cmuStates_d_t;
        soa_states.u_pl = sectionData.d_cmuStates_u_pl;
        soa_states.u_pl_max = sectionData.d_cmuStates_u_pl_max;
        soa_states.u_pl_min = sectionData.d_cmuStates_u_pl_min;
        soa_states.x_max = sectionData.d_cmuStates_x_max;
        soa_states.x_min = sectionData.d_cmuStates_x_min;
        soa_states.f_thre_max = sectionData.d_cmuStates_f_thre_max;
        soa_states.f_thre_min = sectionData.d_cmuStates_f_thre_min;
        soa_states.F_prev = sectionData.d_cmuStates_F_prev;
        // NEW 9 energy states
        soa_states.W_dissipated_pos = sectionData.d_cmuStates_W_dissipated_pos;
        soa_states.W_dissipated_neg = sectionData.d_cmuStates_W_dissipated_neg;
        soa_states.W_friction_pos = sectionData.d_cmuStates_W_friction_pos;
        soa_states.W_friction_neg = sectionData.d_cmuStates_W_friction_neg;
        soa_states.W_plastic_pos = sectionData.d_cmuStates_W_plastic_pos;
        soa_states.W_plastic_neg = sectionData.d_cmuStates_W_plastic_neg;
        soa_states.energy_direction = sectionData.d_cmuStates_energy_direction;
        soa_states.f_peak_pos = sectionData.d_cmuStates_f_peak_pos;
        soa_states.e_state_prev = sectionData.d_cmuStates_e_state_prev;

        initializeCMUStates3D(&soa_states, sectionData.numSecCells,
                             sectionData.numCMUs, sectionData.d_secCellGeometry,
                             sectionData.d_fiberParamSetIDs, d_allParamSets);

        // Copy to committed states
        CMUStatesSoA soa_statesP;
        soa_statesP.d_c = sectionData.d_cmuStatesP_d_c;
        soa_statesP.d_t = sectionData.d_cmuStatesP_d_t;
        soa_statesP.u_pl = sectionData.d_cmuStatesP_u_pl;
        soa_statesP.u_pl_max = sectionData.d_cmuStatesP_u_pl_max;
        soa_statesP.u_pl_min = sectionData.d_cmuStatesP_u_pl_min;
        soa_statesP.x_max = sectionData.d_cmuStatesP_x_max;
        soa_statesP.x_min = sectionData.d_cmuStatesP_x_min;
        soa_statesP.f_thre_max = sectionData.d_cmuStatesP_f_thre_max;
        soa_statesP.f_thre_min = sectionData.d_cmuStatesP_f_thre_min;
        soa_statesP.F_prev = sectionData.d_cmuStatesP_F_prev;
        // NEW 9 energy states
        soa_statesP.W_dissipated_pos = sectionData.d_cmuStatesP_W_dissipated_pos;
        soa_statesP.W_dissipated_neg = sectionData.d_cmuStatesP_W_dissipated_neg;
        soa_statesP.W_friction_pos = sectionData.d_cmuStatesP_W_friction_pos;
        soa_statesP.W_friction_neg = sectionData.d_cmuStatesP_W_friction_neg;
        soa_statesP.W_plastic_pos = sectionData.d_cmuStatesP_W_plastic_pos;
        soa_statesP.W_plastic_neg = sectionData.d_cmuStatesP_W_plastic_neg;
        soa_statesP.energy_direction = sectionData.d_cmuStatesP_energy_direction;
        soa_statesP.f_peak_pos = sectionData.d_cmuStatesP_f_peak_pos;
        soa_statesP.e_state_prev = sectionData.d_cmuStatesP_e_state_prev;

        commitCMUStates(&soa_statesP, &soa_states, sectionData.numSecCells, sectionData.numCMUs);

        cudaMemset(sectionData.d_secCellStrainPrev, 0, strainHistorySize);
        cudaMemset(sectionData.d_secCellStrainPrevCommitted, 0, strainHistorySize);

        sectionData.gpuDataUploaded = true;

        // User-visible upload completion message (SoA layout: 20 arrays for CMU states)
        size_t singleStateSize = totalCMUs * sizeof(double);
        size_t totalSoASize = 20 * singleStateSize;
        std::ostringstream oss;
        oss << "GPU Upload: 3D Section " << sectionID
            << " with " << sectionData.numSecCells << " SecCells ("
            << totalCMUs << " CMUs) uploaded (SoA layout: "
            << (geometrySize + totalSoASize + strainHistorySize * 2) / 1024ULL << " KB)";
        opserr << oss.str().c_str() << endln;
#endif

        registeredSections3D[sectionID] = sectionData;
        GPULogger::Info("GPUPreprocessor", "3D section registered successfully with ID " +
            std::to_string(sectionID) + ", SecCells: " + std::to_string(sectionData.numSecCells));

        return sectionID;
    }
    catch (const std::exception& e) {
        GPULogger::Error("GPUPreprocessor", "Exception during 3D section registration: " + std::string(e.what()));
        return -1;
    }
}

void GPUPreprocessor::ComputeSection3D(int sectionID, double eps0, double kappa_z, double kappa_y,
                                       double* N, double* My, double* Mz,
                                       double* K11, double* K12, double* K13,
                                       double* K22, double* K23, double* K33) {
    if (!IsGPUEnabled()) {
        GPULogger::Error("GPUPreprocessor", "GPU not enabled, cannot compute 3D section " +
            std::to_string(sectionID));
        throw std::runtime_error("GPU computation required but GPU not enabled for 3D section");
    }

    auto it = registeredSections3D.find(sectionID);
    if (it == registeredSections3D.end()) {
        GPULogger::Error("GPUPreprocessor", "3D Section ID not found: " + std::to_string(sectionID));
        throw std::runtime_error("GPU 3D section not registered: " + std::to_string(sectionID));
    }

    const GPUSection3DData& sectionData = it->second;

    if (!sectionData.gpuDataUploaded) {
        GPULogger::Error("GPUPreprocessor", "GPU data not uploaded for 3D section " +
            std::to_string(sectionID));
        throw std::runtime_error("GPU data not ready for 3D section " + std::to_string(sectionID));
    }

#ifdef OPENSEES_GPU_ENABLED
    // Construct SoA structures from device pointers (trial states)
    CMUStatesSoA soa_states;
    soa_states.d_c = sectionData.d_cmuStates_d_c;
    soa_states.d_t = sectionData.d_cmuStates_d_t;
    soa_states.u_pl = sectionData.d_cmuStates_u_pl;
    soa_states.u_pl_max = sectionData.d_cmuStates_u_pl_max;
    soa_states.u_pl_min = sectionData.d_cmuStates_u_pl_min;
    soa_states.x_max = sectionData.d_cmuStates_x_max;
    soa_states.x_min = sectionData.d_cmuStates_x_min;
    soa_states.f_thre_max = sectionData.d_cmuStates_f_thre_max;
    soa_states.f_thre_min = sectionData.d_cmuStates_f_thre_min;
    soa_states.F_prev = sectionData.d_cmuStates_F_prev;
    // NEW 9 energy states
    soa_states.W_dissipated_pos = sectionData.d_cmuStates_W_dissipated_pos;
    soa_states.W_dissipated_neg = sectionData.d_cmuStates_W_dissipated_neg;
    soa_states.W_friction_pos = sectionData.d_cmuStates_W_friction_pos;
    soa_states.W_friction_neg = sectionData.d_cmuStates_W_friction_neg;
    soa_states.W_plastic_pos = sectionData.d_cmuStates_W_plastic_pos;
    soa_states.W_plastic_neg = sectionData.d_cmuStates_W_plastic_neg;
    soa_states.energy_direction = sectionData.d_cmuStates_energy_direction;
    soa_states.f_peak_pos = sectionData.d_cmuStates_f_peak_pos;
    soa_states.e_state_prev = sectionData.d_cmuStates_e_state_prev;

    // CRITICAL: Restore trial states from committed states before each computation
    // This ensures setTrialStrain() is idempotent (required by OpenSees framework)
    size_t totalCMUs = static_cast<size_t>(sectionData.numSecCells) * static_cast<size_t>(sectionData.numCMUs);
    size_t floatStateSize3D = totalCMUs * sizeof(float);
    size_t intStateSize = totalCMUs * sizeof(int);

    // Copy 17 float state arrays from committed to trial
    cudaMemcpy(sectionData.d_cmuStates_d_c, sectionData.d_cmuStatesP_d_c, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_d_t, sectionData.d_cmuStatesP_d_t, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_u_pl, sectionData.d_cmuStatesP_u_pl, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_u_pl_max, sectionData.d_cmuStatesP_u_pl_max, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_u_pl_min, sectionData.d_cmuStatesP_u_pl_min, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_x_max, sectionData.d_cmuStatesP_x_max, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_x_min, sectionData.d_cmuStatesP_x_min, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_f_thre_max, sectionData.d_cmuStatesP_f_thre_max, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_f_thre_min, sectionData.d_cmuStatesP_f_thre_min, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_F_prev, sectionData.d_cmuStatesP_F_prev, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_W_dissipated_pos, sectionData.d_cmuStatesP_W_dissipated_pos, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_W_dissipated_neg, sectionData.d_cmuStatesP_W_dissipated_neg, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_W_friction_pos, sectionData.d_cmuStatesP_W_friction_pos, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_W_friction_neg, sectionData.d_cmuStatesP_W_friction_neg, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_W_plastic_pos, sectionData.d_cmuStatesP_W_plastic_pos, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_W_plastic_neg, sectionData.d_cmuStatesP_W_plastic_neg, floatStateSize3D, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_f_peak_pos, sectionData.d_cmuStatesP_f_peak_pos, floatStateSize3D, cudaMemcpyDeviceToDevice);
    // Copy 2 int state arrays
    cudaMemcpy(sectionData.d_cmuStates_energy_direction, sectionData.d_cmuStatesP_energy_direction, intStateSize, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sectionData.d_cmuStates_e_state_prev, sectionData.d_cmuStatesP_e_state_prev, intStateSize, cudaMemcpyDeviceToDevice);

    // Launch 3D GPU kernel (SoA layout, multi-parameter set support)
    // CORRECTED: Pass curvatures in correct order matching OpenSees convention
    // deforms(1) corresponds to first curvature (for -y*curv term)
    // deforms(2) corresponds to second curvature (for +z*curv term)
    bool success = launchDamagePlasticity3DSectionKernel(
        sectionData.numSecCells, sectionData.numCMUs,
        sectionData.d_secCellGeometry,
        &soa_states,  // SoA CMU trial states (void* cast)
        sectionData.d_secCellStrainPrev,  // Trial strain history
        sectionData.d_secCellStrainPrevCommitted,  // Committed strain history (read-only)
        eps0, kappa_z, kappa_y,  // CORRECTED: kappa_z (deforms(1)), kappa_y (deforms(2))
        sectionData.d_secCellStress, sectionData.d_sectionResults,
        sectionData.d_fiberParamSetIDs, // paramSetID for each SecCell (NEW)
        d_allParamSets                // All parameter sets in global memory (NEW)
    );

    if (!success) {
        GPULogger::Error("GPUPreprocessor", "3D GPU kernel execution failed for section " +
            std::to_string(sectionID));
        throw std::runtime_error("3D GPU computation failed for section " + std::to_string(sectionID));
    }

    // Copy 3D results from GPU to host
    double hostResults[9];  // [N, Mz, My, K11, K12, K13, K22, K23, K33] - CORRECTED ORDER
    cudaMemcpy(hostResults, sectionData.d_sectionResults, 9 * sizeof(double), cudaMemcpyDeviceToHost);

    // Extract results to output parameters (CORRECTED: match OpenSees convention)
    *N = hostResults[0];      // Axial force
    *Mz = hostResults[1];     // Moment about z-axis (OpenSees sData[1])
    *My = hostResults[2];     // Moment about y-axis (OpenSees sData[2])
    *K11 = hostResults[3];    // âˆ‚N/âˆ‚Îµâ‚€
    *K12 = hostResults[4];    // âˆ‚N/âˆ‚Îºy
    *K13 = hostResults[5];    // âˆ‚N/âˆ‚Îºz
    *K22 = hostResults[6];    // âˆ‚My/âˆ‚Îºy
    *K23 = hostResults[7];    // âˆ‚My/âˆ‚Îºz
    *K33 = hostResults[8];    // âˆ‚Mz/âˆ‚Îºz
#endif
}

bool GPUPreprocessor::UnregisterSection3D(int sectionID) {
    auto it = registeredSections3D.find(sectionID);
    if (it != registeredSections3D.end()) {
#ifdef OPENSEES_GPU_ENABLED
        GPUSection3DData& sectionData = it->second;

        // Free geometry buffer
        if (sectionData.d_secCellGeometry) cudaFree(sectionData.d_secCellGeometry);

        // Free SoA CMU state arrays (20 arrays: 10 trial + 10 committed)
        FreeSoAStates3D(sectionData);

        // Free other buffers
        if (sectionData.d_secCellStress) cudaFree(sectionData.d_secCellStress);
        if (sectionData.d_sectionResults) cudaFree(sectionData.d_sectionResults);
        if (sectionData.d_secCellStrainPrev) cudaFree(sectionData.d_secCellStrainPrev);
        if (sectionData.d_secCellStrainPrevCommitted) cudaFree(sectionData.d_secCellStrainPrevCommitted);

        // Free parameter set ID mapping (multi-parameter set support, identical to 2D)
        if (sectionData.d_fiberParamSetIDs) {
            cudaError_t err8 = cudaFree(sectionData.d_fiberParamSetIDs);
            if (err8 != cudaSuccess) {
                GPULogger::Error("GPUPreprocessor", "Failed to free GPU fiberParamSetIDs memory for 3D section " +
                    std::to_string(sectionID) + ": " + cudaGetErrorString(err8));
            }
        }
#endif

        registeredSections3D.erase(it);
        GPULogger::Info("GPUPreprocessor", "3D section " + std::to_string(sectionID) +
            " unregistered and GPU resources freed");
        return true;
    }

    GPULogger::Warning("GPUPreprocessor", "3D section " + std::to_string(sectionID) +
        " not found during unregistration");
    return false;
}

const std::map<int, GPUSection3DData>& GPUPreprocessor::GetRegisteredSections3D() {
    return registeredSections3D;
}

