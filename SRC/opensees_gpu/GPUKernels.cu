#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>
#include <algorithm> 
#include <cstdio>

#define CUDA_CHECK_ERROR(call) \
      do { \
          cudaError_t err = call; \
          if (err != cudaSuccess) { \
              fprintf(stderr, "CUDA error at %s:%d - %s\n", \
                  __FILE__, __LINE__, cudaGetErrorString(err)); \
              return false; \
          } \
      } while(0)

#define CUDA_CHECK_ERROR_CTX(call, context) \
      do { \
          cudaError_t err = call; \
          if (err != cudaSuccess) { \
              fprintf(stderr, "CUDA error in %s() at %s:%d - %s (operation: %s)\n", \
                  __FUNCTION__, __FILE__, __LINE__, cudaGetErrorString(err), context); \
              return false; \
          } \
      } while(0)

#define CUDA_CHECK_ERROR_VOID(call) \
      do { \
          cudaError_t err = call; \
          if (err != cudaSuccess) { \
              fprintf(stderr, "CUDA error at %s:%d - %s\n", \
                  __FILE__, __LINE__, cudaGetErrorString(err)); \
              return; \
          } \
      } while(0)

#define CUDA_CHECK_KERNEL() \
      do { \
          cudaError_t err = cudaGetLastError(); \
          if (err != cudaSuccess) { \
              fprintf(stderr, "CUDA kernel launch error at %s:%d - %s\n", \
                  __FILE__, __LINE__, cudaGetErrorString(err)); \
              return false; \
          } \
          err = cudaDeviceSynchronize(); \
          if (err != cudaSuccess) { \
              fprintf(stderr, "CUDA kernel execution error at %s:%d - %s\n", \
                  __FILE__, __LINE__, cudaGetErrorString(err)); \
              return false; \
          } \
      } while(0)

#define CUDA_CHECK_KERNEL_CTX(kernel_name) \
      do { \
          cudaError_t err = cudaGetLastError(); \
          if (err != cudaSuccess) { \
              fprintf(stderr, "CUDA kernel launch error in %s() at %s:%d - %s (kernel: %s)\n", \
                  __FUNCTION__, __FILE__, __LINE__, cudaGetErrorString(err), kernel_name); \
              return false; \
          } \
          err = cudaDeviceSynchronize(); \
          if (err != cudaSuccess) { \
              fprintf(stderr, "CUDA kernel execution error in %s() at %s:%d - %s (kernel: %s)\n", \
                  __FUNCTION__, __FILE__, __LINE__, cudaGetErrorString(err), kernel_name); \
              return false; \
          } \
      } while(0)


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

// Constant memory for global damage parameters (energy-based model)
__constant__ double c_s_c;              // Compression damage coefficient
__constant__ double c_s_t;              // Tension damage coefficient
__constant__ double c_s_friction_pos;   // Friction coefficient (positive direction)
__constant__ double c_s_friction_neg;   // Friction coefficient (negative direction)
__constant__ double c_s_u_pl_pos;       // Positive plastic strain limit coefficient
__constant__ double c_s_u_pl_neg;       // Negative plastic strain limit coefficient
__constant__ double c_p_decay;          // Power-law exponent for plastic bound expansion

#define MAX_CMU_CONSTANT_MEMORY 1000

// SoA (Structure of Arrays) layout for CMU states - Energy-based damage model
// Design: Separate array for each state variable to enable coalesced memory access
// Memory layout: All CMUs' d_c values consecutive, then all d_t values, etc.
// Performance benefit: Adjacent threads access adjacent memory locations â†’ hardware memory coalescing
// Total: 19 state arrays (17 float* + 2 int*)
struct CMUStatesSoA {
    // Original 10 states (float32 for bandwidth efficiency)
    float* d_c;            // Compression damage [totalCMUs]
    float* d_t;            // Tension damage [totalCMUs]
    float* u_pl;           // Plastic strain [totalCMUs]
    float* u_pl_max;       // Maximum plastic strain [totalCMUs]
    float* u_pl_min;       // Minimum plastic strain [totalCMUs]
    float* x_max;          // Maximum strain envelope [totalCMUs]
    float* x_min;          // Minimum strain envelope [totalCMUs]
    float* f_thre_max;     // Maximum force threshold [totalCMUs]
    float* f_thre_min;     // Minimum force threshold [totalCMUs]
    float* F_prev;         // Previous force [totalCMUs]
    // NEW 9 energy states (7 float + 2 int)
    float* W_dissipated_pos;   // Dissipated energy (positive direction) [totalCMUs]
    float* W_dissipated_neg;   // Dissipated energy (negative direction) [totalCMUs]
    float* W_friction_pos;     // Friction energy (positive direction) [totalCMUs]
    float* W_friction_neg;     // Friction energy (negative direction) [totalCMUs]
    float* W_plastic_pos;      // Plastic energy (positive direction) [totalCMUs]
    float* W_plastic_neg;      // Plastic energy (negative direction) [totalCMUs]
    int* energy_direction;     // Energy calculation direction flag [totalCMUs]
    float* f_peak_pos;         // Peak force (positive, updatable) [totalCMUs]
    int* e_state_prev;         // Previous elastic-plastic state [totalCMUs]
};

// Energy-based damage plasticity constitutive calculation function (SoA layout)
// Algorithm migrated from PyCUDA fiber_section.cu â€” float32 CMU computation, double GP accumulation
__device__ void computeCMUDamagePlasticity(
    float delta,           // Strain increment (float32 for micro-unit computation)
    double delta_d,        // Strain increment (float64 for near-zero threshold check)
    CMUStatesSoA soa_states,   // Pass by value - SoA structure with 19 state array pointers
    int globalCMUID,      // Global CMU index for SoA array access
    float E0_eff,          // Effective elastic modulus (cast from double at call site)
    const CMUDamageParams& params,  // CMU-specific heterogeneity parameters (8 fields)
    float* stress,         // Output: stress (float, caller accumulates in double)
    float* tangent         // Output: tangent (float, caller accumulates in double)
) {
    // Get CMU-specific heterogeneity parameters (float32)
    const float strain0_pos_val = params.strain0_pos;
    const float strain0_neg_val = params.strain0_neg;
    const float alpha_pos_val = params.alpha_pos;
    const float alpha_neg_val = params.alpha_neg;
    const float W_total_pos = params.W_total_pos;
    const float W_total_neg = params.W_total_neg;
    const float strain_peak_pos = params.strain_peak_pos;

    // Get global damage parameters from constant memory (cast to float32)
    const float s_c = (float)c_s_c;
    const float s_t = (float)c_s_t;
    const float s_friction_pos = (float)c_s_friction_pos;
    const float s_friction_neg = (float)c_s_friction_neg;
    const float s_u_pl_pos = (float)c_s_u_pl_pos;
    const float s_u_pl_neg = (float)c_s_u_pl_neg;
    const float p_decay = (float)c_p_decay;

    // Read CMU state variables from SoA arrays (float32, coalesced memory access)
    float Fp      = soa_states.F_prev[globalCMUID];
    float upl     = soa_states.u_pl[globalCMUID];
    float upl_min = soa_states.u_pl_min[globalCMUID];
    float upl_max = soa_states.u_pl_max[globalCMUID];
    float Dc      = soa_states.d_c[globalCMUID];
    float Dt      = soa_states.d_t[globalCMUID];
    const float Dc_committed = Dc;  // committed damage (for monotonicity floor, matches fiber_section.cu)
    const float Dt_committed = Dt;
    float xmax    = soa_states.x_max[globalCMUID];
    float xmin    = soa_states.x_min[globalCMUID];
    float fmax    = soa_states.f_thre_max[globalCMUID];
    float fmin    = soa_states.f_thre_min[globalCMUID];

    // Read energy state variables (float32)
    float W_diss_p = soa_states.W_dissipated_pos[globalCMUID];
    float W_diss_n = soa_states.W_dissipated_neg[globalCMUID];
    float W_fric_p = soa_states.W_friction_pos[globalCMUID];
    float W_fric_n = soa_states.W_friction_neg[globalCMUID];
    float W_plas_p = soa_states.W_plastic_pos[globalCMUID];
    float W_plas_n = soa_states.W_plastic_neg[globalCMUID];
    int e_dir      = soa_states.energy_direction[globalCMUID];
    float f_peak_p = soa_states.f_peak_pos[globalCMUID];
    int e_st_prev  = soa_states.e_state_prev[globalCMUID];

    float Ftrial = Fp + E0_eff * delta;
    int e_state = 1;

    // Skip full plasticity computation if delta negligible (float64 check for precision)
    // Matches fiber_section.cu: threshold 1e-14, stress carries committed force only
    if (fabs(delta_d) < 1e-14) {
        *stress = Fp;
        *tangent = (float)e_st_prev * E0_eff;
        return;
    }

    // Calculate friction damage
    float d_friction_pos = W_fric_p / W_total_pos;
    d_friction_pos = fminf(d_friction_pos, 0.9999f);
    float d_friction_neg = W_fric_n / W_total_neg;
    d_friction_neg = fminf(d_friction_neg, 0.9999f);

    // Calculate threshold forces with friction damage
    float f_thre_max_new = (1.0f - s_c * Dc) * fmax * (1.0f - d_friction_pos);
    float f_thre_min_new = (1.0f - s_t * Dt) * fmin * (1.0f - d_friction_neg);

    // Friction force (depends on energy_direction)
    float friction = 0.0f;
    if (e_dir == 1 && Dt < 0.99f) {
        friction = s_friction_pos * (1.0f - s_c * Dc) * f_peak_p;
    } else if (e_dir == 0 && Dc < 0.99f) {
        friction = s_friction_neg * (1.0f - s_c * Dc) * f_peak_p;
    }

    // ========== POSITIVE LOADING (delta > 0) ==========
    if (delta > 0.0f) {
        // State: on backbone (upl == upl_max)
        if (fabsf(upl - upl_max) < 1e-12f) {
            if (Dt >= 0.99f) {
                e_state = 0;
                Ftrial = 0.0f;
                upl += delta + Fp / E0_eff;
                upl_max = upl;
                e_dir = 1;
            }
            if (Ftrial > f_thre_max_new) {
                e_state = 0;
                float delta_x = delta - (f_thre_max_new - Fp) / E0_eff;
                xmax += delta_x;
                fmax = E0_eff * xmax * expf((1.0f - xmax / strain0_pos_val) * alpha_pos_val);
                Ftrial = (1.0f - s_c * Dc) * fmax * (1.0f - d_friction_pos);

                // Energy dissipation
                float W_external = delta_x * (f_thre_max_new + Ftrial) / 2.0f;
                float W_elastic_start = 0.5f * f_thre_max_new * f_thre_max_new / E0_eff;
                float W_elastic_end = 0.5f * Ftrial * Ftrial / E0_eff;
                float delta_W_plastic = W_external - (W_elastic_end - W_elastic_start);
                W_plas_p += fabsf(delta_W_plastic);
                W_diss_p = W_plas_p + W_fric_p;

                float delta_u_pl = delta - (Ftrial - Fp) / E0_eff;
                if (xmax >= strain_peak_pos) {
                    f_peak_p = fmax;
                }

                float Dt_prev = Dt;
                Dt = W_diss_p / W_total_pos;
                Dt = fminf(Dt, 0.9999f);
                float Dt_strength = 1.0f - fmax / (xmax * E0_eff);
                if (Dt_strength > 0.9999f) Dt = 0.9999f;

                upl += delta_u_pl;
                upl_max = upl;
                float Dt_avg = (Dt + Dt_prev) / 2.0f;
                upl_min += s_u_pl_pos * powf(1.0f - Dt_avg, p_decay) * delta_u_pl;
                e_dir = 1;
            }
        }
        // Friction-controlled states
        else if (Ftrial > friction) {
            float upl_try = upl + delta - (friction - Fp) / E0_eff;
            if (upl_try <= upl_max) {
                e_state = 0;
                Ftrial = friction;
                float delta_u = upl_try - upl;
                float friction_work = fabsf(friction * delta_u);

                if (e_dir == 1) {
                    float Dt_prev = Dt;
                    W_fric_p += friction_work;
                    W_diss_p += friction_work;
                    Dt = W_diss_p / W_total_pos;
                    Dt = fminf(Dt, 0.9999f);
                    float Dt_avg = (Dt_prev + Dt) / 2.0f;
                    upl_min += s_u_pl_pos * powf(1.0f - Dt_avg, p_decay) * delta_u;
                } else {
                    float Dc_prev = Dc;
                    W_fric_n += friction_work;
                    W_diss_n += friction_work;
                    Dc = W_diss_n / W_total_neg;
                    Dc = fminf(Dc, 0.9999f);
                    float Dc_avg = (Dc_prev + Dc) / 2.0f;
                    upl_min += s_u_pl_neg * powf(1.0f - Dc_avg, p_decay) * delta_u;
                }
                upl = upl_try;
            } else {
                e_state = 0;
                float slip_distance = upl_max - upl;
                float friction_work = fabsf(friction * slip_distance);

                if (e_dir == 1) {
                    float Dt_before = Dt;
                    W_fric_p += friction_work;
                    W_diss_p += friction_work;
                    Dt = W_diss_p / W_total_pos;
                    Dt = fminf(Dt, 0.9999f);
                    float Dt_avg = (Dt_before + Dt) / 2.0f;
                    upl_min += s_u_pl_pos * powf(1.0f - Dt_avg, p_decay) * slip_distance;
                } else {
                    float Dc_before = Dc;
                    W_fric_n += friction_work;
                    W_diss_n += friction_work;
                    Dc = W_diss_n / W_total_neg;
                    Dc = fminf(Dc, 0.9999f);
                    float Dc_avg = (Dc_before + Dc) / 2.0f;
                    upl_min += s_u_pl_neg * powf(1.0f - Dc_avg, p_decay) * slip_distance;
                }

                float delta_new = upl_try - upl_max;
                Ftrial = friction + E0_eff * delta_new;

                if (Dt >= 0.99f) {
                    e_state = 0;
                    Ftrial = 0.0f;
                    upl += delta + Fp / E0_eff;
                    upl_max = upl;
                    e_dir = 1;
                }

                if (Ftrial <= f_thre_max_new) {
                    float delta_u_pl = delta - (Ftrial - Fp) / E0_eff;
                    upl += delta_u_pl;
                    upl_max = upl;
                } else {
                    float d_fric_updated = W_fric_p / W_total_pos;
                    d_fric_updated = fminf(d_fric_updated, 0.9999f);

                    float delta_x = delta_new - (f_thre_max_new - friction) / E0_eff;
                    xmax += delta_x;
                    fmax = E0_eff * xmax * expf((1.0f - xmax / strain0_pos_val) * alpha_pos_val);
                    Ftrial = (1.0f - s_c * Dc) * fmax * (1.0f - d_fric_updated);

                    float W_external = delta_x * (f_thre_max_new + Ftrial) / 2.0f;
                    float W_elastic_start = 0.5f * f_thre_max_new * f_thre_max_new / E0_eff;
                    float W_elastic_end = 0.5f * Ftrial * Ftrial / E0_eff;
                    float delta_W_plastic = W_external - (W_elastic_end - W_elastic_start);
                    W_plas_p += fabsf(delta_W_plastic);
                    W_diss_p = W_plas_p + W_fric_p;

                    float delta_u_pl = delta - (Ftrial - Fp) / E0_eff;
                    if (xmax >= strain_peak_pos) f_peak_p = fmax;

                    float Dt_prev = Dt;
                    Dt = W_diss_p / W_total_pos;
                    Dt = fminf(Dt, 0.9999f);
                    float Dt_strength = 1.0f - fmax / (xmax * E0_eff);
                    if (Dt_strength > 0.9999f) Dt = 0.9999f;

                    upl += delta_u_pl;
                    upl_max = upl;
                    float Dt_avg = (Dt + Dt_prev) / 2.0f;
                    upl_min += s_u_pl_pos * powf(1.0f - Dt_avg, p_decay) * delta_x;
                    e_dir = 1;
                }
            }
        }
    }
    // ========== NEGATIVE LOADING (delta < 0) ==========
    else {
        if (fabsf(upl - upl_min) < 1e-12f) {
            if (Dc >= 0.99f) {
                e_state = 0;
                Ftrial = 0.0f;
                upl += delta + Fp / E0_eff;
                upl_min = upl;
                e_dir = 0;
            }
            if (Ftrial < f_thre_min_new) {
                e_state = 0;
                float delta_x = delta - (f_thre_min_new - Fp) / E0_eff;
                xmin += delta_x;
                fmin = E0_eff * xmin * expf((1.0f - xmin / strain0_neg_val) * alpha_neg_val);
                Ftrial = (1.0f - s_t * Dt) * fmin * (1.0f - d_friction_neg);

                float W_external = fabsf(delta_x) * (fabsf(f_thre_min_new) + fabsf(Ftrial)) / 2.0f;
                float W_elastic_start = 0.5f * f_thre_min_new * f_thre_min_new / E0_eff;
                float W_elastic_end = 0.5f * Ftrial * Ftrial / E0_eff;
                float delta_W_plastic = W_external - (W_elastic_end - W_elastic_start);
                W_plas_n += fabsf(delta_W_plastic);
                W_diss_n = W_plas_n + W_fric_n;

                float delta_u_pl = delta - (Ftrial - Fp) / E0_eff;
                float Dc_prev = Dc;
                Dc = W_diss_n / W_total_neg;
                Dc = fminf(Dc, 0.9999f);
                float Dc_strength = 1.0f - fmin / (xmin * E0_eff);
                if (Dc_strength > 0.9999f) Dc = 0.9999f;

                upl += delta_u_pl;
                upl_min = upl;
                float Dc_avg = (Dc + Dc_prev) / 2.0f;
                upl_max += s_u_pl_neg * powf(1.0f - Dc_avg, p_decay) * delta_u_pl;
                e_dir = 0;
            }
        }
        else if (Ftrial < -friction) {
            float upl_try = upl + delta - ((-friction) - Fp) / E0_eff;
            if (upl_try >= upl_min) {
                e_state = 0;
                Ftrial = -friction;
                float delta_u = upl_try - upl;
                float friction_work = fabsf(friction * delta_u);

                if (e_dir == 0) {
                    float Dc_prev = Dc;
                    W_fric_n += friction_work;
                    W_diss_n += friction_work;
                    Dc = W_diss_n / W_total_neg;
                    Dc = fminf(Dc, 0.9999f);
                    float Dc_avg = (Dc_prev + Dc) / 2.0f;
                    upl_max += s_u_pl_neg * powf(1.0f - Dc_avg, p_decay) * delta_u;
                } else {
                    float Dt_prev = Dt;
                    W_fric_p += friction_work;
                    W_diss_p += friction_work;
                    Dt = W_diss_p / W_total_pos;
                    Dt = fminf(Dt, 0.9999f);
                    float Dt_avg = (Dt_prev + Dt) / 2.0f;
                    upl_max += s_u_pl_pos * powf(1.0f - Dt_avg, p_decay) * delta_u;
                }
                upl = upl_try;
            } else {
                e_state = 0;
                float slip_distance = upl_min - upl;
                float friction_work = fabsf(friction * slip_distance);

                if (e_dir == 0) {
                    float Dc_before = Dc;
                    W_fric_n += friction_work;
                    W_diss_n += friction_work;
                    Dc = W_diss_n / W_total_neg;
                    Dc = fminf(Dc, 0.9999f);
                    float Dc_avg = (Dc_before + Dc) / 2.0f;
                    upl_max += s_u_pl_neg * powf(1.0f - Dc_avg, p_decay) * slip_distance;
                } else {
                    float Dt_before = Dt;
                    W_fric_p += friction_work;
                    W_diss_p += friction_work;
                    Dt = W_diss_p / W_total_pos;
                    Dt = fminf(Dt, 0.9999f);
                    float Dt_avg = (Dt_before + Dt) / 2.0f;
                    upl_max += s_u_pl_pos * powf(1.0f - Dt_avg, p_decay) * slip_distance;
                }

                float delta_new = upl_try - upl_min;
                Ftrial = -friction + E0_eff * delta_new;

                if (Dc >= 0.99f) {
                    e_state = 0;
                    Ftrial = 0.0f;
                    upl += delta + Fp / E0_eff;
                    upl_min = upl;
                    e_dir = 0;
                }

                if (Ftrial >= f_thre_min_new) {
                    float delta_u_pl = delta - (Ftrial - Fp) / E0_eff;
                    upl += delta_u_pl;
                    upl_min = upl;
                } else {
                    float d_fric_updated = W_fric_n / W_total_neg;
                    d_fric_updated = fminf(d_fric_updated, 0.9999f);

                    float delta_x = delta_new - (f_thre_min_new + friction) / E0_eff;
                    xmin += delta_x;
                    fmin = E0_eff * xmin * expf((1.0f - xmin / strain0_neg_val) * alpha_neg_val);
                    Ftrial = (1.0f - s_t * Dt) * fmin * (1.0f - d_fric_updated);

                    float W_external = fabsf(delta_x) * (fabsf(f_thre_min_new) + fabsf(Ftrial)) / 2.0f;
                    float W_elastic_start = 0.5f * f_thre_min_new * f_thre_min_new / E0_eff;
                    float W_elastic_end = 0.5f * Ftrial * Ftrial / E0_eff;
                    float delta_W_plastic = W_external - (W_elastic_end - W_elastic_start);
                    W_plas_n += fabsf(delta_W_plastic);
                    W_diss_n = W_plas_n + W_fric_n;

                    float delta_u_pl = delta - (Ftrial - Fp) / E0_eff;
                    float Dc_prev = Dc;
                    Dc = W_diss_n / W_total_neg;
                    Dc = fminf(Dc, 0.9999f);
                    float Dc_strength = 1.0f - fmin / (xmin * E0_eff);
                    if (Dc_strength > 0.9999f) Dc = 0.9999f;

                    upl += delta_u_pl;
                    upl_min = upl;
                    float Dc_avg = (Dc + Dc_prev) / 2.0f;
                    upl_max += s_u_pl_neg * powf(1.0f - Dc_avg, p_decay) * delta_x;
                    e_dir = 0;
                }
            }
        }
    }

    // Enforce damage monotonicity (irreversibility) vs committed state (matches fiber_section.cu)
    Dt = fmaxf(Dt, Dt_committed);
    Dc = fmaxf(Dc, Dc_committed);

    // Update all 19 state variables to SoA arrays (float32)
    soa_states.d_c[globalCMUID] = Dc;
    soa_states.d_t[globalCMUID] = Dt;
    soa_states.u_pl[globalCMUID] = upl;
    soa_states.u_pl_max[globalCMUID] = upl_max;
    soa_states.u_pl_min[globalCMUID] = upl_min;
    soa_states.x_max[globalCMUID] = xmax;
    soa_states.x_min[globalCMUID] = xmin;
    soa_states.f_thre_max[globalCMUID] = fmax;
    soa_states.f_thre_min[globalCMUID] = fmin;
    soa_states.F_prev[globalCMUID] = Ftrial;
    // Energy states
    soa_states.W_dissipated_pos[globalCMUID] = W_diss_p;
    soa_states.W_dissipated_neg[globalCMUID] = W_diss_n;
    soa_states.W_friction_pos[globalCMUID] = W_fric_p;
    soa_states.W_friction_neg[globalCMUID] = W_fric_n;
    soa_states.W_plastic_pos[globalCMUID] = W_plas_p;
    soa_states.W_plastic_neg[globalCMUID] = W_plas_n;
    soa_states.energy_direction[globalCMUID] = e_dir;
    soa_states.f_peak_pos[globalCMUID] = f_peak_p;
    soa_states.e_state_prev[globalCMUID] = e_state;

    // Return results (float32 throughout CMU calculation, double accumulation at GP level)
    *stress = Ftrial;
    *tangent = (float)e_state * E0_eff;
}

// CMU state variable initialization kernel for 2D sections (SoA layout, energy-based model)
__global__ void initializeCMUStatesKernel2D(
    CMUStatesSoA soa_states,  // Pass by value - CUDA handles device memory
    int numSecCells,
    int numCMUs,
    const double* d_cellElasticModuli,
    const int* d_fiberParamSetIDs,      // paramSetID for each SecCell
    const CMUDamageParams* d_allParamSets  // All parameter sets in global memory
) {
    int secCellIdx = blockIdx.x;
    int tid = threadIdx.x;

    if (secCellIdx >= numSecCells) return;

    // 2D data layout: [y, area, E0_base] - access E0_base at index 2
    double E_cell = d_cellElasticModuli[secCellIdx * 3 + 2];

    // Numerical stability: prevent zero elastic modulus
    if (fabs(E_cell) < 1e-12) {
        E_cell = 1e-12;
    }

    // Get parameter set ID for this SecCell
    int paramSetID = d_fiberParamSetIDs[secCellIdx];
    int paramSetOffset = (paramSetID - 1) * numCMUs;  // paramSetID is 1-indexed

    for (int cmuIdx = tid; cmuIdx < numCMUs; cmuIdx += blockDim.x) {
        int globalCMUID = secCellIdx * numCMUs + cmuIdx;

        // Get initial parameters from global memory (float32)
        CMUDamageParams params = d_allParamSets[paramSetOffset + cmuIdx];
        float strain_pos_init = params.strain0_pos;
        float strain_neg_init = params.strain0_neg;
        float E_cell_f = (float)E_cell;

        // Initialize original 10 state arrays (float32)
        soa_states.d_c[globalCMUID] = 0.0f;
        soa_states.d_t[globalCMUID] = 0.0f;
        soa_states.u_pl[globalCMUID] = 0.0f;
        soa_states.u_pl_max[globalCMUID] = 0.0f;
        soa_states.u_pl_min[globalCMUID] = 0.0f;
        soa_states.x_max[globalCMUID] = strain_pos_init;
        soa_states.x_min[globalCMUID] = strain_neg_init;
        soa_states.f_thre_max[globalCMUID] = E_cell_f * strain_pos_init;
        soa_states.f_thre_min[globalCMUID] = E_cell_f * strain_neg_init;
        soa_states.F_prev[globalCMUID] = 0.0f;

        // Initialize NEW 9 energy state arrays (float32)
        soa_states.W_dissipated_pos[globalCMUID] = 0.0f;
        soa_states.W_dissipated_neg[globalCMUID] = 0.0f;
        soa_states.W_friction_pos[globalCMUID] = 0.0f;
        soa_states.W_friction_neg[globalCMUID] = 0.0f;
        soa_states.W_plastic_pos[globalCMUID] = 0.0f;
        soa_states.W_plastic_neg[globalCMUID] = 0.0f;
        soa_states.energy_direction[globalCMUID] = 1;  // Initial direction: positive
        soa_states.f_peak_pos[globalCMUID] = params.f_peak_pos_init;  // From txt column 7
        soa_states.e_state_prev[globalCMUID] = 1;  // Initial state: elastic
    }
}

// CMU state variable initialization kernel for 3D sections (SoA layout, energy-based model)
__global__ void initializeCMUStatesKernel3D(
    CMUStatesSoA soa_states,  // Pass by value
    int numSecCells,
    int numCMUs,
    const double* d_cellElasticModuli,
    const int* d_fiberParamSetIDs,      // paramSetID for each SecCell
    const CMUDamageParams* d_allParamSets  // All parameter sets in global memory
) {
    int secCellIdx = blockIdx.x;
    int tid = threadIdx.x;

    if (secCellIdx >= numSecCells) return;

    // 3D data layout: [y, z, area, E0_base] - access E0_base at index 3
    double E_cell = d_cellElasticModuli[secCellIdx * 4 + 3];

    // Numerical stability: prevent zero elastic modulus
    if (fabs(E_cell) < 1e-12) {
        E_cell = 1e-12;
    }

    // Get parameter set ID for this SecCell
    int paramSetID = d_fiberParamSetIDs[secCellIdx];
    int paramSetOffset = (paramSetID - 1) * numCMUs;  // paramSetID is 1-indexed

    for (int cmuIdx = tid; cmuIdx < numCMUs; cmuIdx += blockDim.x) {
        int globalCMUID = secCellIdx * numCMUs + cmuIdx;

        // Get initial parameters from global memory (float32)
        CMUDamageParams params = d_allParamSets[paramSetOffset + cmuIdx];
        float strain_pos_init = params.strain0_pos;
        float strain_neg_init = params.strain0_neg;
        float E_cell_f = (float)E_cell;

        // Initialize original 10 state arrays (float32)
        soa_states.d_c[globalCMUID] = 0.0f;
        soa_states.d_t[globalCMUID] = 0.0f;
        soa_states.u_pl[globalCMUID] = 0.0f;
        soa_states.u_pl_max[globalCMUID] = 0.0f;
        soa_states.u_pl_min[globalCMUID] = 0.0f;
        soa_states.x_max[globalCMUID] = strain_pos_init;
        soa_states.x_min[globalCMUID] = strain_neg_init;
        soa_states.f_thre_max[globalCMUID] = E_cell_f * strain_pos_init;
        soa_states.f_thre_min[globalCMUID] = E_cell_f * strain_neg_init;
        soa_states.F_prev[globalCMUID] = 0.0f;

        // Initialize NEW 9 energy state arrays (float32)
        soa_states.W_dissipated_pos[globalCMUID] = 0.0f;
        soa_states.W_dissipated_neg[globalCMUID] = 0.0f;
        soa_states.W_friction_pos[globalCMUID] = 0.0f;
        soa_states.W_friction_neg[globalCMUID] = 0.0f;
        soa_states.W_plastic_pos[globalCMUID] = 0.0f;
        soa_states.W_plastic_neg[globalCMUID] = 0.0f;
        soa_states.energy_direction[globalCMUID] = 1;  // Initial direction: positive
        soa_states.f_peak_pos[globalCMUID] = params.f_peak_pos_init;  // From txt column 7
        soa_states.e_state_prev[globalCMUID] = 1;  // Initial state: elastic
    }
}


// Kernel 1: CMU constitutive calculation + SecCell reduction (energy-based model)
__global__ void computeSecCellStress2D(
    int numSecCells,
    int numCMUs,
    double* d_secCellGeometry,  // [y, area, E0_base] per SecCell
    CMUStatesSoA soa_states,    // Pass by value - SoA structure with 19 state array pointers
    double* d_secCellStrainPrev, // SecCell strain history [numSecCells] - trial state
    double* d_secCellStrainPrevCommitted, // SecCell strain history [numSecCells] - committed state (read-only)
    double eps0, double kappa,
    double* d_secCellStress,    // [total_stress, total_tangent] per SecCell
    const int* d_fiberParamSetIDs,      // paramSetID for each SecCell
    const CMUDamageParams* d_allParamSets  // All parameter sets in global memory
) {
    int secCellIdx = blockIdx.x;
    int tid = threadIdx.x;

    if (secCellIdx >= numSecCells) return;

    // SecCell-level strain calculation (double precision for accumulation)
    double secCellY = d_secCellGeometry[secCellIdx * 3 + 0];
    double strain_current = eps0 - secCellY * kappa;
    double strain_prev = d_secCellStrainPrevCommitted[secCellIdx];  // Read from committed state
    double delta = strain_current - strain_prev;  // Double precision for CMU calculation
    double E0_eff = d_secCellGeometry[secCellIdx * 3 + 2];

    // Update SecCell trial strain history (only thread 0 to avoid race conditions)
    if (tid == 0) {
        d_secCellStrainPrev[secCellIdx] = strain_current;  // Update trial state
    }

    // Get parameter set ID for this SecCell
    int paramSetID = d_fiberParamSetIDs[secCellIdx];
    int paramSetOffset = (paramSetID - 1) * numCMUs;  // paramSetID is 1-indexed

    // Shared memory for 512-thread reduction (double precision for accuracy)
    __shared__ double shared_stress[512];
    __shared__ double shared_tangent[512];

    double thread_stress = 0.0;
    double thread_tangent = 0.0;

    // Cast SecCell-level doubles to float for CMU computation
    float delta_f   = (float)delta;
    float E0_eff_f  = (float)E0_eff;

    for (int cmuIdx = tid; cmuIdx < numCMUs; cmuIdx += blockDim.x) {
        int globalCMUID = secCellIdx * numCMUs + cmuIdx;

        // Get CMU-specific parameters from global memory
        CMUDamageParams params = d_allParamSets[paramSetOffset + cmuIdx];

        // CMU energy-based damage plasticity constitutive calculation (float32)
        float stress_f, tangent_f;
        computeCMUDamagePlasticity(
            delta_f,        // float32: strain increment for micro-unit computation
            delta,          // float64: strain increment for near-zero threshold check
            soa_states,     // SoA structure with 19 float32 state arrays
            globalCMUID,    // Global CMU index
            E0_eff_f,       // float: elastic modulus (cast from double)
            params,         // CMU-specific parameters (float32 fields)
            &stress_f, &tangent_f  // Output: float32
        );

        // Accumulate in double at GP level
        thread_stress  += (double)stress_f;
        thread_tangent += (double)tangent_f;
    }

    shared_stress[tid] = thread_stress;
    shared_tangent[tid] = thread_tangent;

    __syncthreads();

    // 512-thread reduction (double precision GP accumulation)
    for (int stride = 256; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_stress[tid] += shared_stress[tid + stride];
            shared_tangent[tid] += shared_tangent[tid + stride];
        }
        __syncthreads();
    }

    // Write SecCell total stress and total stiffness (double precision)
    if (tid == 0) {
        d_secCellStress[secCellIdx * 2 + 0] = shared_stress[0];
        d_secCellStress[secCellIdx * 2 + 1] = shared_tangent[0];
    }
}


// Kernel 2: SecCell to Section integration
__global__ void computeSectionForces2D(
    int numSecCells,
    double* d_secCellGeometry,  // [y, area, E0] per SecCell
    double* d_secCellStress,    // [total_stress, total_tangent] per SecCell
    double* d_sectionResults    // [N, M, K11, K12, K22] for Section
) {
    int tid = threadIdx.x;

    __shared__ double shared_N[512], shared_M[512];
    __shared__ double shared_K11[512], shared_K12[512], shared_K22[512];

    double thread_N = 0, thread_M = 0;
    double thread_K11 = 0, thread_K12 = 0, thread_K22 = 0;

    for (int secCellIdx = tid; secCellIdx < numSecCells; secCellIdx += blockDim.x) {
        double secCellY = d_secCellGeometry[secCellIdx * 3 + 0];
        double secCellArea = d_secCellGeometry[secCellIdx * 3 + 1];

        double totalStress = d_secCellStress[secCellIdx * 2 + 0];
        double totalTangent = d_secCellStress[secCellIdx * 2 + 1];

        // Compute SecCell contribution to Section (note sign convention)
        double force = totalStress * secCellArea;
        double moment = force * (-secCellY);        // Correction: multiply by -1
        double k11 = totalTangent * secCellArea;
        double k12 = k11 * (-secCellY);             // Correction: multiply by -1
        double k22 = k12 * (-secCellY);

        thread_N += force;
        thread_M += moment;
        thread_K11 += k11;
        thread_K12 += k12;
        thread_K22 += k22;
    }

    shared_N[tid] = thread_N;
    shared_M[tid] = thread_M;
    shared_K11[tid] = thread_K11;
    shared_K12[tid] = thread_K12;
    shared_K22[tid] = thread_K22;

    __syncthreads();

    for (int stride = 256; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_N[tid] += shared_N[tid + stride];
            shared_M[tid] += shared_M[tid + stride];
            shared_K11[tid] += shared_K11[tid + stride];
            shared_K12[tid] += shared_K12[tid + stride];
            shared_K22[tid] += shared_K22[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_sectionResults[0] = shared_N[0];
        d_sectionResults[1] = shared_M[0];
        d_sectionResults[2] = shared_K11[0];
        d_sectionResults[3] = shared_K12[0];
        d_sectionResults[4] = shared_K22[0];
    }
}

extern "C" {
    // Upload global damage parameters to constant memory (energy-based model)
    bool uploadDamageParameters(
        double s_c, double s_t,
        double s_friction_pos, double s_friction_neg,
        double s_u_pl_pos, double s_u_pl_neg,
        double p_decay
    ) {
        // Upload global damage parameters to constant memory (double precision)
        CUDA_CHECK_ERROR_CTX(cudaMemcpyToSymbol(c_s_c, &s_c, sizeof(double)),
            "uploading compression strength coefficient");
        CUDA_CHECK_ERROR_CTX(cudaMemcpyToSymbol(c_s_t, &s_t, sizeof(double)),
            "uploading tension strength coefficient");
        CUDA_CHECK_ERROR_CTX(cudaMemcpyToSymbol(c_s_friction_pos, &s_friction_pos, sizeof(double)),
            "uploading positive friction coefficient");
        CUDA_CHECK_ERROR_CTX(cudaMemcpyToSymbol(c_s_friction_neg, &s_friction_neg, sizeof(double)),
            "uploading negative friction coefficient");
        CUDA_CHECK_ERROR_CTX(cudaMemcpyToSymbol(c_s_u_pl_pos, &s_u_pl_pos, sizeof(double)),
            "uploading s_u_pl_pos");
        CUDA_CHECK_ERROR_CTX(cudaMemcpyToSymbol(c_s_u_pl_neg, &s_u_pl_neg, sizeof(double)),
            "uploading s_u_pl_neg");
        CUDA_CHECK_ERROR_CTX(cudaMemcpyToSymbol(c_p_decay, &p_decay, sizeof(double)),
            "uploading p_decay");

        return true;
    }

    // Two-stage kernel launch (SoA layout, multi-parameter set support)
    bool launchDamagePlasticity2DSectionKernel(
        int numSecCells,
        int numCMUs,
        double* d_secCellGeometry,
        void* soa_states_ptr,           // CMUStatesSoA* (passed as void* from C++ header)
        double* d_secCellStrainPrev,
        double* d_secCellStrainPrevCommitted,  // Committed strain history (read-only in kernel)
        double eps0, double kappa,
        double* d_secCellStress,
        double* d_sectionResults,
        const int* d_fiberParamSetIDs,      // paramSetID for each SecCell (NEW)
        const CMUDamageParams* d_allParamSets  // All parameter sets in global memory (NEW)
    ) {
        if (numSecCells <= 0 || numCMUs <= 0) {
            fprintf(stderr, "Error: Invalid parameters numSecCells=%d, numCMUs=%d\n",
                numSecCells, numCMUs);
            return false;
        }
        if (!d_secCellGeometry || !soa_states_ptr || !d_secCellStrainPrev || !d_secCellStrainPrevCommitted ||
            !d_secCellStress || !d_sectionResults || !d_fiberParamSetIDs || !d_allParamSets) {
            fprintf(stderr, "Error: NULL pointer parameters in kernel launch\n");
            return false;
        }

        // Cast void* to CMUStatesSoA* for kernel call
        CMUStatesSoA* soa_states_host = reinterpret_cast<CMUStatesSoA*>(soa_states_ptr);

        // Kernel 1: CMU to SecCell
        int numBlocks1 = numSecCells;
        int threadsPerBlock1 = 512;

        // Pass structure by value - kernel receives a copy with device pointers
        computeSecCellStress2D<<<numBlocks1, threadsPerBlock1>>>(
            numSecCells, numCMUs, d_secCellGeometry,
            *soa_states_host, d_secCellStrainPrev, d_secCellStrainPrevCommitted,
            eps0, kappa, d_secCellStress,
            d_fiberParamSetIDs, d_allParamSets  // Pass new parameters
        );
        CUDA_CHECK_KERNEL_CTX("computeSecCellStress2D");

        // Kernel 2: SecCell to Section
        int numBlocks2 = 1;
        int threadsPerBlock2 = 512;

        computeSectionForces2D << <numBlocks2, threadsPerBlock2 >> > (
            numSecCells, d_secCellGeometry, d_secCellStress, d_sectionResults
            );
        CUDA_CHECK_KERNEL_CTX("computeSectionForces2D");
        return true;
    }

    // State variable initialization interface for 2D sections (SoA layout, multi-parameter set support)
    bool initializeCMUStates2D(
        void* soa_states_ptr,
        int numSecCells,
        int numCMUs,
        const double* d_cellElasticModuli,
        const int* d_fiberParamSetIDs,      // paramSetID for each SecCell (NEW)
        const CMUDamageParams* d_allParamSets  // All parameter sets in global memory (NEW)
    ) {
        if (!soa_states_ptr) {
            fprintf(stderr, "Error: NULL soa_states_ptr in initializeCMUStates2D\n");
            return false;
        }
        if (!d_fiberParamSetIDs || !d_allParamSets) {
            fprintf(stderr, "Error: NULL parameter set pointers in initializeCMUStates2D\n");
            return false;
        }

        CMUStatesSoA* soa_states_host = reinterpret_cast<CMUStatesSoA*>(soa_states_ptr);

        dim3 block(512);
        dim3 grid(numSecCells);

        // Pass structure by value - kernel receives a copy with device pointers
        initializeCMUStatesKernel2D<<<grid, block>>>(
            *soa_states_host, numSecCells, numCMUs, d_cellElasticModuli,
            d_fiberParamSetIDs, d_allParamSets  // Pass new parameters
        );
        CUDA_CHECK_KERNEL();
        return true;
    }

    // State variable initialization interface for 3D sections (SoA layout, multi-parameter set support)
    bool initializeCMUStates3D(
        void* soa_states_ptr,
        int numSecCells,
        int numCMUs,
        const double* d_cellElasticModuli,
        const int* d_fiberParamSetIDs,      // paramSetID for each SecCell (NEW)
        const CMUDamageParams* d_allParamSets  // All parameter sets in global memory (NEW)
    ) {
        if (!soa_states_ptr) {
            fprintf(stderr, "Error: NULL soa_states_ptr in initializeCMUStates3D\n");
            return false;
        }
        if (!d_fiberParamSetIDs || !d_allParamSets) {
            fprintf(stderr, "Error: NULL parameter set pointers in initializeCMUStates3D\n");
            return false;
        }

        CMUStatesSoA* soa_states_host = reinterpret_cast<CMUStatesSoA*>(soa_states_ptr);

        dim3 block(512);
        dim3 grid(numSecCells);

        // Pass structure by value - kernel receives a copy with device pointers
        initializeCMUStatesKernel3D<<<grid, block>>>(
            *soa_states_host, numSecCells, numCMUs, d_cellElasticModuli,
            d_fiberParamSetIDs, d_allParamSets  // Pass new parameters
        );
        CUDA_CHECK_KERNEL();
        return true;
    }

    // State commit interface (SoA layout - copy 19 arrays: 17 float + 2 int)
    bool commitCMUStates(
        void* soa_statesP_ptr,      // committed states
        const void* soa_states_ptr, // trial states
        int numSecCells,
        int numCMUs
    ) {
        if (!soa_statesP_ptr || !soa_states_ptr) {
            fprintf(stderr, "Error: NULL pointer in commitCMUStates\n");
            return false;
        }
        if (numSecCells <= 0 || numCMUs <= 0) {
            fprintf(stderr, "Error: Invalid parameters in commitCMUStates\n");
            return false;
        }

        CMUStatesSoA* soa_statesP = reinterpret_cast<CMUStatesSoA*>(soa_statesP_ptr);
        const CMUStatesSoA* soa_states = reinterpret_cast<const CMUStatesSoA*>(soa_states_ptr);

        size_t floatStateSize = numSecCells * numCMUs * sizeof(float);
        size_t intStateSize = numSecCells * numCMUs * sizeof(int);

        // Copy 17 float32 state arrays from trial to committed
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->d_c, soa_states->d_c, floatStateSize, cudaMemcpyDeviceToDevice), "commit d_c");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->d_t, soa_states->d_t, floatStateSize, cudaMemcpyDeviceToDevice), "commit d_t");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->u_pl, soa_states->u_pl, floatStateSize, cudaMemcpyDeviceToDevice), "commit u_pl");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->u_pl_max, soa_states->u_pl_max, floatStateSize, cudaMemcpyDeviceToDevice), "commit u_pl_max");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->u_pl_min, soa_states->u_pl_min, floatStateSize, cudaMemcpyDeviceToDevice), "commit u_pl_min");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->x_max, soa_states->x_max, floatStateSize, cudaMemcpyDeviceToDevice), "commit x_max");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->x_min, soa_states->x_min, floatStateSize, cudaMemcpyDeviceToDevice), "commit x_min");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->f_thre_max, soa_states->f_thre_max, floatStateSize, cudaMemcpyDeviceToDevice), "commit f_thre_max");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->f_thre_min, soa_states->f_thre_min, floatStateSize, cudaMemcpyDeviceToDevice), "commit f_thre_min");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->F_prev, soa_states->F_prev, floatStateSize, cudaMemcpyDeviceToDevice), "commit F_prev");
        // NEW 7 float32 energy states
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->W_dissipated_pos, soa_states->W_dissipated_pos, floatStateSize, cudaMemcpyDeviceToDevice), "commit W_dissipated_pos");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->W_dissipated_neg, soa_states->W_dissipated_neg, floatStateSize, cudaMemcpyDeviceToDevice), "commit W_dissipated_neg");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->W_friction_pos, soa_states->W_friction_pos, floatStateSize, cudaMemcpyDeviceToDevice), "commit W_friction_pos");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->W_friction_neg, soa_states->W_friction_neg, floatStateSize, cudaMemcpyDeviceToDevice), "commit W_friction_neg");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->W_plastic_pos, soa_states->W_plastic_pos, floatStateSize, cudaMemcpyDeviceToDevice), "commit W_plastic_pos");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->W_plastic_neg, soa_states->W_plastic_neg, floatStateSize, cudaMemcpyDeviceToDevice), "commit W_plastic_neg");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->f_peak_pos, soa_states->f_peak_pos, floatStateSize, cudaMemcpyDeviceToDevice), "commit f_peak_pos");
        // NEW 2 int energy states
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->energy_direction, soa_states->energy_direction, intStateSize, cudaMemcpyDeviceToDevice), "commit energy_direction");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_statesP->e_state_prev, soa_states->e_state_prev, intStateSize, cudaMemcpyDeviceToDevice), "commit e_state_prev");

        return true;
    }

    // Roll back to last commit state (committed to trial) - SoA layout
    bool revertToLastCommitCMUStates(
        void* soa_states_ptr,       // trial state (destination)
        const void* soa_statesP_ptr, // committed state (source)
        int numSecCells,
        int numCMUs
    ) {
        if (!soa_states_ptr || !soa_statesP_ptr) {
            fprintf(stderr, "Error: NULL pointer in revertToLastCommitCMUStates\n");
            return false;
        }
        if (numSecCells <= 0 || numCMUs <= 0) {
            fprintf(stderr, "Error: Invalid parameters in revertToLastCommitCMUStates\n");
            return false;
        }

        CMUStatesSoA* soa_states = reinterpret_cast<CMUStatesSoA*>(soa_states_ptr);
        const CMUStatesSoA* soa_statesP = reinterpret_cast<const CMUStatesSoA*>(soa_statesP_ptr);

        size_t floatStateSize = numSecCells * numCMUs * sizeof(float);
        size_t intStateSize = numSecCells * numCMUs * sizeof(int);

        // Copy 17 float32 state arrays from committed to trial
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->d_c, soa_statesP->d_c, floatStateSize, cudaMemcpyDeviceToDevice), "revert d_c");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->d_t, soa_statesP->d_t, floatStateSize, cudaMemcpyDeviceToDevice), "revert d_t");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->u_pl, soa_statesP->u_pl, floatStateSize, cudaMemcpyDeviceToDevice), "revert u_pl");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->u_pl_max, soa_statesP->u_pl_max, floatStateSize, cudaMemcpyDeviceToDevice), "revert u_pl_max");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->u_pl_min, soa_statesP->u_pl_min, floatStateSize, cudaMemcpyDeviceToDevice), "revert u_pl_min");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->x_max, soa_statesP->x_max, floatStateSize, cudaMemcpyDeviceToDevice), "revert x_max");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->x_min, soa_statesP->x_min, floatStateSize, cudaMemcpyDeviceToDevice), "revert x_min");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->f_thre_max, soa_statesP->f_thre_max, floatStateSize, cudaMemcpyDeviceToDevice), "revert f_thre_max");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->f_thre_min, soa_statesP->f_thre_min, floatStateSize, cudaMemcpyDeviceToDevice), "revert f_thre_min");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->F_prev, soa_statesP->F_prev, floatStateSize, cudaMemcpyDeviceToDevice), "revert F_prev");
        // NEW 7 float32 energy states
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->W_dissipated_pos, soa_statesP->W_dissipated_pos, floatStateSize, cudaMemcpyDeviceToDevice), "revert W_dissipated_pos");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->W_dissipated_neg, soa_statesP->W_dissipated_neg, floatStateSize, cudaMemcpyDeviceToDevice), "revert W_dissipated_neg");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->W_friction_pos, soa_statesP->W_friction_pos, floatStateSize, cudaMemcpyDeviceToDevice), "revert W_friction_pos");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->W_friction_neg, soa_statesP->W_friction_neg, floatStateSize, cudaMemcpyDeviceToDevice), "revert W_friction_neg");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->W_plastic_pos, soa_statesP->W_plastic_pos, floatStateSize, cudaMemcpyDeviceToDevice), "revert W_plastic_pos");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->W_plastic_neg, soa_statesP->W_plastic_neg, floatStateSize, cudaMemcpyDeviceToDevice), "revert W_plastic_neg");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->f_peak_pos, soa_statesP->f_peak_pos, floatStateSize, cudaMemcpyDeviceToDevice), "revert f_peak_pos");
        // NEW 2 int energy states
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->energy_direction, soa_statesP->energy_direction, intStateSize, cudaMemcpyDeviceToDevice), "revert energy_direction");
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(soa_states->e_state_prev, soa_statesP->e_state_prev, intStateSize, cudaMemcpyDeviceToDevice), "revert e_state_prev");

        return true;
    }

    // Roll back to initial state for 2D sections (SoA layout, multi-parameter set support)
    bool revertToStartCMUStates2D(
        void* soa_states_ptr,
        void* soa_statesP_ptr,
        int numSecCells,
        int numCMUs,
        const double* d_cellElasticModuli,
        const int* d_fiberParamSetIDs,      // paramSetID for each SecCell (NEW)
        const CMUDamageParams* d_allParamSets  // All parameter sets in global memory (NEW)
    ) {
        // Reinitialize trial state
        if (!initializeCMUStates2D(soa_states_ptr, numSecCells, numCMUs, d_cellElasticModuli,
                                  d_fiberParamSetIDs, d_allParamSets)) {
            return false;
        }

        // Synchronize initial state to commit using commitCMUStates
        if (!commitCMUStates(soa_statesP_ptr, soa_states_ptr, numSecCells, numCMUs)) {
            return false;
        }

        return true;
    }

    // Roll back to initial state for 3D sections (SoA layout, multi-parameter set support)
    bool revertToStartCMUStates3D(
        void* soa_states_ptr,
        void* soa_statesP_ptr,
        int numSecCells,
        int numCMUs,
        const double* d_cellElasticModuli,
        const int* d_fiberParamSetIDs,      // paramSetID for each SecCell (NEW)
        const CMUDamageParams* d_allParamSets  // All parameter sets in global memory (NEW)
    ) {
        // Reinitialize trial state
        if (!initializeCMUStates3D(soa_states_ptr, numSecCells, numCMUs, d_cellElasticModuli,
                                  d_fiberParamSetIDs, d_allParamSets)) {
            return false;
        }

        // Synchronize initial state to commit using commitCMUStates
        if (!commitCMUStates(soa_statesP_ptr, soa_states_ptr, numSecCells, numCMUs)) {
            return false;
        }

        return true;
    }

    // SecCell strain history state management functions
    bool commitSecCellStrainHistory(
        double* d_secCellStrainPrevCommitted,  // destination: committed state backup
        const double* d_secCellStrainPrev,     // source: trial state
        int numSecCells
    ) {
        if (!d_secCellStrainPrevCommitted || !d_secCellStrainPrev) {
            fprintf(stderr, "Error: NULL pointer in commitSecCellStrainHistory\n");
            return false;
        }
        if (numSecCells <= 0) {
            fprintf(stderr, "Error: Invalid numSecCells=%d in commitSecCellStrainHistory\n", numSecCells);
            return false;
        }

        // Copy trial strain history to committed backup
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(d_secCellStrainPrevCommitted, d_secCellStrainPrev,
            numSecCells * sizeof(double), cudaMemcpyDeviceToDevice),
            "copying trial strain history to committed backup");
        return true;
    }

    bool revertSecCellStrainHistory(
        double* d_secCellStrainPrev,           // destination: trial state (to be restored)
        const double* d_secCellStrainPrevCommitted, // source: committed state backup
        int numSecCells
    ) {
        if (!d_secCellStrainPrev || !d_secCellStrainPrevCommitted) {
            fprintf(stderr, "Error: NULL pointer in revertSecCellStrainHistory\n");
            return false;
        }
        if (numSecCells <= 0) {
            fprintf(stderr, "Error: Invalid numSecCells=%d in revertSecCellStrainHistory\n", numSecCells);
            return false;
        }

        // Restore trial strain history from committed backup
        CUDA_CHECK_ERROR_CTX(cudaMemcpy(d_secCellStrainPrev, d_secCellStrainPrevCommitted,
            numSecCells * sizeof(double), cudaMemcpyDeviceToDevice),
            "restoring trial strain history from committed backup");
        return true;
    }

    // ============ 3D GPU Kernel Extensions ============
    // Design principle: Maintain identical state management as 2D, extend only computation dimensions
    // Key changes: 3D strain calculation, 3D moment calculation, 4Ã—4 stiffness matrix assembly

    // 3D Kernel 1: CMU constitutive calculation + SecCell reduction (energy-based model)
    // Reuses existing CMU damage-plasticity model, extends only strain calculation to 3D
    __global__ void computeSecCellStress3D(
        int numSecCells,
        int numCMUs,
        double* d_secCellGeometry,  // [y, z, area, E0_base] per SecCell (4 values per cell)
        CMUStatesSoA soa_states,    // Pass by value - SoA structure with 19 state array pointers
        double* d_secCellStrainPrev, // SecCell strain history [numSecCells] - trial state
        double* d_secCellStrainPrevCommitted, // SecCell strain history [numSecCells] - committed state (read-only)
        double eps0, double d1, double d2,  // 3D section deformation: d1=deforms(1), d2=deforms(2)
        double* d_secCellStress,    // Identical to 2D: [total_stress, total_tangent] per SecCell
        const int* d_fiberParamSetIDs,      // paramSetID for each SecCell
        const CMUDamageParams* d_allParamSets  // All parameter sets in global memory
    ) {
        int secCellIdx = blockIdx.x;
        int tid = threadIdx.x;

        if (secCellIdx >= numSecCells) return;

        // 3D strain calculation (double precision for accumulation)
        double secCellY = d_secCellGeometry[secCellIdx * 4 + 0];
        double secCellZ = d_secCellGeometry[secCellIdx * 4 + 1];
        double strain_current = eps0 - secCellY * d1 + secCellZ * d2;

        double strain_prev = d_secCellStrainPrevCommitted[secCellIdx];  // Read from committed state
        double delta = strain_current - strain_prev;  // Double precision for CMU calculation
        double E0_eff = d_secCellGeometry[secCellIdx * 4 + 3];

        // Update SecCell trial strain history (only thread 0 to avoid race conditions)
        if (tid == 0) {
            d_secCellStrainPrev[secCellIdx] = strain_current;  // Update trial state
        }

        // Get parameter set ID for this SecCell
        int paramSetID = d_fiberParamSetIDs[secCellIdx];
        int paramSetOffset = (paramSetID - 1) * numCMUs;  // paramSetID is 1-indexed

        // Shared memory for reduction (double precision for accuracy)
        __shared__ double shared_stress[512];
        __shared__ double shared_tangent[512];

        double thread_stress = 0.0;
        double thread_tangent = 0.0;

        // Cast SecCell-level doubles to float for CMU computation
        float delta_f  = (float)delta;
        float E0_eff_f = (float)E0_eff;

        // CMU constitutive loop: reuses energy-based damage-plasticity model (float32)
        for (int cmuIdx = tid; cmuIdx < numCMUs; cmuIdx += blockDim.x) {
            int globalCMUID = secCellIdx * numCMUs + cmuIdx;

            // Get CMU-specific parameters from global memory
            CMUDamageParams params = d_allParamSets[paramSetOffset + cmuIdx];

            // CMU energy-based damage plasticity constitutive calculation (float32)
            float stress_f, tangent_f;
            computeCMUDamagePlasticity(
                delta_f,        // float32: strain increment for micro-unit computation
                delta,          // float64: strain increment for near-zero threshold check
                soa_states,     // SoA structure with 19 float32 state arrays
                globalCMUID,    // Global CMU index
                E0_eff_f,       // float: elastic modulus (cast from double)
                params,         // CMU-specific parameters (float32 fields)
                &stress_f, &tangent_f  // Output: float32
            );

            // Accumulate in double at GP level
            thread_stress  += (double)stress_f;
            thread_tangent += (double)tangent_f;
        }

        // Reduction: identical to 2D
        shared_stress[tid] = thread_stress;
        shared_tangent[tid] = thread_tangent;
        __syncthreads();

        for (int stride = 256; stride > 0; stride >>= 1) {
            if (tid < stride) {
                shared_stress[tid] += shared_stress[tid + stride];
                shared_tangent[tid] += shared_tangent[tid + stride];
            }
            __syncthreads();
        }

        // Output: identical to 2D format (already double precision)
        if (tid == 0) {
            d_secCellStress[secCellIdx * 2 + 0] = shared_stress[0];
            d_secCellStress[secCellIdx * 2 + 1] = shared_tangent[0];
        }
    }

    // 3D Kernel 2: SecCell to Section integration
    // Key extension: 3D moment calculation and 4Ã—4 stiffness matrix assembly
    __global__ void computeSectionForces3D(
        int numSecCells,
        double* d_secCellGeometry,  // [y, z, area, E0] per SecCell (4 values per cell)
        double* d_secCellStress,    // [total_stress, total_tangent] per SecCell (same as 2D)
        double* d_sectionResults    // [N, My, Mz, K11, K12, K13, K22, K23, K33] for 3D Section (9 values)
    ) {
        int tid = threadIdx.x;

        // Shared memory for 3D reduction (9 components)
        __shared__ double shared_N[512], shared_My[512], shared_Mz[512];
        __shared__ double shared_K11[512], shared_K12[512], shared_K13[512];
        __shared__ double shared_K22[512], shared_K23[512], shared_K33[512];

        // Thread-local accumulators
        double thread_N = 0, thread_My = 0, thread_Mz = 0;
        double thread_K11 = 0, thread_K12 = 0, thread_K13 = 0;
        double thread_K22 = 0, thread_K23 = 0, thread_K33 = 0;

        for (int secCellIdx = tid; secCellIdx < numSecCells; secCellIdx += blockDim.x) {
            double secCellY = d_secCellGeometry[secCellIdx * 4 + 0];  // y coordinate
            double secCellZ = d_secCellGeometry[secCellIdx * 4 + 1];  // z coordinate
            double secCellArea = d_secCellGeometry[secCellIdx * 4 + 2]; // area

            double totalStress = d_secCellStress[secCellIdx * 2 + 0];
            double totalTangent = d_secCellStress[secCellIdx * 2 + 1];

            // 3D force and moment calculation
            double force = totalStress * secCellArea;

            // CORRECTED moment calculation based on OpenSees sign convention:
            // My = moment about y-axis = F * z (positive z creates positive My)
            // Mz = moment about z-axis = F * (-y) (positive y creates negative Mz)
            double moment_y = force * secCellZ;      // My = F * z
            double moment_z = force * (-secCellY);   // Mz = F * (-y)

            // 3D stiffness matrix: Based on strain formula Îµ = Îµâ‚€ - yÂ·d1 + zÂ·d2
            // where d1=deforms(1), d2=deforms(2) (matching OpenSees FiberSection3d.cpp:493-500)
            double k11 = totalTangent * secCellArea;              // K11: âˆ‚N/âˆ‚Îµâ‚€ = EA
            double k12 = k11 * (-secCellY);                       // K12: âˆ‚N/âˆ‚d1 = EA * (-y)
            double k13 = k11 * secCellZ;                          // K13: âˆ‚N/âˆ‚d2 = EA * z

            // Cross terms (matches OpenSees kData[5], kData[6], kData[10]):
            double k22 = k12 * (-secCellY);                       // K22: âˆ‚Mz/âˆ‚d1 = (-y*EA)*(-y) = yÂ²*EA
            double k23 = k12 * secCellZ;                          // K23: âˆ‚Mz/âˆ‚d2 = (-y*EA)*z = -y*z*EA
            double k33 = k13 * secCellZ;                          // K33: âˆ‚My/âˆ‚d2 = (z*EA)*z = zÂ²*EA

            // Accumulate section contributions
            thread_N += force;
            thread_My += moment_y;
            thread_Mz += moment_z;
            thread_K11 += k11;
            thread_K12 += k12;
            thread_K13 += k13;
            thread_K22 += k22;
            thread_K23 += k23;
            thread_K33 += k33;
        }

        // Store in shared memory
        shared_N[tid] = thread_N;
        shared_My[tid] = thread_My;
        shared_Mz[tid] = thread_Mz;
        shared_K11[tid] = thread_K11;
        shared_K12[tid] = thread_K12;
        shared_K13[tid] = thread_K13;
        shared_K22[tid] = thread_K22;
        shared_K23[tid] = thread_K23;
        shared_K33[tid] = thread_K33;

        __syncthreads();

        // 9-component reduction
        for (int stride = 256; stride > 0; stride >>= 1) {
            if (tid < stride) {
                shared_N[tid] += shared_N[tid + stride];
                shared_My[tid] += shared_My[tid + stride];
                shared_Mz[tid] += shared_Mz[tid + stride];
                shared_K11[tid] += shared_K11[tid + stride];
                shared_K12[tid] += shared_K12[tid + stride];
                shared_K13[tid] += shared_K13[tid + stride];
                shared_K22[tid] += shared_K22[tid + stride];
                shared_K23[tid] += shared_K23[tid + stride];
                shared_K33[tid] += shared_K33[tid + stride];
            }
            __syncthreads();
        }

        // Write 3D section results: [N, Mz, My, K11, K12, K13, K22, K23, K33]
        // CORRECTED: Match OpenSees FiberSection3d convention (sData[1]=Mz, sData[2]=My)
        // Note: Torsion T and K44 are handled independently in FiberSection3dHybrid
        if (tid == 0) {
            d_sectionResults[0] = shared_N[0];       // Axial force
            d_sectionResults[1] = shared_Mz[0];      // Moment about z-axis (OpenSees sData[1])
            d_sectionResults[2] = shared_My[0];      // Moment about y-axis (OpenSees sData[2])
            d_sectionResults[3] = shared_K11[0];     // âˆ‚N/âˆ‚Îµâ‚€
            d_sectionResults[4] = shared_K12[0];     // âˆ‚N/âˆ‚Îºáµ§
            d_sectionResults[5] = shared_K13[0];     // âˆ‚N/âˆ‚Îºáµ¢
            d_sectionResults[6] = shared_K22[0];     // âˆ‚Mz/âˆ‚Îºz
            d_sectionResults[7] = shared_K23[0];     // âˆ‚Mz/âˆ‚Îºy
            d_sectionResults[8] = shared_K33[0];     // âˆ‚My/âˆ‚Îºy
        }
    }

    // 3D kernel launch interface (SoA layout, multi-parameter set support)
    // Maintains identical error handling and parameter validation as 2D version
    // CORRECTED: Parameter names match OpenSees convention (d1=deforms(1), d2=deforms(2))
    bool launchDamagePlasticity3DSectionKernel(
        int numSecCells,
        int numCMUs,
        double* d_secCellGeometry,      // [y, z, area, E0_base] per SecCell
        void* soa_states_ptr,           // CMUStatesSoA* (passed as void* from C++ header)
        double* d_secCellStrainPrev,    // SecCell strain history (trial)
        double* d_secCellStrainPrevCommitted,  // Committed strain history (read-only in kernel)
        double eps0, double d1, double d2,  // 3D section deformation: d1=deforms(1), d2=deforms(2)
        double* d_secCellStress,        // SecCell stress output - identical as 2D
        double* d_sectionResults,       // [N, Mz, My, K11, K12, K13, K22, K23, K33] - matches OpenSees
        const int* d_fiberParamSetIDs,      // paramSetID for each SecCell (NEW)
        const CMUDamageParams* d_allParamSets  // All parameter sets in global memory (NEW)
    ) {
        // Parameter validation: identical to 2D
        if (numSecCells <= 0 || numCMUs <= 0) {
            fprintf(stderr, "Error: Invalid parameters numSecCells=%d, numCMUs=%d in 3D kernel\n",
                numSecCells, numCMUs);
            return false;
        }
        if (!d_secCellGeometry || !soa_states_ptr || !d_secCellStrainPrev || !d_secCellStrainPrevCommitted ||
            !d_secCellStress || !d_sectionResults || !d_fiberParamSetIDs || !d_allParamSets) {
            fprintf(stderr, "Error: NULL pointer parameters in 3D kernel launch\n");
            return false;
        }

        // Cast void* to CMUStatesSoA* for kernel call
        CMUStatesSoA* soa_states_host = reinterpret_cast<CMUStatesSoA*>(soa_states_ptr);

        // Launch configuration: identical to 2D
        int numBlocks1 = numSecCells;
        int threadsPerBlock1 = 512;

        // Kernel 1: CMU to SecCell (3D version) - pass structure by value
        // Pass d1, d2 directly as received (matching OpenSees deforms order)
        computeSecCellStress3D<<<numBlocks1, threadsPerBlock1>>>(
            numSecCells, numCMUs, d_secCellGeometry,
            *soa_states_host, d_secCellStrainPrev, d_secCellStrainPrevCommitted,
            eps0, d1, d2, d_secCellStress,
            d_fiberParamSetIDs, d_allParamSets  // Pass new parameters
        );
        CUDA_CHECK_KERNEL_CTX("computeSecCellStress3D");

        // Kernel 2: SecCell to Section (3D version)
        int numBlocks2 = 1;
        int threadsPerBlock2 = 512;

        computeSectionForces3D<<<numBlocks2, threadsPerBlock2>>>(
            numSecCells, d_secCellGeometry, d_secCellStress, d_sectionResults
        );
        CUDA_CHECK_KERNEL_CTX("computeSectionForces3D");

        return true;
    }
}


