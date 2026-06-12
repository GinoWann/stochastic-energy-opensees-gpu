#include "FiberSection2dHybrid.h"
#include "GPUPreprocessor.h"
#include <UniaxialMaterial.h>
#include <OPS_Globals.h>
#include <classTags.h>
#include <string.h>
#include <future>       // Added: Required for std::async parallel computation
#include "../material/section/fiber/UniaxialFiber2d.h"
#include "../material/section/fiber/Fiber.h"
#include "../material/section/integration/SectionIntegration.h"  // Required for SectionIntegration
#include <cuda_runtime.h>  // For cudaMemset
#include "../material/uniaxial/Concrete_gpu.h"  // Required for paramSetID extraction

// Default constructor: Required for direct copy approach
FiberSection2dHybrid::FiberSection2dHybrid()
    : FiberSection2d(),  // Call parent default constructor
      gpuSectionID(-1),
      gpuEnabled(false),
      materialClassified(false)
{
    // Minimal initialization - will be configured by getCopy()
    gpuEnabled = GPUPreprocessor::IsGPUEnabled();
    gpuFiberIndices.clear();
    cpuFiberIndices.clear();
}

// Constructor: initialize hybrid section
FiberSection2dHybrid::FiberSection2dHybrid(int tag, int numFibers, bool compCentroid)
    : FiberSection2d(tag, numFibers, compCentroid),
      gpuSectionID(-1),
      gpuEnabled(false),
      materialClassified(false)
{

    // Check if GPU is available
    gpuEnabled = GPUPreprocessor::IsGPUEnabled();

    // Reserve space for classification vectors
    if (numFibers > 0) {
        gpuFiberIndices.reserve(numFibers);
        cpuFiberIndices.reserve(numFibers);
    }

}

// Destructor: cleanup resources
FiberSection2dHybrid::~FiberSection2dHybrid()
{
    // Unregister from GPU system if registered
    if (gpuSectionID != -1 && gpuEnabled) {
        GPUPreprocessor::UnregisterSection2D(gpuSectionID);
    }
}

// Material classification: classify during fiber addition
int FiberSection2dHybrid::addFiber(Fiber &theFiber) {
    // First call parent class to add fiber
    int result = FiberSection2d::addFiber(theFiber);
    if (result != 0) return result;

    materialClassified = false;

    return 0;
}

void FiberSection2dHybrid::classifyFibersByMaterial() {
    if (materialClassified) return;

    gpuFiberIndices.clear();
    cpuFiberIndices.clear();
    fiberParamSetIDs.clear();  // Clear paramSetID vector

    for (int i = 0; i < numFibers; i++) {
        UniaxialMaterial* mat = theMaterials[i];
        if (mat && strcmp(mat->getClassType(), "Concrete_gpu") == 0) {
            gpuFiberIndices.push_back(i);

            // Extract paramSetID from Concrete_gpu material
            Concrete_gpu* gpuMat = dynamic_cast<Concrete_gpu*>(mat);
            if (gpuMat) {
                int paramSetID = gpuMat->getParamSetID();
                fiberParamSetIDs.push_back(paramSetID);
            } else {
                opserr << "ERROR: Failed to cast Concrete_gpu material for fiber " << i << endln;
                fiberParamSetIDs.push_back(0);  // Fallback to 0 on error
            }
        }
        else {
            cpuFiberIndices.push_back(i);
        }
    }

    materialClassified = true;

    GPULogger::Info("FiberSection2dHybrid",
        "Material classification: GPU fibers=" + std::to_string(gpuFiberIndices.size()) +
        ", CPU fibers=" + std::to_string(cpuFiberIndices.size()));
}

// Hybrid computation core: CPU+GPU parallel
int FiberSection2dHybrid::setTrialSectionDeformation(const Vector &deforms) {
    if (!materialClassified) {
        classifyFibersByMaterial();
    }

    // If no GPU materials, directly call parent class CPU computation
    if (!gpuEnabled || gpuFiberIndices.empty()) {
        return FiberSection2d::setTrialSectionDeformation(deforms);
    }

    // CRITICAL: Restore GPU states from committed to trial before computation
    // This ensures consistency with OpenSees framework (like Concrete02 material):
    //
    // OpenSees Pattern: setTrialStrain() always starts with:
    //   ecmin = ecminP;    // committed â†’ trial restoration
    //   deps = eps - epsP; // increment based on committed state
    //
    // GPU Pattern: setTrialSectionDeformation() now starts with:
    //   d_cmuStates = d_cmuStatesP;                    // committed â†’ trial
    //   d_secCellStrainPrev = d_secCellStrainPrevCommitted; // committed â†’ trial
    //   delta = strain_current - strain_prev;         // increment based on committed state
    //
    // This prevents accumulation of strain increments within Newton-Raphson iterations
    if (gpuSectionID != -1) {
        try {
            auto it = GPUPreprocessor::GetRegisteredSections().find(gpuSectionID);
            if (it != GPUPreprocessor::GetRegisteredSections().end()) {
                const auto& sectionData = it->second;

#ifdef OPENSEES_GPU_ENABLED
                // Restore CMU states: committed â†’ trial (like Concrete02: ecmin = ecminP)
                // Construct SoA structures for revert operation (energy-based model: 19 states)
                struct CMUStatesSoA {
                    // Original 10 states (float32 for bandwidth efficiency)
                    float* d_c; float* d_t; float* u_pl; float* u_pl_max; float* u_pl_min;
                    float* x_max; float* x_min; float* f_thre_max; float* f_thre_min; float* F_prev;
                    // NEW 9 energy states (7 float + 2 int)
                    float* W_dissipated_pos; float* W_dissipated_neg;
                    float* W_friction_pos; float* W_friction_neg;
                    float* W_plastic_pos; float* W_plastic_neg;
                    int* energy_direction; float* f_peak_pos; int* e_state_prev;
                };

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
                soa_states.W_dissipated_pos = sectionData.d_cmuStates_W_dissipated_pos;
                soa_states.W_dissipated_neg = sectionData.d_cmuStates_W_dissipated_neg;
                soa_states.W_friction_pos = sectionData.d_cmuStates_W_friction_pos;
                soa_states.W_friction_neg = sectionData.d_cmuStates_W_friction_neg;
                soa_states.W_plastic_pos = sectionData.d_cmuStates_W_plastic_pos;
                soa_states.W_plastic_neg = sectionData.d_cmuStates_W_plastic_neg;
                soa_states.energy_direction = sectionData.d_cmuStates_energy_direction;
                soa_states.f_peak_pos = sectionData.d_cmuStates_f_peak_pos;
                soa_states.e_state_prev = sectionData.d_cmuStates_e_state_prev;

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
                soa_statesP.W_dissipated_pos = sectionData.d_cmuStatesP_W_dissipated_pos;
                soa_statesP.W_dissipated_neg = sectionData.d_cmuStatesP_W_dissipated_neg;
                soa_statesP.W_friction_pos = sectionData.d_cmuStatesP_W_friction_pos;
                soa_statesP.W_friction_neg = sectionData.d_cmuStatesP_W_friction_neg;
                soa_statesP.W_plastic_pos = sectionData.d_cmuStatesP_W_plastic_pos;
                soa_statesP.W_plastic_neg = sectionData.d_cmuStatesP_W_plastic_neg;
                soa_statesP.energy_direction = sectionData.d_cmuStatesP_energy_direction;
                soa_statesP.f_peak_pos = sectionData.d_cmuStatesP_f_peak_pos;
                soa_statesP.e_state_prev = sectionData.d_cmuStatesP_e_state_prev;

                if (!revertToLastCommitCMUStates(&soa_states, &soa_statesP, sectionData.numSecCells, sectionData.numCMUs)) {
                    opserr << "ERROR: FiberSection2dHybrid::setTrialSectionDeformation() - "
                           << "Failed to restore CMU states from committed for section " << this->getTag() << endln;
                    return -1;
                }
#endif

                // Restore strain history: committed â†’ trial (like Concrete02: deps = eps - epsP)
                if (sectionData.d_secCellStrainPrevCommitted && sectionData.d_secCellStrainPrev) {
                    if (!GPUPreprocessor::RevertSecCellStrainHistory(
                        sectionData.d_secCellStrainPrev,          // trial history (destination)
                        sectionData.d_secCellStrainPrevCommitted, // committed history (source)
                        sectionData.numSecCells)) {

                        opserr << "ERROR: FiberSection2dHybrid::setTrialSectionDeformation() - "
                               << "Failed to restore strain history from committed for section " << this->getTag() << endln;
                        return -1;
                    }
                }
            }
        }
        catch (const std::exception& e) {
            opserr << "ERROR: FiberSection2dHybrid::setTrialSectionDeformation() - "
                   << "Exception during state restoration: " << e.what() << endln;
            return -1;
        }
    }

    // Execute hybrid computation with properly restored states
    return computeHybridSection(deforms);
}

int FiberSection2dHybrid::computeHybridSection(const Vector &deforms) {
    // Initialize section response
    e = deforms;
    sData[0] = sData[1] = 0.0;
    kData[0] = kData[1] = kData[2] = kData[3] = 0.0;

    // Register section with GPU if not already registered
    if (gpuSectionID == -1 && !gpuFiberIndices.empty()) {
        gpuSectionID = GPUPreprocessor::RegisterSection2D(this);
        if (gpuSectionID == -1) {
            // GPU registration failed, fall back to CPU computation
            return FiberSection2d::setTrialSectionDeformation(deforms);
        }
    }

    // Parallel computation: start CPU and GPU simultaneously
    std::future<SectionResult> cpuFuture = std::async(std::launch::async,
        [this, &deforms]() { return computeCPUMaterials(deforms); });

    std::future<SectionResult> gpuFuture = std::async(std::launch::async,
        [this, &deforms]() { return computeGPUMaterials(deforms(0), deforms(1)); });

    // Wait for computation completion
    SectionResult cpuResult = cpuFuture.get();
    SectionResult gpuResult = gpuFuture.get();

    // Strict error checking: any error terminates computation
    if (!handleComputationErrors(gpuResult, cpuResult)) {
        return -1;  // Computation failed, no degradation
    }

    // Assemble results
    assembleResults(gpuResult, cpuResult);

    return 0;
}

// CPU material computation
FiberSection2dHybrid::SectionResult FiberSection2dHybrid::computeCPUMaterials(const Vector &deforms) {
    SectionResult result;

    try {
        double d0 = deforms(0);
        double d1 = deforms(1);

        // Only iterate through CPU fiber indices, skip all GPU materials
        for (int i : cpuFiberIndices) {
            double y = matData[2*i];
            double A = matData[2*i+1];

            // Compute fiber strain
            double strain = d0 - y * d1;

            // Set material strain and get response
            int ret = theMaterials[i]->setTrialStrain(strain);
            if (ret != 0) {
                result.hasError = true;
                result.errorMessage = "CPU material strain setting failed";
                result.errorCode = ret;
                return result;
            }

            double stress = theMaterials[i]->getStress();
            double tangent = theMaterials[i]->getTangent();

            // Accumulate to CPU portion of results
            result.N += stress * A;
            result.M += stress * A * (-y);
            result.K11 += tangent * A;
            result.K12 += tangent * A * (-y);
            result.K22 += tangent * A * y * y;
        }
    }
    catch (const std::exception& e) {
        result.hasError = true;
        result.errorMessage = std::string("CPU computation exception: ") + e.what();
        result.errorCode = -1;
    }

    return result;
}

// GPU material computation
FiberSection2dHybrid::SectionResult FiberSection2dHybrid::computeGPUMaterials(double eps0, double kappa) {
    SectionResult result;

    if (gpuSectionID == -1 || gpuFiberIndices.empty()) {
        // No GPU computation needed
        return result;
    }

    try {
        // Call GPU computation interface
        GPUPreprocessor::ComputeSection2D(gpuSectionID, eps0, kappa,
                                       &result.N, &result.M,
                                       &result.K11, &result.K12, &result.K22);
    }
    catch (const std::exception& e) {
        result.hasError = true;
        result.errorMessage = std::string("GPU computation exception: ") + e.what();
        result.errorCode = -2;
    }

    return result;
}

// Error handling
bool FiberSection2dHybrid::handleComputationErrors(const SectionResult& gpu, const SectionResult& cpu) {
    if (gpu.hasError) {
        opserr << "ERROR: GPU computation failed in hybrid section " << this->getTag()
               << ", GPU Section ID " << gpuSectionID
               << ", Error: " << gpu.errorMessage.c_str()
               << ", Code: " << gpu.errorCode << endln;
        return false;  // Immediate termination, no degradation
    }

    if (cpu.hasError) {
        opserr << "ERROR: CPU computation failed in hybrid section " << this->getTag()
               << ", CPU fiber count: " << static_cast<int>(cpuFiberIndices.size()) 
               << ", Error: " << cpu.errorMessage.c_str()
               << ", Code: " << cpu.errorCode << endln;
        return false;  // Immediate termination, no degradation
    }

    return true;
}

// Result assembly
void FiberSection2dHybrid::assembleResults(const SectionResult& gpu, const SectionResult& cpu) {
    // Section-level result assembly
    sData[0] = gpu.N + cpu.N;    // Axial force
    sData[1] = gpu.M + cpu.M;    // Bending moment

    // Stiffness matrix assembly
    kData[0] = gpu.K11 + cpu.K11;   // K11
    kData[1] = kData[2] = gpu.K12 + cpu.K12;  // K12 = K21
    kData[3] = gpu.K22 + cpu.K22;   // K22
}

// Object copy function - MODIFIED: Direct copy + delayed classification approach
SectionForceDeformation* FiberSection2dHybrid::getCopy(void) {
    // Use default constructor like native FiberSection2d
    FiberSection2dHybrid* theCopy = new FiberSection2dHybrid();
    theCopy->setTag(this->getTag());

    // Manual memory allocation and state copying (following FiberSection2d::getCopy pattern)
    theCopy->numFibers = numFibers;
    theCopy->sizeFibers = numFibers;

    if (numFibers != 0) {
        theCopy->theMaterials = new UniaxialMaterial *[numFibers];
        if (theCopy->theMaterials == 0) {
            opserr << "FiberSection2dHybrid::getCopy - failed to allocate Material pointers\n";
            delete theCopy;
            return 0;
        }

        theCopy->matData = new double [numFibers*2];
        if (theCopy->matData == 0) {
            opserr << "FiberSection2dHybrid::getCopy - failed to allocate material data\n";
            delete theCopy;
            return 0;
        }

        // Direct array copying - ONLY 1 material copy per fiber (like native FiberSection2d)
        for (int i = 0; i < numFibers; i++) {
            theCopy->matData[i*2] = matData[i*2];       // y coordinate
            theCopy->matData[i*2+1] = matData[i*2+1];   // area
            theCopy->theMaterials[i] = theMaterials[i]->getCopy();  // Single material copy

            if (theCopy->theMaterials[i] == 0) {
                opserr << "FiberSection2dHybrid::getCopy - failed to get copy of a Material\n";
                delete theCopy;
                return 0;
            }
        }
    }

    // Copy section state variables (following FiberSection2d pattern)
    theCopy->e = e;
    theCopy->QzBar = QzBar;
    theCopy->ABar = ABar;
    theCopy->yBar = yBar;
    theCopy->computeCentroid = computeCentroid;

    theCopy->kData[0] = kData[0];
    theCopy->kData[1] = kData[1];
    theCopy->kData[2] = kData[2];
    theCopy->kData[3] = kData[3];

    theCopy->sData[0] = sData[0];
    theCopy->sData[1] = sData[1];

    if (sectionIntegr != 0)
        theCopy->sectionIntegr = sectionIntegr->getCopy();
    else
        theCopy->sectionIntegr = 0;

    // GPU-specific: Delayed classification approach
    // Material classification will happen on first setTrialSectionDeformation() call
    theCopy->materialClassified = false;  // Force reclassification
    theCopy->gpuSectionID = -1;           // Reset GPU section ID

    return theCopy;
}

// ============ State Management Functions ============

// Commit trial state to committed state (OpenSees framework synchronization)
int FiberSection2dHybrid::commitState(void)
{
    // First call parent class commit
    int result = FiberSection2d::commitState();
    if (result != 0) {
        return result;
    }

    // Commit GPU states if GPU section is registered and enabled
    if (gpuSectionID != -1 && gpuEnabled) {
        try {
            // Get section data from GPU preprocessor
            auto it = GPUPreprocessor::GetRegisteredSections().find(gpuSectionID);
            if (it != GPUPreprocessor::GetRegisteredSections().end()) {
                const auto& sectionData = it->second;

#ifdef OPENSEES_GPU_ENABLED
                // Construct SoA structures for commit operation (energy-based model: 19 states)
                struct CMUStatesSoA {
                    // Original 10 states (float32 for bandwidth efficiency)
                    float* d_c; float* d_t; float* u_pl; float* u_pl_max; float* u_pl_min;
                    float* x_max; float* x_min; float* f_thre_max; float* f_thre_min; float* F_prev;
                    // NEW 9 energy states (7 float + 2 int)
                    float* W_dissipated_pos; float* W_dissipated_neg;
                    float* W_friction_pos; float* W_friction_neg;
                    float* W_plastic_pos; float* W_plastic_neg;
                    int* energy_direction; float* f_peak_pos; int* e_state_prev;
                };

                // Trial states (source)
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
                soa_states.W_dissipated_pos = sectionData.d_cmuStates_W_dissipated_pos;
                soa_states.W_dissipated_neg = sectionData.d_cmuStates_W_dissipated_neg;
                soa_states.W_friction_pos = sectionData.d_cmuStates_W_friction_pos;
                soa_states.W_friction_neg = sectionData.d_cmuStates_W_friction_neg;
                soa_states.W_plastic_pos = sectionData.d_cmuStates_W_plastic_pos;
                soa_states.W_plastic_neg = sectionData.d_cmuStates_W_plastic_neg;
                soa_states.energy_direction = sectionData.d_cmuStates_energy_direction;
                soa_states.f_peak_pos = sectionData.d_cmuStates_f_peak_pos;
                soa_states.e_state_prev = sectionData.d_cmuStates_e_state_prev;

                // Committed states (destination)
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
                soa_statesP.W_dissipated_pos = sectionData.d_cmuStatesP_W_dissipated_pos;
                soa_statesP.W_dissipated_neg = sectionData.d_cmuStatesP_W_dissipated_neg;
                soa_statesP.W_friction_pos = sectionData.d_cmuStatesP_W_friction_pos;
                soa_statesP.W_friction_neg = sectionData.d_cmuStatesP_W_friction_neg;
                soa_statesP.W_plastic_pos = sectionData.d_cmuStatesP_W_plastic_pos;
                soa_statesP.W_plastic_neg = sectionData.d_cmuStatesP_W_plastic_neg;
                soa_statesP.energy_direction = sectionData.d_cmuStatesP_energy_direction;
                soa_statesP.f_peak_pos = sectionData.d_cmuStatesP_f_peak_pos;
                soa_statesP.e_state_prev = sectionData.d_cmuStatesP_e_state_prev;

                // Commit GPU CMU trial states to committed states (SoA layout)
                if (!commitCMUStates(&soa_statesP, &soa_states, sectionData.numSecCells, sectionData.numCMUs)) {
                    opserr << "WARNING: FiberSection2dHybrid::commitState() - GPU CMU state commit failed for section "
                           << this->getTag() << endln;
                    return -1;
                }
#endif

                // Commit GPU SecCell strain history to committed backup
                if (sectionData.d_secCellStrainPrevCommitted && sectionData.d_secCellStrainPrev) {
                    if (!GPUPreprocessor::CommitSecCellStrainHistory(
                        sectionData.d_secCellStrainPrevCommitted, // committed backup (destination)
                        sectionData.d_secCellStrainPrev,          // trial history (source)
                        sectionData.numSecCells)) {

                        opserr << "WARNING: FiberSection2dHybrid::commitState() - GPU strain history commit failed for section "
                               << this->getTag() << endln;
                        return -1;
                    }
                }
            }
        }
        catch (const std::exception& e) {
            opserr << "ERROR: FiberSection2dHybrid::commitState() - GPU commit exception: "
                   << e.what() << endln;
            return -1;
        }
    }

    return 0;
}

// Revert trial state to last committed state
int FiberSection2dHybrid::revertToLastCommit(void)
{
    // First call parent class revert
    int result = FiberSection2d::revertToLastCommit();
    if (result != 0) {
        return result;
    }

    // Revert GPU states if GPU section is registered and enabled
    if (gpuSectionID != -1 && gpuEnabled) {
        try {
            // Get section data from GPU preprocessor
            auto it = GPUPreprocessor::GetRegisteredSections().find(gpuSectionID);
            if (it != GPUPreprocessor::GetRegisteredSections().end()) {
                const auto& sectionData = it->second;

#ifdef OPENSEES_GPU_ENABLED
                // Construct SoA structures for revert operation (energy-based model: 19 states)
                struct CMUStatesSoA {
                    // Original 10 states (float32 for bandwidth efficiency)
                    float* d_c; float* d_t; float* u_pl; float* u_pl_max; float* u_pl_min;
                    float* x_max; float* x_min; float* f_thre_max; float* f_thre_min; float* F_prev;
                    // NEW 9 energy states (7 float + 2 int)
                    float* W_dissipated_pos; float* W_dissipated_neg;
                    float* W_friction_pos; float* W_friction_neg;
                    float* W_plastic_pos; float* W_plastic_neg;
                    int* energy_direction; float* f_peak_pos; int* e_state_prev;
                };

                // Trial states (destination)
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
                soa_states.W_dissipated_pos = sectionData.d_cmuStates_W_dissipated_pos;
                soa_states.W_dissipated_neg = sectionData.d_cmuStates_W_dissipated_neg;
                soa_states.W_friction_pos = sectionData.d_cmuStates_W_friction_pos;
                soa_states.W_friction_neg = sectionData.d_cmuStates_W_friction_neg;
                soa_states.W_plastic_pos = sectionData.d_cmuStates_W_plastic_pos;
                soa_states.W_plastic_neg = sectionData.d_cmuStates_W_plastic_neg;
                soa_states.energy_direction = sectionData.d_cmuStates_energy_direction;
                soa_states.f_peak_pos = sectionData.d_cmuStates_f_peak_pos;
                soa_states.e_state_prev = sectionData.d_cmuStates_e_state_prev;

                // Committed states (source)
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
                soa_statesP.W_dissipated_pos = sectionData.d_cmuStatesP_W_dissipated_pos;
                soa_statesP.W_dissipated_neg = sectionData.d_cmuStatesP_W_dissipated_neg;
                soa_statesP.W_friction_pos = sectionData.d_cmuStatesP_W_friction_pos;
                soa_statesP.W_friction_neg = sectionData.d_cmuStatesP_W_friction_neg;
                soa_statesP.W_plastic_pos = sectionData.d_cmuStatesP_W_plastic_pos;
                soa_statesP.W_plastic_neg = sectionData.d_cmuStatesP_W_plastic_neg;
                soa_statesP.energy_direction = sectionData.d_cmuStatesP_energy_direction;
                soa_statesP.f_peak_pos = sectionData.d_cmuStatesP_f_peak_pos;
                soa_statesP.e_state_prev = sectionData.d_cmuStatesP_e_state_prev;

                // Revert GPU CMU trial states from committed states (SoA layout)
                if (!revertToLastCommitCMUStates(&soa_states, &soa_statesP, sectionData.numSecCells, sectionData.numCMUs)) {
                    opserr << "WARNING: FiberSection2dHybrid::revertToLastCommit() - GPU CMU state revert failed for section "
                           << this->getTag() << endln;
                    return -1;
                }
#endif

                // Revert SecCell strain history from committed backup (FIXED: proper revert logic)
                if (sectionData.d_secCellStrainPrevCommitted && sectionData.d_secCellStrainPrev) {
                    if (!GPUPreprocessor::RevertSecCellStrainHistory(
                        sectionData.d_secCellStrainPrev,          // trial history (destination)
                        sectionData.d_secCellStrainPrevCommitted, // committed backup (source)
                        sectionData.numSecCells)) {

                        opserr << "WARNING: FiberSection2dHybrid::revertToLastCommit() - GPU strain history revert failed for section "
                               << this->getTag() << endln;
                        return -1;
                    }
                } else {
                    // Fallback: reset to zero if committed backup is not available (legacy behavior)
                    if (sectionData.d_secCellStrainPrev) {
                        cudaMemset(sectionData.d_secCellStrainPrev, 0, sectionData.numSecCells * sizeof(double));
                        opserr << "WARNING: FiberSection2dHybrid::revertToLastCommit() - No committed strain history available, reset to zero for section "
                               << this->getTag() << endln;
                    }
                }
            }
        }
        catch (const std::exception& e) {
            opserr << "ERROR: FiberSection2dHybrid::revertToLastCommit() - GPU revert exception: "
                   << e.what() << endln;
            return -1;
        }
    }

    return 0;
}

// Revert to initial state (zero state)
int FiberSection2dHybrid::revertToStart(void)
{
    // First call parent class revert to start
    int result = FiberSection2d::revertToStart();
    if (result != 0) {
        return result;
    }

    // Reset GPU states to initial zero state if GPU section is registered and enabled
    if (gpuSectionID != -1 && gpuEnabled) {
        try {
            // Get section data from GPU preprocessor
            auto it = GPUPreprocessor::GetRegisteredSections().find(gpuSectionID);
            if (it != GPUPreprocessor::GetRegisteredSections().end()) {
                const auto& sectionData = it->second;

#ifdef OPENSEES_GPU_ENABLED
                // Reset all 20 SoA GPU state arrays to zero (this will trigger reinitialization on next use)
                size_t totalCMUs = static_cast<size_t>(sectionData.numSecCells) * static_cast<size_t>(sectionData.numCMUs);
                size_t singleStateSize = totalCMUs * sizeof(float);

                // Reset trial states (10 arrays)
                cudaMemset(sectionData.d_cmuStates_d_c, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStates_d_t, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStates_u_pl, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStates_u_pl_max, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStates_u_pl_min, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStates_x_max, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStates_x_min, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStates_f_thre_max, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStates_f_thre_min, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStates_F_prev, 0, singleStateSize);

                // Reset committed states (10 arrays)
                cudaMemset(sectionData.d_cmuStatesP_d_c, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStatesP_d_t, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStatesP_u_pl, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStatesP_u_pl_max, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStatesP_u_pl_min, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStatesP_x_max, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStatesP_x_min, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStatesP_f_thre_max, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStatesP_f_thre_min, 0, singleStateSize);
                cudaMemset(sectionData.d_cmuStatesP_F_prev, 0, singleStateSize);
#endif

                // Reset SecCell strain history - both trial and committed arrays
                if (sectionData.d_secCellStrainPrev) {
                    cudaMemset(sectionData.d_secCellStrainPrev, 0, sectionData.numSecCells * sizeof(double));
                }
                if (sectionData.d_secCellStrainPrevCommitted) {
                    cudaMemset(sectionData.d_secCellStrainPrevCommitted, 0, sectionData.numSecCells * sizeof(double));
                }

                // Mark section as needing reinitialization
                GPUPreprocessor::MarkSectionForReinitialization(gpuSectionID);
            }
        }
        catch (const std::exception& e) {
            opserr << "ERROR: FiberSection2dHybrid::revertToStart() - GPU reset exception: "
                   << e.what() << endln;
            return -1;
        }
    }

    return 0;
}

