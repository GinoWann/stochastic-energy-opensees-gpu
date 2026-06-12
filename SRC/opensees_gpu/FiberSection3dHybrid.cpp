#include "FiberSection3dHybrid.h"
#include "GPUPreprocessor.h"
#include <UniaxialMaterial.h>
#include <ElasticMaterial.h>  // Required for dummy material fallback
#include <OPS_Globals.h>
#include <classTags.h>
#include "../material/section/integration/SectionIntegration.h"  // Required for getCopy() method
#include <string.h>
#include <future>       // Required for std::async parallel computation
#include "../material/section/fiber/UniaxialFiber3d.h"
#include "../material/section/fiber/Fiber.h"
#include <cuda_runtime.h>  // For cudaMemset
#include "../material/uniaxial/Concrete_gpu.h"  // Required for paramSetID extraction

// Default constructor: safe initialization for getCopy() - matches OpenSees pattern
FiberSection3dHybrid::FiberSection3dHybrid()
    : FiberSection3d(),  // Call parent default constructor (safe initialization)
      gpuSectionID(-1),
      gpuEnabled(false),
      materialClassified(false)
{

    gpuEnabled = GPUPreprocessor::IsGPUEnabled();

    // Initialize vectors as empty (will be populated when fibers are added)
    gpuFiberIndices.clear();
    cpuFiberIndices.clear();

}

// Constructor: initialize 3D hybrid section
FiberSection3dHybrid::FiberSection3dHybrid(int tag, int numFibers, UniaxialMaterial &torsion, bool compCentroid)
    : FiberSection3d(tag, numFibers, torsion, compCentroid),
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
FiberSection3dHybrid::~FiberSection3dHybrid()
{
    // Unregister from GPU system if registered
    if (gpuSectionID != -1 && gpuEnabled) {
        GPUPreprocessor::UnregisterSection3D(gpuSectionID);
    }
}

// Material classification: classify during fiber addition
int FiberSection3dHybrid::addFiber(Fiber &theFiber) {
    // First call parent class to add fiber
    int result = FiberSection3d::addFiber(theFiber);
    if (result != 0) return result;

    materialClassified = false;

    return 0;
}

void FiberSection3dHybrid::classifyFibersByMaterial() {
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

    GPULogger::Info("FiberSection3dHybrid",
        "Material classification: GPU fibers=" + std::to_string(gpuFiberIndices.size()) +
        ", CPU fibers=" + std::to_string(cpuFiberIndices.size()));
}

// Hybrid computation core: CPU+GPU parallel for 3D section
int FiberSection3dHybrid::setTrialSectionDeformation(const Vector &deforms) {
    if (!materialClassified) {
        classifyFibersByMaterial();
    }

    // If no GPU materials, directly call parent class CPU computation
    if (!gpuEnabled || gpuFiberIndices.empty()) {
        return FiberSection3d::setTrialSectionDeformation(deforms);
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
            auto it = GPUPreprocessor::GetRegisteredSections3D().find(gpuSectionID);
            if (it != GPUPreprocessor::GetRegisteredSections3D().end()) {
                const auto& sectionData = it->second;

#ifdef OPENSEES_GPU_ENABLED
                // Restore CMU states: committed â†’ trial (like Concrete02: ecmin = ecminP)
                // Construct SoA structures for revert operation
                struct CMUStatesSoA {
                    float* d_c; float* d_t; float* u_pl; float* u_pl_max; float* u_pl_min;
                    float* x_max; float* x_min; float* f_thre_max; float* f_thre_min; float* F_prev;
                    // NEW 9 energy states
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
                    opserr << "ERROR: FiberSection3dHybrid::setTrialSectionDeformation() - "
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

                        opserr << "ERROR: FiberSection3dHybrid::setTrialSectionDeformation() - "
                               << "Failed to restore strain history from committed for section " << this->getTag() << endln;
                        return -1;
                    }
                }
            }
        }
        catch (const std::exception& e) {
            opserr << "ERROR: FiberSection3dHybrid::setTrialSectionDeformation() - "
                   << "Exception during state restoration: " << e.what() << endln;
            return -1;
        }
    }

    // Execute hybrid computation with properly restored states
    return computeHybridSection(deforms);
}

const Matrix& FiberSection3dHybrid::getInitialTangent(void)
{
    if (!materialClassified)
        classifyFibersByMaterial();

    // No GPU materials: parent handles it correctly
    if (!gpuEnabled || gpuFiberIndices.empty())
        return FiberSection3d::getInitialTangent();

    // Trigger GPU registration now if not yet done.
    // This is safe: same operation that would occur on the first setTrialSectionDeformation().
    // We need the registration data to read the authoritative numCMUs value.
    if (gpuSectionID == -1) {
        gpuSectionID = GPUPreprocessor::RegisterSection3D(this);
        if (gpuSectionID == -1) {
            opserr << "WARNING: FiberSection3dHybrid::getInitialTangent() - "
                   << "GPU registration failed for section " << this->getTag()
                   << ", falling back to parent (initial tangent may be inaccurate)\n";
            return FiberSection3d::getInitialTangent();
        }
    }

    // Read numCMUs from the authoritative GPU registration data.
    // This automatically adapts if numCMUs ever changes in GPUPreprocessor.
    int numCMUs = 1;
    auto it = GPUPreprocessor::GetRegisteredSections3D().find(gpuSectionID);
    if (it != GPUPreprocessor::GetRegisteredSections3D().end()) {
        numCMUs = it->second.numCMUs;
    }

    static double kInitialData[16];
    static Matrix kInitial(kInitialData, 4, 4);
    kInitial.Zero();

    // CPU fibers: correct via their own getInitialTangent()
    for (int idx : cpuFiberIndices) {
        double y = matData[3*idx]   - yBar;
        double z = matData[3*idx+1] - zBar;
        double A = matData[3*idx+2];
        double value = theMaterials[idx]->getInitialTangent() * A;
        double vas1 = -y * value;
        double vas2 =  z * value;
        kInitialData[0]  += value;
        kInitialData[1]  += vas1;
        kInitialData[2]  += vas2;
        kInitialData[5]  += vas1 * -y;
        kInitialData[6]  += vas1 *  z;
        kInitialData[10] += vas2 *  z;
    }

    // GPU fibers: E0 * numCMUs recovers the correct aggregate concrete modulus
    for (int idx : gpuFiberIndices) {
        Concrete_gpu* gpuMat = dynamic_cast<Concrete_gpu*>(theMaterials[idx]);
        if (!gpuMat) continue;
        double y = matData[3*idx]   - yBar;
        double z = matData[3*idx+1] - zBar;
        double A = matData[3*idx+2];
        double value = gpuMat->getE0() * numCMUs * A;
        double vas1 = -y * value;
        double vas2 =  z * value;
        kInitialData[0]  += value;
        kInitialData[1]  += vas1;
        kInitialData[2]  += vas2;
        kInitialData[5]  += vas1 * -y;
        kInitialData[6]  += vas1 *  z;
        kInitialData[10] += vas2 *  z;
    }

    kInitialData[4] = kInitialData[1];
    kInitialData[8] = kInitialData[2];
    kInitialData[9] = kInitialData[6];

    if (theTorsion != 0)
        kInitialData[15] = theTorsion->getInitialTangent();

    return kInitial;
}

int FiberSection3dHybrid::computeHybridSection(const Vector &deforms) {

    // Initialize section response for 3D
    e = deforms;
    sData[0] = sData[1] = sData[2] = sData[3] = 0.0;
    for (int i = 0; i < 16; i++) kData[i] = 0.0;

    // Register section with GPU if not already registered
    if (gpuSectionID == -1 && !gpuFiberIndices.empty()) {
        gpuSectionID = GPUPreprocessor::RegisterSection3D(this);
        if (gpuSectionID == -1) {
            opserr << "WARNING: FiberSection3dHybrid::computeHybridSection() - "
                   << "Failed to register with GPU, falling back to CPU computation" << endln;
            return FiberSection3d::setTrialSectionDeformation(deforms);
        }
    }

    // Extract 3D deformation parameters (CORRECTED: match OpenSees FiberSection3d convention)
    double eps0 = deforms(0);      // axial strain
    double kappa_z = deforms(1);   // curvature about z-axis (was incorrectly kappa_y)
    double kappa_y = deforms(2);   // curvature about y-axis (was incorrectly kappa_z)
    // double theta = deforms(3);  // torsion handled independently

    // Parallel computation: start CPU and GPU simultaneously (following 2D logic)
    std::future<SectionResult> cpuFuture = std::async(std::launch::async,
        [this, &deforms]() { return computeCPUMaterials(deforms); });

    std::future<SectionResult> gpuFuture = std::async(std::launch::async,
        [this, eps0, kappa_z, kappa_y]() { return computeGPUMaterials(eps0, kappa_z, kappa_y); });

    // Wait for computation completion
    SectionResult cpuResult = cpuFuture.get();
    SectionResult gpuResult = gpuFuture.get();


    // Handle computation errors
    if (!handleComputationErrors(gpuResult, cpuResult)) {
        return -1;
    }

    // Assemble results from GPU and CPU computations
    assembleResults(gpuResult, cpuResult);

    // Compute independent torsion (handled by parent class mechanism)
    computeIndependentTorsion(deforms);

    // Assemble final 4x4 stiffness matrix
    SectionResult combinedResult;
    combinedResult.N = sData[0];
    combinedResult.Mz = sData[1];
    combinedResult.My = sData[2];
    combinedResult.K11 = kData[0];
    combinedResult.K12 = kData[1];
    combinedResult.K13 = kData[2];
    combinedResult.K22 = kData[5];
    combinedResult.K23 = kData[6];
    combinedResult.K33 = kData[10];

    assembleFinal4x4Matrix(combinedResult);


    return 0;
}

FiberSection3dHybrid::SectionResult FiberSection3dHybrid::computeGPUMaterials(double eps0, double kappa_z, double kappa_y) {
    SectionResult result;

    if (gpuSectionID == -1 || gpuFiberIndices.empty()) {
        // No GPU computation needed
        return result;
    }

    try {
        // Call GPUPreprocessor to compute 3D section (CORRECTED: proper parameter order)
        double N, My, Mz, K11, K12, K13, K22, K23, K33;
        GPUPreprocessor::ComputeSection3D(gpuSectionID, eps0, kappa_z, kappa_y,
            &N, &My, &Mz, &K11, &K12, &K13, &K22, &K23, &K33);

        // Store results
        result.N = N;
        result.My = My;
        result.Mz = Mz;
        result.K11 = K11;
        result.K12 = K12;
        result.K13 = K13;
        result.K22 = K22;
        result.K23 = K23;
        result.K33 = K33;

        result.hasError = false;
    }
    catch (const std::exception& e) {
        result.hasError = true;
        result.errorMessage = "GPU computation failed: " + std::string(e.what());
        opserr << "ERROR: FiberSection3dHybrid::computeGPUMaterials() - " << result.errorMessage.c_str() << endln;
    }

    return result;
}

FiberSection3dHybrid::SectionResult FiberSection3dHybrid::computeCPUMaterials(const Vector &deforms) {
    SectionResult result;

    try {
        // Extract 3D deformation parameters
        double d0 = deforms(0);   // axial strain
        double d1 = deforms(1);   // curvature about z-axis (kappa_z)
        double d2 = deforms(2);   // curvature about y-axis (kappa_y)

        // Only iterate through CPU fiber indices, skip all GPU materials
        for (int fiberIdx : cpuFiberIndices) {
            double y = matData[3 * fiberIdx];     // y coordinate
            double z = matData[3 * fiberIdx + 1]; // z coordinate
            double A = matData[3 * fiberIdx + 2]; // area

            // 3D strain calculation: Îµ = Îµâ‚€ - yÂ·Îºz + zÂ·Îºy (following FiberSection3d.cpp:456)
            // where d1 = kappa_z and d2 = kappa_y
            double strain = d0 - y * d1 + z * d2;

            // Set trial strain and get stress response
            theMaterials[fiberIdx]->setTrialStrain(strain);
            double stress = theMaterials[fiberIdx]->getStress();
            double tangent = theMaterials[fiberIdx]->getTangent();

            // Accumulate section response
            double force = stress * A;
            result.N += force;                    // axial force
            result.My += force * z;               // moment about y-axis = F * z
            result.Mz += force * (-y);            // moment about z-axis = F * (-y)

            // Accumulate stiffness terms
            double EA = tangent * A;
            result.K11 += EA;                     // âˆ‚N/âˆ‚Îµâ‚€
            result.K12 += EA * (-y);              // âˆ‚N/âˆ‚Îºáµ§
            result.K13 += EA * z;                 // âˆ‚N/âˆ‚Îºáµ¢
            result.K22 += EA * y * y;             // âˆ‚Mz/âˆ‚Îºy = yÂ²*EA
            result.K23 += EA * (-y) * z;          // âˆ‚Mz/âˆ‚Îºi = -y*z*EA
            result.K33 += EA * z * z;             // âˆ‚My/âˆ‚Îºi = zÂ²*EA
        }

        result.hasError = false;
    }
    catch (const std::exception& e) {
        result.hasError = true;
        result.errorMessage = "CPU computation failed: " + std::string(e.what());
        opserr << "ERROR: FiberSection3dHybrid::computeCPUMaterials() - " << result.errorMessage.c_str() << endln;
    }

    return result;
}

void FiberSection3dHybrid::assembleResults(const SectionResult& gpu, const SectionResult& cpu) {
    // Combine GPU and CPU results
    sData[0] = gpu.N + cpu.N;       // Total axial force
    sData[1] = gpu.Mz + cpu.Mz;     // Total moment about z-axis
    sData[2] = gpu.My + cpu.My;     // Total moment about y-axis

    // sData[3] will be set by torsion computation

    // Combine stiffness terms (3x3 submatrix from fibers)
    kData[0] = gpu.K11 + cpu.K11;   // Kâ‚â‚: âˆ‚N/âˆ‚Îµâ‚€
    kData[1] = gpu.K12 + cpu.K12;   // Kâ‚â‚‚: âˆ‚N/âˆ‚Îºáµ§
    kData[2] = gpu.K13 + cpu.K13;   // Kâ‚â‚ƒ: âˆ‚N/âˆ‚Îºáµ¢
    kData[5] = gpu.K22 + cpu.K22;   // Kâ‚‚â‚‚: âˆ‚Mz/âˆ‚Îºy
    kData[6] = gpu.K23 + cpu.K23;   // Kâ‚‚â‚ƒ: âˆ‚Mz/âˆ‚Îºi
    kData[10] = gpu.K33 + cpu.K33;  // Kâ‚ƒâ‚ƒ: âˆ‚My/âˆ‚Îºi

    // Symmetry
    kData[4] = kData[1];            // Kâ‚‚â‚ = Kâ‚â‚‚
    kData[8] = kData[2];            // Kâ‚ƒâ‚ = Kâ‚â‚ƒ
    kData[9] = kData[6];            // Kâ‚ƒâ‚‚ = Kâ‚‚â‚ƒ
}

void FiberSection3dHybrid::computeIndependentTorsion(const Vector &deforms) {
    // Torsion is handled independently by the parent class mechanism
    // Following FiberSection3d.cpp:480 - torsion uses deforms(3)
    if (theTorsion != 0) {
        double twist = deforms(3);
        theTorsion->setTrialStrain(twist);
        sData[3] = theTorsion->getStress();  // Torsional moment
        kData[15] = theTorsion->getTangent(); // Torsional stiffness Kâ‚„â‚„
    }
}

void FiberSection3dHybrid::assembleFinal4x4Matrix(const SectionResult& combined) {
    // The 4x4 stiffness matrix is already assembled in kData[]
    // Layout: [Kâ‚â‚, Kâ‚â‚‚, Kâ‚â‚ƒ, Kâ‚â‚„]
    //         [Kâ‚‚â‚, Kâ‚‚â‚‚, Kâ‚‚â‚ƒ, Kâ‚‚â‚„]
    //         [Kâ‚ƒâ‚, Kâ‚ƒâ‚‚, Kâ‚ƒâ‚ƒ, Kâ‚ƒâ‚„]
    //         [Kâ‚„â‚, Kâ‚„â‚‚, Kâ‚„â‚ƒ, Kâ‚„â‚„]

    // Cross terms between torsion and fiber deformations are typically zero
    kData[3] = kData[7] = kData[11] = 0.0;  // Kâ‚â‚„, Kâ‚‚â‚„, Kâ‚ƒâ‚„
    kData[12] = kData[13] = kData[14] = 0.0; // Kâ‚„â‚, Kâ‚„â‚‚, Kâ‚„â‚ƒ
    // kData[15] is already set by torsion computation
}

bool FiberSection3dHybrid::handleComputationErrors(const SectionResult& gpu, const SectionResult& cpu) {
    if (gpu.hasError) {
        opserr << "ERROR: FiberSection3dHybrid::handleComputationErrors() - "
               << "GPU computation error: " << gpu.errorMessage.c_str() << endln;

        // For critical errors, fall back to CPU computation for all fibers
        if (!cpuFiberIndices.empty() || cpu.hasError) {
            return false; // Total failure
        }
    }

    if (cpu.hasError) {
        opserr << "ERROR: FiberSection3dHybrid::handleComputationErrors() - "
               << "CPU computation error: " << cpu.errorMessage.c_str() << endln;

        // For critical errors, check if GPU computation succeeded
        if (!gpuFiberIndices.empty() || gpu.hasError) {
            return false; // Total failure
        }
    }

    return true; // Success or recoverable errors
}

// ============ State Management Functions ============

// Commit trial state to committed state (OpenSees framework synchronization)
int FiberSection3dHybrid::commitState(void)
{
    // First call parent class commit
    int result = FiberSection3d::commitState();
    if (result != 0) {
        return result;
    }

    // Commit GPU states if GPU section is registered and enabled
    if (gpuSectionID != -1 && gpuEnabled) {
        try {
            // Get section data from GPU preprocessor
            auto it = GPUPreprocessor::GetRegisteredSections3D().find(gpuSectionID);
            if (it != GPUPreprocessor::GetRegisteredSections3D().end()) {
                const auto& sectionData = it->second;

#ifdef OPENSEES_GPU_ENABLED
                // Construct SoA structures for commit operation
                struct CMUStatesSoA {
                    float* d_c; float* d_t; float* u_pl; float* u_pl_max; float* u_pl_min;
                    float* x_max; float* x_min; float* f_thre_max; float* f_thre_min; float* F_prev;
                    // NEW 9 energy states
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
                    opserr << "WARNING: FiberSection3dHybrid::commitState() - GPU CMU state commit failed for section "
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

                        opserr << "WARNING: FiberSection3dHybrid::commitState() - GPU strain history commit failed for section "
                               << this->getTag() << endln;
                        return -1;
                    }
                }
            }
        }
        catch (const std::exception& e) {
            opserr << "ERROR: FiberSection3dHybrid::commitState() - GPU commit exception: "
                   << e.what() << endln;
            return -1;
        }
    }

    return 0;
}

// Revert trial state to last committed state
int FiberSection3dHybrid::revertToLastCommit(void)
{
    // First call parent class revert
    int result = FiberSection3d::revertToLastCommit();
    if (result != 0) {
        return result;
    }

    // Revert GPU states if GPU section is registered and enabled
    if (gpuSectionID != -1 && gpuEnabled) {
        try {
            // Get section data from GPU preprocessor
            auto it = GPUPreprocessor::GetRegisteredSections3D().find(gpuSectionID);
            if (it != GPUPreprocessor::GetRegisteredSections3D().end()) {
                const auto& sectionData = it->second;

#ifdef OPENSEES_GPU_ENABLED
                // Construct SoA structures for revert operation
                struct CMUStatesSoA {
                    float* d_c; float* d_t; float* u_pl; float* u_pl_max; float* u_pl_min;
                    float* x_max; float* x_min; float* f_thre_max; float* f_thre_min; float* F_prev;
                    // NEW 9 energy states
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
                    opserr << "WARNING: FiberSection3dHybrid::revertToLastCommit() - GPU CMU state revert failed for section "
                           << this->getTag() << endln;
                    return -1;
                }
#endif

                // Revert SecCell strain history from committed backup
                if (sectionData.d_secCellStrainPrevCommitted && sectionData.d_secCellStrainPrev) {
                    if (!GPUPreprocessor::RevertSecCellStrainHistory(
                        sectionData.d_secCellStrainPrev,          // trial history (destination)
                        sectionData.d_secCellStrainPrevCommitted, // committed backup (source)
                        sectionData.numSecCells)) {

                        opserr << "WARNING: FiberSection3dHybrid::revertToLastCommit() - GPU strain history revert failed for section "
                               << this->getTag() << endln;
                        return -1;
                    }
                }
            }
        }
        catch (const std::exception& e) {
            opserr << "ERROR: FiberSection3dHybrid::revertToLastCommit() - GPU revert exception: "
                   << e.what() << endln;
            return -1;
        }
    }

    return 0;
}

// Revert to initial state
int FiberSection3dHybrid::revertToStart(void)
{
    // First call parent class revert to start
    int result = FiberSection3d::revertToStart();
    if (result != 0) {
        return result;
    }

    // Reset GPU states if GPU section is registered and enabled
    if (gpuSectionID != -1 && gpuEnabled) {
        // For revert to start, we need to reinitialize the GPU section
        // This is typically handled by re-registration
        GPUPreprocessor::UnregisterSection3D(gpuSectionID);
        gpuSectionID = -1; // Will be re-registered on next computation
    }

    return 0;
}

// Copy function for OpenSees framework - IMPROVED: Use 2D-style direct copy approach for stability
SectionForceDeformation *FiberSection3dHybrid::getCopy(void)
{

    // Use default constructor like successful 2D version
    FiberSection3dHybrid* theCopy = new FiberSection3dHybrid();
    theCopy->setTag(this->getTag());

    // Manual memory allocation and state copying (following FiberSection3d::getCopy pattern)
    theCopy->numFibers = numFibers;
    theCopy->sizeFibers = numFibers;

    if (numFibers != 0) {
        theCopy->theMaterials = new UniaxialMaterial *[numFibers];
        if (theCopy->theMaterials == 0) {
            opserr << "FiberSection3dHybrid::getCopy - failed to allocate Material pointers\n";
            delete theCopy;
            return 0;
        }

        theCopy->matData = new double [numFibers*3];  // 3D: y, z, area per fiber
        if (theCopy->matData == 0) {
            opserr << "FiberSection3dHybrid::getCopy - failed to allocate material data\n";
            delete theCopy;
            return 0;
        }

        // Direct array copying - ONLY 1 material copy per fiber (like native FiberSection3d)
        for (int i = 0; i < numFibers; i++) {
            theCopy->matData[i*3] = matData[i*3];       // y coordinate
            theCopy->matData[i*3+1] = matData[i*3+1];   // z coordinate
            theCopy->matData[i*3+2] = matData[i*3+2];   // area
            theCopy->theMaterials[i] = theMaterials[i]->getCopy();  // Single material copy

            if (theCopy->theMaterials[i] == 0) {
                opserr << "FiberSection3dHybrid::getCopy - failed to get copy of a Material\n";
                delete theCopy;
                return 0;
            }
        }
    }

    // Copy torsion material (3D-specific)
    if (theTorsion != 0) {
        theCopy->theTorsion = theTorsion->getCopy();
        if (theCopy->theTorsion == 0) {
            opserr << "FiberSection3dHybrid::getCopy - failed to get copy of torsion Material\n";
            delete theCopy;
            return 0;
        }
    }

    // Copy section state variables (3D: 4-component vectors/matrices)
    theCopy->e = e;                     // Section deformation (4D)
    theCopy->QzBar = QzBar;             // Static moment about z-axis
    theCopy->QyBar = QyBar;             // Static moment about y-axis
    theCopy->Abar = Abar;               // Total area
    theCopy->yBar = yBar;               // Centroid y-coordinate
    theCopy->zBar = zBar;               // Centroid z-coordinate
    theCopy->computeCentroid = computeCentroid;

    // Copy current response data (4D)
    theCopy->sData[0] = sData[0];  // N
    theCopy->sData[1] = sData[1];  // Mz
    theCopy->sData[2] = sData[2];  // My
    theCopy->sData[3] = sData[3];  // T

    // Copy current stiffness data (4x4 = 16 elements)
    for (int i = 0; i < 16; i++) {
        theCopy->kData[i] = kData[i];
    }

    // Copy section integration (if exists)
    if (sectionIntegr != 0)
        theCopy->sectionIntegr = sectionIntegr->getCopy();
    else
        theCopy->sectionIntegr = 0;

    // GPU-specific: Delayed classification approach (same as 2D)
    // Material classification will happen on first setTrialSectionDeformation() call
    theCopy->materialClassified = false;  // Force reclassification
    theCopy->gpuSectionID = -1;           // Reset GPU section ID

    return theCopy;
}



