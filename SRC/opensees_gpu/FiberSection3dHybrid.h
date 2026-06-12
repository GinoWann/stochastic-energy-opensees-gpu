#ifndef FiberSection3dHybrid_h
#define FiberSection3dHybrid_h

#include <FiberSection3d.h>
#include <vector>
#include <future>
#include <memory>
#include <string>

// Forward declarations
class GPUPreprocessor;
class Fiber;

class FiberSection3dHybrid : public FiberSection3d
{
public:
    // Default constructor for safe getCopy() operation - follows OpenSees standard pattern
    FiberSection3dHybrid();

    // Constructor: compatible with existing FiberSection3d interface
    FiberSection3dHybrid(int tag, int numFibers, UniaxialMaterial &torsion, bool compCentroid = true);
    virtual ~FiberSection3dHybrid();

    // ============ Core override functions ============

    // Override computation function: implement hybrid CPU+GPU computation
    // DESIGN NOTE: This implementation follows OpenSees framework consistency:
    // Like Concrete02 material's setTrialStrain(), every call starts by restoring
    // all state variables from committed to trial state, ensuring correct incremental
    // computation in Newton-Raphson iterations.
    virtual int setTrialSectionDeformation(const Vector &deforms) override;

    // Override initial tangent: parent calls Concrete_gpu::getInitialTangent() which
    // returns E0 (per-CMU, 1000x too small). This override uses E0 * numCMUs for
    // GPU fibers so KRAlphaExplicit builds a non-singular Mhat matrix.
    virtual const Matrix& getInitialTangent(void) override;

    // Override state management functions: synchronize GPU state with OpenSees framework
    virtual int commitState(void) override;
    virtual int revertToLastCommit(void) override;
    virtual int revertToStart(void) override;

    // Override fiber addition function: implement material classification
    virtual int addFiber(Fiber &theFiber);

    // Override object copy function
    virtual SectionForceDeformation *getCopy(void) override;

    // Type identification
    const char *getClassType(void) const override { return "FiberSection3dHybrid"; }

    // GPU interface functions for GPUPreprocessor registration
    const std::vector<int>& getGPUFiberIndices() const {
        return gpuFiberIndices;
    }

    // Parameter set ID accessor for multi-parameter set support
    const std::vector<int>& getFiberParamSetIDs() const {
        return fiberParamSetIDs;
    }

    void ensureMaterialClassification() {
        if (!materialClassified) {
            classifyFibersByMaterial();
        }
    }

    // Fiber geometry access functions for GPU registration
    // CRITICAL FIX: Return coordinates relative to section centroid
    // This ensures GPU kernel uses the same coordinate system as CPU computation
    double getFiberY(int fiberIndex) const {
        if (fiberIndex >= 0 && fiberIndex < numFibers) {
            return matData[3 * fiberIndex] - yBar;     // y coordinate relative to centroid
        }
        return 0.0;
    }

    double getFiberZ(int fiberIndex) const {
        if (fiberIndex >= 0 && fiberIndex < numFibers) {
            return matData[3 * fiberIndex + 1] - zBar; // z coordinate relative to centroid
        }
        return 0.0;
    }

    double getFiberArea(int fiberIndex) const {
        if (fiberIndex >= 0 && fiberIndex < numFibers) {
            return matData[3 * fiberIndex + 2]; // area
        }
        return 0.0;
    }

    UniaxialMaterial* getFiberMaterial(int fiberIndex) const {
        if (fiberIndex >= 0 && fiberIndex < numFibers) {
            return theMaterials[fiberIndex];
        }
        return nullptr;
    }



private:
    // ============ GPU extension data structures ============

    // Material classification indices
    std::vector<int> gpuFiberIndices;    // GPU material fiber indices
    std::vector<int> cpuFiberIndices;    // CPU material fiber indices
    std::vector<int> fiberParamSetIDs;   // Parameter set ID for each GPU fiber (parallel to gpuFiberIndices)

    // GPU section management
    int gpuSectionID;                    // GPU section ID
    bool gpuEnabled;                     // GPU enable flag
    bool materialClassified;             // Material classification completed flag


    // Computation result structure for 3D sections
    struct SectionResult {
        double N, My, Mz;               // Internal forces: axial force and moments
        double K11, K12, K13;           // Stiffness matrix upper triangle
        double K22, K23, K33;           // Stiffness matrix diagonal and lower triangle
        bool hasError;                  // Error flag
        std::string errorMessage;       // Error message
        int errorCode;                  // Error code

        SectionResult() : N(0), My(0), Mz(0),
                         K11(0), K12(0), K13(0), K22(0), K23(0), K33(0),
                         hasError(false), errorCode(0) {}
    };

    // ============ Core computation functions ============

    // Hybrid computation dispatch
    int computeHybridSection(const Vector &deforms);

    // GPU material computation for 3D section (CORRECTED: proper parameter order)
    SectionResult computeGPUMaterials(double eps0, double kappa_z, double kappa_y);

    // CPU material computation for 3D section
    SectionResult computeCPUMaterials(const Vector &deforms);

    // Material classification
    void classifyFibersByMaterial();

    // Result assembly for 3D section (GPU 3x3 + CPU contributions + torsion)
    void assembleResults(const SectionResult& gpu, const SectionResult& cpu);

    // Torsion computation (independent of fibers)
    void computeIndependentTorsion(const Vector &deforms);

    // Final 4x4 matrix assembly
    void assembleFinal4x4Matrix(const SectionResult& combined);

    // Error handling
    bool handleComputationErrors(const SectionResult& gpu, const SectionResult& cpu);
};

#endif

