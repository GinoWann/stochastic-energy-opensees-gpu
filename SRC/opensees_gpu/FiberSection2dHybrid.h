#ifndef FiberSection2dHybrid_h
#define FiberSection2dHybrid_h

#include <FiberSection2d.h>
#include <vector>
#include <future>
#include <memory>
#include <string>
// Forward declarations
class GPUPreprocessor;
class Fiber;

class FiberSection2dHybrid : public FiberSection2d
{
public:
    // Default constructor: Required for getCopy() with direct copy approach
    FiberSection2dHybrid();

    // Constructor: compatible with existing FiberSection2d interface
    FiberSection2dHybrid(int tag, int numFibers, bool compCentroid = true);
    virtual ~FiberSection2dHybrid();

    // ============ Core override functions ============

    // Override computation function: implement hybrid CPU+GPU computation
    // DESIGN NOTE: This implementation follows OpenSees framework consistency:
    // Like Concrete02 material's setTrialStrain(), every call starts by restoring
    // all state variables from committed to trial state, ensuring correct incremental
    // computation in Newton-Raphson iterations.
    virtual int setTrialSectionDeformation(const Vector &deforms) override;

    // Override state management functions: synchronize GPU state with OpenSees framework
    virtual int commitState(void) override;
    virtual int revertToLastCommit(void) override;
    virtual int revertToStart(void) override;

    // Override fiber addition function: implement material classification
    virtual int addFiber(Fiber &theFiber);

    // Override object copy function
    virtual SectionForceDeformation *getCopy(void) override;

    // Type identification
    const char *getClassType(void) const override { return "FiberSection2dHybrid"; }

    // GPU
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

    double getFiberY(int fiberIndex) const {
        if (fiberIndex >= 0 && fiberIndex < numFibers) {
            return matData[2 * fiberIndex];
        }
        return 0.0;
    }

    double getFiberArea(int fiberIndex) const {
        if (fiberIndex >= 0 && fiberIndex < numFibers) {
            return matData[2 * fiberIndex + 1];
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

    // Computation result structure
    struct SectionResult {
        double N, M;                     // Internal forces
        double K11, K12, K22;           // Stiffness components
        bool hasError;                   // Error flag
        std::string errorMessage;        // Error message
        int errorCode;                   // Error code

        SectionResult() : N(0), M(0), K11(0), K12(0), K22(0),
                         hasError(false), errorCode(0) {}
    };

    // ============ Core computation functions ============

    // Hybrid computation dispatch
    int computeHybridSection(const Vector &deforms);

    // GPU material computation
    SectionResult computeGPUMaterials(double eps0, double kappa);

    // CPU material computation
    SectionResult computeCPUMaterials(const Vector &deforms);

    // Material classification
    void classifyFibersByMaterial();

    // Result assembly
    void assembleResults(const SectionResult& gpu, const SectionResult& cpu);

    // Error handling
    bool handleComputationErrors(const SectionResult& gpu, const SectionResult& cpu);
};

#endif

