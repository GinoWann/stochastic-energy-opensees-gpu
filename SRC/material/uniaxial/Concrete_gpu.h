#ifndef Concrete_gpu_h
#define Concrete_gpu_h

#include <UniaxialMaterial.h>

// Concrete_gpu: GPU-accelerated concrete material for OpenSees
// Purpose: Lightweight data container and type identifier for GPU computation
// Architecture: FiberSection2dHybrid intercepts all computations at section level
// Role: Provides material parameters (E0) and satisfies OpenSees interface requirements
class Concrete_gpu : public UniaxialMaterial
{
public:
    // Primary constructor: Used by TCL command parsing
    // Creates material with specified tag, elastic modulus per CMU, and parameter set ID
    Concrete_gpu(int tag, double E0, int paramSetID);

    // Default constructor: Required by OpenSees serialization/deserialization system
    // Used internally for object broker, parallel computing, and data transfer
    Concrete_gpu();

    ~Concrete_gpu() override;

    // ============ Core Interface Functions ============

    // Material type identifier - enables FiberSection2dHybrid to classify materials
    const char* getClassType(void) const override { return "Concrete_gpu"; } 

    // GPU material marker - key function for hybrid section material classification
    bool isGPUMaterial() const { return true; }

    // Data provider - supplies elastic modulus to FiberSection2dHybrid for GPU upload
    double getE0() const { return E0; }

    // Parameter set ID provider - supplies paramSetID for multi-parameter set support
    int getParamSetID() const { return paramSetID; }

    // ============ Required Pure Virtual Functions ============

    // Object replication - creates independent copy with same tag and E0
    UniaxialMaterial* getCopy(void) override;

    // Strain state management - stores strain for potential queries
    int    setTrialStrain(double strain, double strainRate = 0.0) override;
    double getStrain(void) override;

    // Stress/tangent queries - placeholder implementations (GPU handles actual computation)
    double getStress(void) override;
    double getTangent(void) override;
    double getInitialTangent(void) override;

    // State commit/revert - maintains minimal state consistency for OpenSees framework
    int commitState(void) override;
    int revertToLastCommit(void) override;
    int revertToStart(void) override;

    int  sendSelf(int cTag, Channel& theChannel) override;
    int  recvSelf(int cTag, Channel& theChannel, FEM_ObjectBroker& theBroker) override;
    void Print(OPS_Stream& s, int flag = 0) override;

private:
    // ============ Minimal Data Storage ============

    // Elastic modulus per CMU (E_total / n_fiber)
    // Primary data extracted by FiberSection2dHybrid for GPU computation
    double E0{ 0.0 };

    // Parameter set ID - identifies which damage parameter set to use (1-1000)
    // Extracted by FiberSection2dHybrid for GPU parameter indexing
    int paramSetID{ 0 };

    // Basic strain state tracking - required for getStrain() calls
    // Note: Actual computation happens on GPU, these are for interface compatibility
    double trialStrain{ 0.0 };   // Current trial strain
    double commitStrain{ 0.0 };  // Last committed strain state
};

void* OPS_Concrete_gpu(void);

#endif

