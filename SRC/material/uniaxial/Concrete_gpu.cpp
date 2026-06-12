#include "Concrete_gpu.h"
#include <elementAPI.h>
#include <Channel.h>
#include <FEM_ObjectBroker.h>
#include <OPS_Globals.h>
#include <Vector.h>
#include <classTags.h>
#include <cstdlib>  // for atoi, atof functions

// TCL command parser: uniaxialMaterial Concrete_gpu [tag] [E0] [paramSetID]
// Called by OpenSees when parsing TCL script material definitions
// Returns: Concrete_gpu object pointer for OpenSees material registry
void* OPS_Concrete_gpu(void) {

    int numdata = 1;
    int tag;

    if (OPS_GetIntInput(&numdata, &tag) != 0) {
        opserr << "WARNING: Invalid tag for Concrete_gpu material\n";
        opserr << "DEBUG: OPS_GetIntInput failed\n";
        return 0;
    }

    // Parse elastic modulus per CMU (E0 = E_total / n_fiber)
    int numData = 1;
    double E0;

    if (OPS_GetDoubleInput(&numData, &E0) != 0) {
        opserr << "WARNING: Invalid E0 for Concrete_gpu material\n";
        opserr << "DEBUG: OPS_GetDoubleInput failed\n";
        return 0;
    }

    // Parse parameter set ID (1-1000)
    int paramSetID;
    if (OPS_GetIntInput(&numdata, &paramSetID) != 0) {
        opserr << "WARNING: Invalid paramSetID for Concrete_gpu material\n";
        opserr << "DEBUG: OPS_GetIntInput failed for paramSetID\n";
        return 0;
    }

    // Validate paramSetID range
    if (paramSetID < 1 || paramSetID > 1000) {
        opserr << "ERROR: paramSetID must be between 1 and 1000\n";
        return 0;
    }

    Concrete_gpu* material = new Concrete_gpu(tag, E0, paramSetID);
    if (material == nullptr) {
        opserr << "DEBUG: Failed to create Concrete_gpu object - new returned nullptr\n";
        return 0;
    }

    // Create and return material object
    return material;
}

// ============ Constructors and Destructor ============

// Primary constructor: Creates material for user TCL commands
// Used when: uniaxialMaterial Concrete_gpu [tag] [E0] [paramSetID]
Concrete_gpu::Concrete_gpu(int tag, double E0, int paramSetID)
    : UniaxialMaterial(tag, MAT_TAG_Concrete_gpu),
    E0(E0),
    paramSetID(paramSetID),
    trialStrain(0.0),
    commitStrain(0.0)
{
    // Lightweight initialization - no GPU resources allocated here
    // FiberSection2dHybrid will extract E0 and paramSetID during material classification
}

// Default constructor: Required by OpenSees serialization system
// Used for: Object broker, parallel computing, data transfer
Concrete_gpu::Concrete_gpu(void)
    : UniaxialMaterial(0, MAT_TAG_Concrete_gpu),
    E0(0.0),
    paramSetID(0),
    trialStrain(0.0),
    commitStrain(0.0)
{
    // Creates uninitialized object - data will be set via recvSelf()
}

// Destructor: Clean up resources (minimal for this lightweight design)
Concrete_gpu::~Concrete_gpu()
{
    // No dynamic memory or GPU resources to clean up
}

// ============ Object Replication ============

// Creates independent copy of material with same parameters
// Called by: OpenSees during element/section replication
UniaxialMaterial* Concrete_gpu::getCopy(void)
{
    // Create new object with same tag, E0, and paramSetID
    // Note: State variables (strains) are reset to zero in new copy
    return new Concrete_gpu(this->getTag(), E0, paramSetID);
}

// ============ Strain State Management ============

// Sets trial strain state - stores for potential queries
// Note: Actual computation happens in FiberSection2dHybrid GPU kernels
// This is only for interface compatibility and potential debugging
int Concrete_gpu::setTrialStrain(double strain, double strainRate)
{
    trialStrain = strain;
    return 0; // Success
}

// Returns current trial strain
// Called by: OpenSees algorithms, debugging tools, material testers
double Concrete_gpu::getStrain(void)
{
    return trialStrain;
}

// ============ Stress/Tangent Placeholder Functions ============

// Returns stress - placeholder implementation
// Actual stress computation happens on GPU in FiberSection2dHybrid
// Returns 0.0 to indicate no CPU-side computation
double Concrete_gpu::getStress(void)
{
    return 0.0; // GPU handles all stress computation
}

// Returns tangent stiffness - returns initial elastic modulus
// Used by: Algorithms that need initial stiffness estimate
double Concrete_gpu::getTangent(void)
{
    return E0; // Return initial elastic modulus
}

// Returns initial tangent stiffness
// Required by: OpenSees initial stiffness matrix assembly
double Concrete_gpu::getInitialTangent(void)
{
    return E0; // Return initial elastic modulus per CMU
}

// ============ State Commit/Revert Functions ============

// Commits current trial state to committed state
// Called by: OpenSees after successful convergence of analysis step
// Note: GPU state commitment happens in FiberSection2dHybrid
int Concrete_gpu::commitState(void)
{
    commitStrain = trialStrain;
    return 0; // Success
}

// Reverts to last committed state
// Called by: OpenSees when iteration fails to converge
// Note: GPU state reversion happens in FiberSection2dHybrid
int Concrete_gpu::revertToLastCommit(void)
{
    trialStrain = commitStrain;
    return 0; // Success
}

// Reverts to initial state (all zeros)
// Called by: OpenSees when restarting analysis or resetting
int Concrete_gpu::revertToStart(void)
{
    trialStrain = 0.0;
    commitStrain = 0.0;
    return 0; // Success
}

int Concrete_gpu::sendSelf(int cTag, Channel& theChannel)
{
    static Vector data(2);
    data(0) = E0;
    data(1) = paramSetID;
    return theChannel.sendVector(this->getDbTag(), cTag, data);
}

int Concrete_gpu::recvSelf(int cTag, Channel& theChannel, FEM_ObjectBroker& theBroker)
{
    static Vector data(2);
    int res = theChannel.recvVector(this->getDbTag(), cTag, data);
    if (res < 0) return res;

    E0 = data(0);
    paramSetID = static_cast<int>(data(1));

    trialStrain = 0.0;
    commitStrain = 0.0;
    return 0;
}

void Concrete_gpu::Print(OPS_Stream& s, int flag)
{
    s << "Concrete_gpu, tag=" << this->getTag()
        << ", E0=" << E0
        << ", paramSetID=" << paramSetID << endln;
}

