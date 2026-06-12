//
// Description: Multi-DOF Displacement Control Integrator
// This integrator allows independent control of multiple DOFs simultaneously
// solving the constraint: Î”U_i = targetIncrement_i for i = 1,2,...,nDOFs
//
// Written: GINO. W
// Created: 2025
//

#ifndef MultiDOFDisplacementControl_h
#define MultiDOFDisplacementControl_h

#include <StaticIntegrator.h>
#include <Vector.h>
#include <Matrix.h>

class LinearSOE;
class AnalysisModel;
class Domain;
class Node;

class MultiDOFDisplacementControl : public StaticIntegrator
{
public:
    // Constructor
    MultiDOFDisplacementControl(
        int numDOFs,              // Number of controlled DOFs
        int* nodes,               // Array of node tags
        int* dofs,                // Array of dof indices (0-based)
        double* increments,       // Array of target increments
        Domain* theDomain,
        int numLoads = 0,         // Number of additional load increments (GINO. W 2025.10.01)
        int* loadNodes = 0,       // Array of node tags for loads (GINO. W 2025.10.01)
        int* loadDofs = 0,        // Array of dof indices for loads (GINO. W 2025.10.01)
        double* loadIncrements = 0 // Array of load increments (GINO. W 2025.10.01)
    );

    ~MultiDOFDisplacementControl();

    // Mandatory virtual functions from StaticIntegrator
    int newStep(void);
    int update(const Vector& deltaU);
    int domainChanged(void);

    // Serialization
    int sendSelf(int commitTag, Channel& theChannel);
    int recvSelf(int commitTag, Channel& theChannel, FEM_ObjectBroker& theBroker);

    void Print(OPS_Stream& s, int flag = 0);

protected:

private:
    // Control parameters
    int nControlDOFs;              // Number of controlled DOFs
    int* controlNodeTags;          // Node tags [nControlDOFs]
    int* controlDofIndices;        // DOF indices (0-based) [nControlDOFs]
    double* targetIncrements;      // Target displacement increments [nControlDOFs]
    int* controlDofIDs;            // System-level DOF IDs [nControlDOFs]

    Domain* theDomain;

    // Additional load control parameters (GINO. W 2025.10.01)
    int nLoadDOFs;                 // Number of load-controlled DOFs
    int* loadNodeTags;             // Node tags for loads [nLoadDOFs]
    int* loadDofIndices;           // DOF indices for loads (0-based) [nLoadDOFs]
    double* loadIncrs;             // Load increments per step [nLoadDOFs]
    double* loadCumulative;        // Cumulative loads (survives applyLoad clearing) [nLoadDOFs]
    int* loadDofIDs;               // System-level DOF IDs for loads [nLoadDOFs]

    // Static persistent storage for load cumulative across integrator recreations (GINO. W 2025.10.01)
    // These static variables survive object destruction and allow load state preservation
    static int persistentLoadDOFs;        // Number of persistent load DOFs
    static int* persistentLoadNodes;      // Node tags of persistent loads
    static int* persistentLoadDofs;       // DOF indices of persistent loads
    static double* persistentLoadValues;  // Cumulative load values to preserve

    // Working vectors
    Vector** phatVectors;          // Reference load vectors [nControlDOFs]
    Vector** deltaUhatVectors;     // Elastic predictor vectors [nControlDOFs]
    Vector* deltaUbar;             // Residual displacement
    Vector* deltaU;                // Total displacement increment
    Vector* deltaUstep;            // Accumulated displacement
    Vector* additionalLoad;        // Additional load vector (GINO. W 2025.10.01)

    // Load factors
    double* lambdaFactors;         // Load factor for each controlled DOF [nControlDOFs]
    double* lambdaStep;            // Accumulated load factors [nControlDOFs]

    // Private methods
    int solveLinearSystem();       // Solve for lambda factors
};

#endif

