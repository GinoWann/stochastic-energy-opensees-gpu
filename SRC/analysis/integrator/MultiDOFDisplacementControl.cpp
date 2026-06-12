//
// Description: Multi-DOF Displacement Control Integrator Implementation
//
// Written: GINO. W
// Created: 2025
//

#include <MultiDOFDisplacementControl.h>
#include <AnalysisModel.h>
#include <LinearSOE.h>
#include <Vector.h>
#include <Matrix.h>
#include <Channel.h>
#include <Domain.h>
#include <Node.h>
#include <DOF_Group.h>
#include <ID.h>
#include <elementAPI.h>
#include <math.h>

// Static member variable definitions (GINO. W 2025.10.01)
// These must be defined outside the class per C++ rules
int MultiDOFDisplacementControl::persistentLoadDOFs = 0;
int* MultiDOFDisplacementControl::persistentLoadNodes = 0;
int* MultiDOFDisplacementControl::persistentLoadDofs = 0;
double* MultiDOFDisplacementControl::persistentLoadValues = 0;

// Constructor
MultiDOFDisplacementControl::MultiDOFDisplacementControl(
    int numDOFs,
    int* nodes,
    int* dofs,
    double* increments,
    Domain* domain,
    int numLoads,         // GINO. W 2025.10.01
    int* loadNodes,       // GINO. W 2025.10.01
    int* loadDofs,        // GINO. W 2025.10.01
    double* loadIncrements) // GINO. W 2025.10.01
: StaticIntegrator(INTEGRATOR_TAGS_MultiDOFDisplacementControl),
  nControlDOFs(numDOFs),
  theDomain(domain),
  nLoadDOFs(numLoads),  // GINO. W 2025.10.01
  deltaUbar(0), deltaU(0), deltaUstep(0), additionalLoad(0)  // GINO. W 2025.10.01
{
    // Allocate arrays for control parameters
    controlNodeTags = new int[nControlDOFs];
    controlDofIndices = new int[nControlDOFs];
    targetIncrements = new double[nControlDOFs];
    controlDofIDs = new int[nControlDOFs];
    lambdaFactors = new double[nControlDOFs];
    lambdaStep = new double[nControlDOFs];

    // Allocate arrays for vectors
    phatVectors = new Vector*[nControlDOFs];
    deltaUhatVectors = new Vector*[nControlDOFs];

    // Copy input data
    for (int i = 0; i < nControlDOFs; i++) {
        controlNodeTags[i] = nodes[i];
        controlDofIndices[i] = dofs[i];
        targetIncrements[i] = increments[i];
        controlDofIDs[i] = -1;  // Will be determined in domainChanged
        lambdaFactors[i] = 0.0;
        lambdaStep[i] = 0.0;
        phatVectors[i] = 0;
        deltaUhatVectors[i] = 0;
    }

    // Allocate and initialize load control arrays (GINO. W 2025.10.01)
    if (nLoadDOFs > 0) {
        loadNodeTags = new int[nLoadDOFs];
        loadDofIndices = new int[nLoadDOFs];
        loadIncrs = new double[nLoadDOFs];
        loadCumulative = new double[nLoadDOFs];
        loadDofIDs = new int[nLoadDOFs];

        for (int i = 0; i < nLoadDOFs; i++) {
            loadNodeTags[i] = loadNodes[i];
            loadDofIndices[i] = loadDofs[i];
            loadIncrs[i] = loadIncrements[i];
            loadDofIDs[i] = -1;  // Will be determined in domainChanged
        }

        // Try to restore cumulative loads from static persistent storage (GINO. W 2025.10.01)
        // This allows load state to survive integrator object recreation
        bool restored = false;
        if (persistentLoadValues != 0 && persistentLoadDOFs == nLoadDOFs) {
            // Check if node tags and DOF indices match
            bool match = true;
            for (int i = 0; i < nLoadDOFs; i++) {
                if (persistentLoadNodes[i] != loadNodes[i] ||
                    persistentLoadDofs[i] != loadDofs[i]) {
                    match = false;
                    break;
                }
            }

            if (match) {
                // Match successful, restore cumulative loads from persistent storage
                for (int i = 0; i < nLoadDOFs; i++) {
                    loadCumulative[i] = persistentLoadValues[i];
                }
                restored = true;
                // opserr << "MultiDOFDisplacementControl: Restored " << nLoadDOFs << " persistent loads\n";
                // for (int i = 0; i < nLoadDOFs; i++) {
                //     opserr << "  Load[" << i << "]: Node " << loadNodeTags[i]
                //            << " DOF " << (loadDofIndices[i]+1)
                //            << " = " << loadCumulative[i] << "\n";
                // }
            }
        }

        // If restoration failed, initialize to zero
        if (!restored) {
            for (int i = 0; i < nLoadDOFs; i++) {
                loadCumulative[i] = 0.0;
            }
            // opserr << "MultiDOFDisplacementControl: No persistent loads restored (initialized to zero)\n";
        }
    } else {
        loadNodeTags = 0;
        loadDofIndices = 0;
        loadIncrs = 0;
        loadCumulative = 0;
        loadDofIDs = 0;
    }
}

// Destructor
MultiDOFDisplacementControl::~MultiDOFDisplacementControl()
{
    if (controlNodeTags) delete[] controlNodeTags;
    if (controlDofIndices) delete[] controlDofIndices;
    if (targetIncrements) delete[] targetIncrements;
    if (controlDofIDs) delete[] controlDofIDs;
    if (lambdaFactors) delete[] lambdaFactors;
    if (lambdaStep) delete[] lambdaStep;

    if (phatVectors) {
        for (int i = 0; i < nControlDOFs; i++)
            if (phatVectors[i]) delete phatVectors[i];
        delete[] phatVectors;
    }

    if (deltaUhatVectors) {
        for (int i = 0; i < nControlDOFs; i++)
            if (deltaUhatVectors[i]) delete deltaUhatVectors[i];
        delete[] deltaUhatVectors;
    }

    if (deltaUbar) delete deltaUbar;
    if (deltaU) delete deltaU;
    if (deltaUstep) delete deltaUstep;

    // Save load cumulative to static persistent storage before destruction (GINO. W 2025.10.01)
    if (nLoadDOFs > 0 && loadCumulative != 0) {
        // Check if any cumulative load is non-zero
        bool hasNonZeroLoad = false;
        for (int i = 0; i < nLoadDOFs; i++) {
            if (loadCumulative[i] != 0.0) {
                hasNonZeroLoad = true;
                break;
            }
        }

        // Only save if we have non-zero loads, to avoid overwriting valid persistent data
        // with zeros from a newly-constructed-then-immediately-deleted integrator
        if (hasNonZeroLoad) {
            // Free existing persistent storage if any
            if (persistentLoadValues != 0) {
                delete[] persistentLoadValues;
                delete[] persistentLoadNodes;
                delete[] persistentLoadDofs;
            }

            // Allocate new persistent storage
            persistentLoadDOFs = nLoadDOFs;
            persistentLoadNodes = new int[nLoadDOFs];
            persistentLoadDofs = new int[nLoadDOFs];
            persistentLoadValues = new double[nLoadDOFs];

            // Copy current state to persistent storage
            for (int i = 0; i < nLoadDOFs; i++) {
                persistentLoadNodes[i] = loadNodeTags[i];
                persistentLoadDofs[i] = loadDofIndices[i];
                persistentLoadValues[i] = loadCumulative[i];
            }

            // opserr << "MultiDOFDisplacementControl: Saved " << nLoadDOFs << " persistent loads\n";
            // for (int i = 0; i < nLoadDOFs; i++) {
            //     opserr << "  Load[" << i << "]: Node " << loadNodeTags[i]
            //            << " DOF " << (loadDofIndices[i]+1)
            //            << " = " << loadCumulative[i] << "\n";
            // }
        } else {
            // opserr << "MultiDOFDisplacementControl: Skipping save (all loads are zero)\n";
        }
    }

    // Clean up load control arrays (GINO. W 2025.10.01)
    if (loadNodeTags) delete[] loadNodeTags;
    if (loadDofIndices) delete[] loadDofIndices;
    if (loadIncrs) delete[] loadIncrs;
    if (loadCumulative) delete[] loadCumulative;
    if (loadDofIDs) delete[] loadDofIDs;
    if (additionalLoad) delete additionalLoad;
}

// Domain changed: initialize reference loads
int MultiDOFDisplacementControl::domainChanged(void)
{
    AnalysisModel* theModel = this->getAnalysisModel();
    LinearSOE* theLinSOE = this->getLinearSOE();

    if (theModel == 0 || theLinSOE == 0) {
        opserr << "ERROR: MultiDOFDisplacementControl::domainChanged() - ";
        opserr << "No AnalysisModel or LinearSOE set\n";
        return -1;
    }

    int size = theModel->getNumEqn();

    // Allocate/resize working vectors
    if (deltaUbar == 0 || deltaUbar->Size() != size) {
        if (deltaUbar != 0) delete deltaUbar;
        deltaUbar = new Vector(size);
    }

    if (deltaU == 0 || deltaU->Size() != size) {
        if (deltaU != 0) delete deltaU;
        deltaU = new Vector(size);
    }

    if (deltaUstep == 0 || deltaUstep->Size() != size) {
        if (deltaUstep != 0) delete deltaUstep;
        deltaUstep = new Vector(size);
    }

    // Allocate additional load vector if needed (GINO. W 2025.10.01)
    if (nLoadDOFs > 0) {
        if (additionalLoad == 0 || additionalLoad->Size() != size) {
            if (additionalLoad != 0) delete additionalLoad;
            additionalLoad = new Vector(size);
        }
        additionalLoad->Zero();
    }

    // Create reference load vectors and determine system DOF IDs
    for (int i = 0; i < nControlDOFs; i++) {
        // Allocate phat vector
        if (phatVectors[i] == 0 || phatVectors[i]->Size() != size) {
            if (phatVectors[i] != 0) delete phatVectors[i];
            phatVectors[i] = new Vector(size);
        }
        phatVectors[i]->Zero();

        // Allocate deltaUhat vector
        if (deltaUhatVectors[i] == 0 || deltaUhatVectors[i]->Size() != size) {
            if (deltaUhatVectors[i] != 0) delete deltaUhatVectors[i];
            deltaUhatVectors[i] = new Vector(size);
        }

        // Get node and determine system DOF ID
        Node* theNode = theDomain->getNode(controlNodeTags[i]);
        if (theNode == 0) {
            opserr << "ERROR: MultiDOFDisplacementControl::domainChanged() - ";
            opserr << "Node " << controlNodeTags[i] << " not found\n";
            return -1;
        }

        DOF_Group* theGroup = theNode->getDOF_GroupPtr();
        if (theGroup == 0) {
            opserr << "ERROR: MultiDOFDisplacementControl::domainChanged() - ";
            opserr << "DOF_Group not set for node " << controlNodeTags[i] << "\n";
            return -1;
        }

        const ID& theID = theGroup->getID();
        int localDof = controlDofIndices[i];

        if (localDof < 0 || localDof >= theID.Size()) {
            opserr << "ERROR: MultiDOFDisplacementControl::domainChanged() - ";
            opserr << "Invalid DOF " << localDof << " for node " << controlNodeTags[i] << "\n";
            return -1;
        }

        controlDofIDs[i] = theID(localDof);

        if (controlDofIDs[i] < 0) {
            opserr << "ERROR: MultiDOFDisplacementControl::domainChanged() - ";
            opserr << "DOF " << localDof << " at node " << controlNodeTags[i] << " is constrained\n";
            return -1;
        }

        // Construct reference load: unit load at controlled DOF
        (*phatVectors[i])(controlDofIDs[i]) = 1.0;
    }

    // Determine system DOF IDs for load-controlled DOFs (GINO. W 2025.10.01)
    for (int i = 0; i < nLoadDOFs; i++) {
        Node* theNode = theDomain->getNode(loadNodeTags[i]);
        if (theNode == 0) {
            opserr << "ERROR: MultiDOFDisplacementControl::domainChanged() - ";
            opserr << "Load node " << loadNodeTags[i] << " not found\n";
            return -1;
        }

        DOF_Group* theGroup = theNode->getDOF_GroupPtr();
        if (theGroup == 0) {
            opserr << "ERROR: MultiDOFDisplacementControl::domainChanged() - ";
            opserr << "DOF_Group not set for load node " << loadNodeTags[i] << "\n";
            return -1;
        }

        const ID& theID = theGroup->getID();
        int localDof = loadDofIndices[i];

        if (localDof < 0 || localDof >= theID.Size()) {
            opserr << "ERROR: MultiDOFDisplacementControl::domainChanged() - ";
            opserr << "Invalid load DOF " << localDof << " for node " << loadNodeTags[i] << "\n";
            return -1;
        }

        loadDofIDs[i] = theID(localDof);

        if (loadDofIDs[i] < 0) {
            opserr << "ERROR: MultiDOFDisplacementControl::domainChanged() - ";
            opserr << "Load DOF " << localDof << " at node " << loadNodeTags[i] << " is constrained\n";
            return -1;
        }
    }

    // Retry restoring persistent loads if constructor failed (GINO. W 2025.10.02)
    // This handles the case where old integrator was destructed after new one was constructed
    if (nLoadDOFs > 0 && loadCumulative != 0) {
        bool allZero = true;
        for (int i = 0; i < nLoadDOFs; i++) {
            if (loadCumulative[i] != 0.0) {
                allZero = false;
                break;
            }
        }

        // If current loadCumulative is all zeros but persistent storage has data, restore it
        if (allZero && persistentLoadValues != 0 && persistentLoadDOFs == nLoadDOFs) {
            bool match = true;
            for (int i = 0; i < nLoadDOFs; i++) {
                if (persistentLoadNodes[i] != loadNodeTags[i] ||
                    persistentLoadDofs[i] != loadDofIndices[i]) {
                    match = false;
                    break;
                }
            }

            if (match) {
                for (int i = 0; i < nLoadDOFs; i++) {
                    loadCumulative[i] = persistentLoadValues[i];
                }
                // opserr << "MultiDOFDisplacementControl::domainChanged() - Restored " << nLoadDOFs << " persistent loads\n";
                // for (int i = 0; i < nLoadDOFs; i++) {
                //     opserr << "  Load[" << i << "]: Node " << loadNodeTags[i]
                //            << " DOF " << (loadDofIndices[i]+1)
                //            << " = " << loadCumulative[i] << "\n";
                // }
            }
        }
    }

    return 0;
}

// New step: predict and solve for load factors
int MultiDOFDisplacementControl::newStep(void)
{
    AnalysisModel* theModel = this->getAnalysisModel();
    LinearSOE* theLinSOE = this->getLinearSOE();

    if (theModel == 0 || theLinSOE == 0) {
        opserr << "ERROR: MultiDOFDisplacementControl::newStep() - ";
        opserr << "No AnalysisModel or LinearSOE set\n";
        return -1;
    }

    // Reset accumulated displacement for this step
    deltaUstep->Zero();
    for (int i = 0; i < nControlDOFs; i++) {
        lambdaStep[i] = 0.0;
    }

    // Step 1: Accumulate load increments (GINO. W 2025.10.01)
    // This cumulative value persists across steps in the integrator object
    if (nLoadDOFs > 0) {
        for (int i = 0; i < nLoadDOFs; i++) {
            loadCumulative[i] += loadIncrs[i];
        }
    }

    // Step 2: Apply cumulative loads to nodes BEFORE formUnbalance (GINO. W 2025.10.01)
    // Note: Node loads are zeroed during commit by Domain::applyLoad()
    // So we must reset the full cumulative value each step, not just add increment
    if (nLoadDOFs > 0) {
        for (int i = 0; i < nLoadDOFs; i++) {
            Node* theNode = theDomain->getNode(loadNodeTags[i]);
            if (theNode != 0) {
                Vector loadVec(6);
                loadVec.Zero();
                loadVec(loadDofIndices[i]) = loadCumulative[i];  // Use cumulative, not increment
                theNode->addUnbalancedLoad(loadVec);
            }
        }
    }

    // Form tangent stiffness and unbalance
    // formUnbalance will collect node loads into RHS
    this->formTangent();
    this->formUnbalance();

    // Solve for residual displacement: K * deltaUbar = R (+ P_additional if present)
    if (theLinSOE->solve() < 0) {
        opserr << "ERROR: MultiDOFDisplacementControl::newStep() - ";
        opserr << "Failed to solve for residual displacement\n";
        return -1;
    }
    (*deltaUbar) = theLinSOE->getX();

    // Solve elastic predictors: K * deltaUhat[i] = phat[i]
    for (int i = 0; i < nControlDOFs; i++) {
        theLinSOE->setB(*phatVectors[i]);
        if (theLinSOE->solve() < 0) {
            opserr << "ERROR: MultiDOFDisplacementControl::newStep() - ";
            opserr << "Solver failed for phat vector " << i << "\n";
            return -1;
        }
        (*deltaUhatVectors[i]) = theLinSOE->getX();
    }

    // Solve linear system for load factors
    if (solveLinearSystem() < 0) {
        opserr << "ERROR: MultiDOFDisplacementControl::newStep() - ";
        opserr << "Failed to solve for load factors\n";
        opserr << "deltaUbar at control DOFs: ";
        for (int i = 0; i < nControlDOFs; i++) {
            opserr << (*deltaUbar)(controlDofIDs[i]) << " ";
        }
        opserr << "\n";
        return -1;
    }

    // Compute total displacement increment: dU = dUbar + sum(lambda[i] * dUhat[i])
    (*deltaU) = (*deltaUbar);
    for (int i = 0; i < nControlDOFs; i++) {
        deltaU->addVector(1.0, *deltaUhatVectors[i], lambdaFactors[i]);
        lambdaStep[i] = lambdaFactors[i];
    }

    (*deltaUstep) = (*deltaU);

    // Update model
    theModel->incrDisp(*deltaU);

    if (theModel->updateDomain() < 0) {
        opserr << "ERROR: MultiDOFDisplacementControl::newStep() - ";
        opserr << "Failed to update domain\n";
        return -1;
    }

    return 0;
}

// Update: correct residual
int MultiDOFDisplacementControl::update(const Vector& dU)
{
    AnalysisModel* theModel = this->getAnalysisModel();
    LinearSOE* theLinSOE = this->getLinearSOE();

    if (theModel == 0 || theLinSOE == 0) {
        opserr << "ERROR: MultiDOFDisplacementControl::update() - ";
        opserr << "No AnalysisModel or LinearSOE set\n";
        return -1;
    }

    // Store residual displacement
    (*deltaUbar) = dU;

    // Solve elastic predictors again
    for (int i = 0; i < nControlDOFs; i++) {
        theLinSOE->setB(*phatVectors[i]);
        theLinSOE->solve();
        (*deltaUhatVectors[i]) = theLinSOE->getX();
    }

    // Solve for correction factors
    if (solveLinearSystem() < 0) {
        return -1;
    }

    // Compute corrected displacement
    (*deltaU) = (*deltaUbar);
    for (int i = 0; i < nControlDOFs; i++) {
        deltaU->addVector(1.0, *deltaUhatVectors[i], lambdaFactors[i]);
        lambdaStep[i] += lambdaFactors[i];
    }

    // Accumulate
    (*deltaUstep) += (*deltaU);

    // Update model
    theModel->incrDisp(*deltaU);

    if (theModel->updateDomain() < 0) {
        opserr << "ERROR: MultiDOFDisplacementControl::update() - ";
        opserr << "Failed to update domain\n";
        return -1;
    }

    // Set X for convergence test
    theLinSOE->setX(*deltaU);

    return 0;
}

// Solve linear system: A * lambda = b
int MultiDOFDisplacementControl::solveLinearSystem()
{
    // Build matrix A[i][j] = deltaUhat[j](controlDofID[i])
    // Build RHS b[i] = targetIncr[i] - deltaUstep[i] - deltaUbar[i]
    Matrix A(nControlDOFs, nControlDOFs);
    Vector b(nControlDOFs);

    for (int i = 0; i < nControlDOFs; i++) {
        for (int j = 0; j < nControlDOFs; j++) {
            A(i, j) = (*deltaUhatVectors[j])(controlDofIDs[i]);
        }
        // Target increment minus already accumulated displacement minus residual displacement
        b(i) = targetIncrements[i] - (*deltaUstep)(controlDofIDs[i]) - (*deltaUbar)(controlDofIDs[i]);
    }

    // Solve A * lambda = b
    Vector lambda(nControlDOFs);
    if (A.Solve(b, lambda) < 0) {
        opserr << "ERROR: MultiDOFDisplacementControl::solveLinearSystem() - ";
        opserr << "Singular matrix, cannot solve for load factors\n";
        opserr << "Matrix A:\n" << A;
        return -1;
    }

    // Store results
    for (int i = 0; i < nControlDOFs; i++) {
        lambdaFactors[i] = lambda(i);
    }

    return 0;
}

// Serialization (stub implementation)
int MultiDOFDisplacementControl::sendSelf(int commitTag, Channel& theChannel)
{
    // TODO: Implement if parallel processing is needed
    return 0;
}

int MultiDOFDisplacementControl::recvSelf(int commitTag, Channel& theChannel, FEM_ObjectBroker& theBroker)
{
    // TODO: Implement if parallel processing is needed
    return 0;
}

void MultiDOFDisplacementControl::Print(OPS_Stream& s, int flag)
{
    s << "MultiDOFDisplacementControl: controlling " << nControlDOFs << " DOFs\n";
    for (int i = 0; i < nControlDOFs; i++) {
        s << "  DOF " << i << ": Node " << controlNodeTags[i]
          << ", Local DOF " << controlDofIndices[i]
          << ", Increment " << targetIncrements[i] << endln;
    }
}

// TCL Parser function
void* OPS_MultiDOFDisplacementControlIntegrator()
{
    // Syntax: integrator MultiDOFDisplacementControl numDOFs node1 dof1 incr1 node2 dof2 incr2 ...
    // Example: integrator MultiDOFDisplacementControl 2  5 2 0.1  5 3 0.15

    int numArgs = OPS_GetNumRemainingInputArgs();

    if (numArgs < 1) {
        opserr << "ERROR: integrator MultiDOFDisplacementControl numDOFs node1 dof1 incr1 [node2 dof2 incr2 ...]\n";
        return 0;
    }

    // Read number of controlled DOFs
    int numDOFs;
    int numData = 1;
    if (OPS_GetIntInput(&numData, &numDOFs) < 0) {
        opserr << "ERROR: MultiDOFDisplacementControl - failed to read numDOFs\n";
        return 0;
    }

    if (numDOFs < 1) {
        opserr << "ERROR: MultiDOFDisplacementControl - numDOFs must be >= 1\n";
        return 0;
    }

    // Check if we have enough arguments
    int requiredArgs = 1 + numDOFs * 3;  // numDOFs + (node, dof, incr) * numDOFs
    if (numArgs < requiredArgs) {
        opserr << "ERROR: MultiDOFDisplacementControl - insufficient arguments\n";
        opserr << "Required: numDOFs node1 dof1 incr1 [node2 dof2 incr2 ...]\n";
        opserr << "Expected " << requiredArgs << " arguments, got " << numArgs << "\n";
        return 0;
    }

    // Allocate arrays
    int* nodes = new int[numDOFs];
    int* dofs = new int[numDOFs];
    double* increments = new double[numDOFs];

    // Read data for each controlled DOF
    for (int i = 0; i < numDOFs; i++) {
        // Read node tag
        numData = 1;
        if (OPS_GetIntInput(&numData, &nodes[i]) < 0) {
            opserr << "ERROR: MultiDOFDisplacementControl - failed to read node tag for DOF " << i << "\n";
            delete[] nodes;
            delete[] dofs;
            delete[] increments;
            return 0;
        }

        // Read dof index (1-based in TCL, convert to 0-based)
        numData = 1;
        int dofInput;
        if (OPS_GetIntInput(&numData, &dofInput) < 0) {
            opserr << "ERROR: MultiDOFDisplacementControl - failed to read dof index for DOF " << i << "\n";
            delete[] nodes;
            delete[] dofs;
            delete[] increments;
            return 0;
        }
        dofs[i] = dofInput - 1;  // Convert 1-based to 0-based

        if (dofs[i] < 0 || dofs[i] >= 6) {
            opserr << "ERROR: MultiDOFDisplacementControl - dof must be between 1 and 6\n";
            delete[] nodes;
            delete[] dofs;
            delete[] increments;
            return 0;
        }

        // Read increment
        numData = 1;
        if (OPS_GetDoubleInput(&numData, &increments[i]) < 0) {
            opserr << "ERROR: MultiDOFDisplacementControl - failed to read increment for DOF " << i << "\n";
            delete[] nodes;
            delete[] dofs;
            delete[] increments;
            return 0;
        }
    }

    // Get domain
    Domain* theDomain = OPS_GetDomain();
    if (theDomain == 0) {
        opserr << "ERROR: MultiDOFDisplacementControl - no domain available\n";
        delete[] nodes;
        delete[] dofs;
        delete[] increments;
        return 0;
    }

    // Create integrator
    MultiDOFDisplacementControl* theIntegrator =
        new MultiDOFDisplacementControl(numDOFs, nodes, dofs, increments, theDomain);

    // Clean up temporary arrays (constructor makes copies)
    delete[] nodes;
    delete[] dofs;
    delete[] increments;

    if (theIntegrator == 0) {
        opserr << "ERROR: MultiDOFDisplacementControl - failed to create integrator\n";
        return 0;
    }

    return theIntegrator;
}

