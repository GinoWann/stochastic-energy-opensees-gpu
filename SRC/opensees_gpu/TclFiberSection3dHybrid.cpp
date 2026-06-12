#include <elementAPI.h>
#include "FiberSection3dHybrid.h"
#include <OPS_Globals.h>
#include <ElasticMaterial.h>
#include "../material/section/fiber/Fiber.h"

// TCL factory function for FiberSection3dHybrid
void* OPS_FiberSection3dHybrid(void) {
    int numdata = 1;
    int tag;

    if (OPS_GetIntInput(&numdata, &tag) != 0) {
        opserr << "WARNING: Invalid tag for FiberSection3dHybrid\n";
        return 0;
    }

    // Parse torsion material - REQUIRED for 3D sections
    UniaxialMaterial *torsion = 0;
    bool deleteTorsion = false;
    bool compCentroid = true;

    if (OPS_GetNumRemainingInputArgs() < 2) {
        opserr << "WARNING: torsion not specified for FiberSection3dHybrid\n";
        opserr << "Use either -GJ $GJ or -torsion $matTag\n";
        opserr << "\nFiberSection3dHybrid section: " << tag << endln;
        return 0;
    }

    // Parse torsion parameters
    while (OPS_GetNumRemainingInputArgs() > 0) {
        const char* opt = OPS_GetString();

        if (strcmp(opt, "-noCentroid") == 0) {
            compCentroid = false;
        }
        else if (strcmp(opt, "-GJ") == 0 && OPS_GetNumRemainingInputArgs() > 0) {
            numdata = 1;
            double GJ;
            if (OPS_GetDoubleInput(&numdata, &GJ) < 0) {
                opserr << "WARNING: failed to read GJ for FiberSection3dHybrid\n";
                return 0;
            }
            torsion = new ElasticMaterial(0, GJ);
            deleteTorsion = true;
        }
        else if (strcmp(opt, "-torsion") == 0 && OPS_GetNumRemainingInputArgs() > 0) {
            numdata = 1;
            int torsionTag;
            if (OPS_GetIntInput(&numdata, &torsionTag) < 0) {
                opserr << "WARNING: failed to read torsion material tag for FiberSection3dHybrid\n";
                return 0;
            }
            torsion = OPS_getUniaxialMaterial(torsionTag);
            if (torsion == 0) {
                opserr << "WARNING: torsion material " << torsionTag << " not found for FiberSection3dHybrid " << tag << endln;
                return 0;
            }
        }
    }

    if (torsion == 0) {
        opserr << "WARNING: no torsion specified for FiberSection3dHybrid " << tag << endln;
        opserr << "Use either -GJ $GJ or -torsion $matTag\n";
        return 0;
    }

    // Create 3D hybrid section object
    int initialCapacity = 100;  // Pre-allocate space for up to 100 fibers
    FiberSection3dHybrid* section = new FiberSection3dHybrid(tag, initialCapacity, *torsion, compCentroid);

    if (section == nullptr) {
        opserr << "WARNING: Failed to create FiberSection3dHybrid - memory allocation failed\n";
        if (deleteTorsion) delete torsion;
        return 0;
    }

    return section;
}

