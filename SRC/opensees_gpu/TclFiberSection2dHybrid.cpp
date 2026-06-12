#include <elementAPI.h>
#include "FiberSection2dHybrid.h"
#include <OPS_Globals.h>
#include "../material/section/fiber/Fiber.h"

// TCL factory function for FiberSection2dHybrid
void* OPS_FiberSection2dHybrid(void) {
    int numdata = 1;
    int tag;

    if (OPS_GetIntInput(&numdata, &tag) != 0) {
        opserr << "WARNING: Invalid tag for FiberSection2dHybrid\n";
        return 0;
    }

    // Parse optional parameters
    bool compCentroid = true;
    if (OPS_GetNumRemainingInputArgs() > 0) {
        const char* flag = OPS_GetString();
        if (strcmp(flag, "-noCentroid") == 0) {
            compCentroid = false;
        }
    }

    // Create hybrid section object
    int initialCapacity = 100;  // Pre-allocate space for up to 100 fibers
    FiberSection2dHybrid* section = new FiberSection2dHybrid(tag, initialCapacity, compCentroid);

    if (section == nullptr) {
        opserr << "WARNING: Failed to create FiberSection2dHybrid - memory allocation failed\n";
        return 0;
    }

    return section;
}

