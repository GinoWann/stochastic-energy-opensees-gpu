

// File: Bond_SP01_SI.h
//
// Description: SI unit wrapper for Bond_SP01 material
// This wrapper accepts SI units (MPa, mm) and converts to/from
// Imperial units (ksi, inch) for the underlying Bond_SP01 model.
//
// Written: GINO W., 2025

#ifndef Bond_SP01_SI_h
#define Bond_SP01_SI_h

#include <UniaxialMaterial.h>
#include "Bond_SP01.h"

class Bond_SP01_SI : public UniaxialMaterial
{
public:
    // Constructor with SI units
    // fy, fu: MPa
    // sy, su: mm (interpreted as slip at reference length = 1mm)
    // Kz, R: dimensionless
    Bond_SP01_SI(int tag, double fy_MPa, double sy_mm, double fu_MPa,
                 double su_mm, double Kz, double R);

    // Constructor with optional parameters
    Bond_SP01_SI(int tag, double fy_MPa, double sy_mm, double fu_MPa,
                 double su_mm, double Kz, double R, double Cd,
                 double db_mm, double fc_MPa, double la_mm);

    Bond_SP01_SI();
    ~Bond_SP01_SI();

    const char *getClassType(void) const {return "Bond_SP01_SI";};

    // Interface methods
    int setTrialStrain(double strain, double strainRate = 0.0);
    double getStrain(void);
    double getStress(void);
    double getTangent(void);
    double getInitialTangent(void);

    int commitState(void);
    int revertToLastCommit(void);
    int revertToStart(void);

    UniaxialMaterial *getCopy(void);

    int sendSelf(int commitTag, Channel &theChannel);
    int recvSelf(int commitTag, Channel &theChannel,
                 FEM_ObjectBroker &theBroker);

    void Print(OPS_Stream &s, int flag = 0);

protected:

private:
    Bond_SP01 *theBondMaterial;  // Underlying Bond_SP01 material

    // Unit conversion factors
    static constexpr double MPa_to_ksi = 0.145038;
    static constexpr double mm_to_inch = 0.0393701;
    static constexpr double ksi_to_MPa = 6.89476;
    static constexpr double inch_to_mm = 25.4;

    // Store input parameters for getCopy()
    double fy_SI, sy_SI, fu_SI, su_SI;
    double Kz_val, R_val, Cd_val, db_SI, fc_SI, la_SI;
    bool useDefaultParams;
};

#endif

