

// File: Bond_SP01_SI.cpp
//
// Description: SI unit wrapper for Bond_SP01 material
//
// Written: GINO W., 2025

#include "Bond_SP01_SI.h"
#include <classTags.h>
#include <elementAPI.h>
#include <Vector.h>
#include <Channel.h>
#include <math.h>
#include <float.h>
#include <string.h>
#include <stdlib.h>

// Forward declaration for G3_Runtime (defined in runtime system)
class G3_Runtime;

// New runtime API version (with parameters)
void *OPS_Bond_SP01_SI(G3_Runtime *rt, int argc, const char **argv)
{
    // Pointer to a uniaxial material that will be returned
    UniaxialMaterial *theMaterial = 0;

    int numInput = argc - 2;  // argc includes "uniaxialMaterial" and "Bond_SP01_SI"
    if (numInput != 7 && numInput != 11) {
        opserr << "Invalid #args, uniaxialMaterial Bond_SP01_SI tag? fy? sy? fu? su? b? R?";
        opserr << " <Cd? db? fc? la?>" << endln;
        return 0;
    }

    // Parse arguments: argv[2] is tag, argv[3]... are material parameters
    if (argc < 9) {
        opserr << "WARNING insufficient args for uniaxialMaterial Bond_SP01_SI\n";
        return 0;
    }

    int tag = atoi(argv[2]);
    double dData[10];

    for (int i = 0; i < numInput - 1; i++) {
        dData[i] = atof(argv[3 + i]);
    }

    if (numInput == 7) {
        // Simple constructor: tag fy sy fu su Kz R
        theMaterial = new Bond_SP01_SI(tag, dData[0], dData[1],
                                       dData[2], dData[3], dData[4], dData[5]);
    }
    else {
        // Full constructor: tag fy sy fu su Kz R Cd db fc la
        theMaterial = new Bond_SP01_SI(tag, dData[0], dData[1],
                                       dData[2], dData[3], dData[4], dData[5],
                                       dData[6], dData[7], dData[8], dData[9]);
    }

    if (theMaterial == 0) {
        opserr << "WARNING could not create uniaxialMaterial of type Bond_SP01_SI\n";
        return 0;
    }

    return theMaterial;
}

// Old TCL API version (without parameters) - calls OPS_GetNumRemainingInputArgs
void *OPS_Bond_SP01_SI(void)
{
    UniaxialMaterial *theMaterial = 0;

    int numInput = OPS_GetNumRemainingInputArgs();
    if (numInput != 7 && numInput != 11) {
        opserr << "Invalid #args, uniaxialMaterial Bond_SP01_SI tag? fy? sy? fu? su? b? R?";
        opserr << " <Cd? db? fc? la?>" << endln;
        return 0;
    }

    int iData[1];
    double dData[10];
    int numData = 1;

    if (OPS_GetIntInput(&numData, iData) != 0) {
        opserr << "WARNING invalid tag for uniaxialMaterial Bond_SP01_SI" << endln;
        return 0;
    }

    numData = numInput - 1;
    if (OPS_GetDoubleInput(&numData, dData) != 0) {
        opserr << "WARNING invalid data for uniaxialMaterial Bond_SP01_SI" << endln;
        return 0;
    }

    if (numInput == 7) {
        theMaterial = new Bond_SP01_SI(iData[0], dData[0], dData[1],
                                       dData[2], dData[3], dData[4], dData[5]);
    }
    else {
        theMaterial = new Bond_SP01_SI(iData[0], dData[0], dData[1],
                                       dData[2], dData[3], dData[4], dData[5],
                                       dData[6], dData[7], dData[8], dData[9]);
    }

    if (theMaterial == 0) {
        opserr << "WARNING could not create uniaxialMaterial of type Bond_SP01_SI\n";
        return 0;
    }

    return theMaterial;
}

// Simple constructor
Bond_SP01_SI::Bond_SP01_SI(int tag, double fy_MPa, double sy_mm,
                           double fu_MPa, double su_mm, double Kz, double R)
    : UniaxialMaterial(tag, MAT_TAG_Bond_SP01_SI),
      fy_SI(fy_MPa), sy_SI(sy_mm), fu_SI(fu_MPa), su_SI(su_mm),
      Kz_val(Kz), R_val(R), useDefaultParams(true)
{
    // Convert SI to Imperial
    double fy_ksi = fy_MPa * MPa_to_ksi;
    double sy_inch = sy_mm * mm_to_inch;
    double fu_ksi = fu_MPa * MPa_to_ksi;
    double su_inch = su_mm * mm_to_inch;

    // Create underlying Bond_SP01 material with Imperial units
    theBondMaterial = new Bond_SP01(tag, fy_ksi, sy_inch, fu_ksi,
                                    su_inch, Kz, R);

    if (theBondMaterial == 0) {
        opserr << "Bond_SP01_SI::Bond_SP01_SI - failed to create Bond_SP01\n";
        exit(-1);
    }

    // Debug output - comment out to reduce verbosity
    // opserr << "Bond_SP01_SI created with SI units (MPa, mm):\n";
    // opserr << "  fy = " << fy_MPa << " MPa (" << fy_ksi << " ksi)\n";
    // opserr << "  sy = " << sy_mm << " mm (" << sy_inch << " inch)\n";
    // opserr << "  fu = " << fu_MPa << " MPa (" << fu_ksi << " ksi)\n";
    // opserr << "  su = " << su_mm << " mm (" << su_inch << " inch)\n";
}

// Full constructor
Bond_SP01_SI::Bond_SP01_SI(int tag, double fy_MPa, double sy_mm,
                           double fu_MPa, double su_mm, double Kz, double R,
                           double Cd, double db_mm, double fc_MPa, double la_mm)
    : UniaxialMaterial(tag, MAT_TAG_Bond_SP01_SI),
      fy_SI(fy_MPa), sy_SI(sy_mm), fu_SI(fu_MPa), su_SI(su_mm),
      Kz_val(Kz), R_val(R), Cd_val(Cd), db_SI(db_mm), fc_SI(fc_MPa),
      la_SI(la_mm), useDefaultParams(false)
{
    // Convert SI to Imperial
    double fy_ksi = fy_MPa * MPa_to_ksi;
    double sy_inch = sy_mm * mm_to_inch;
    double fu_ksi = fu_MPa * MPa_to_ksi;
    double su_inch = su_mm * mm_to_inch;
    double db_inch = db_mm * mm_to_inch;
    double fc_ksi = fc_MPa * MPa_to_ksi;
    double la_inch = la_mm * mm_to_inch;

    // Create underlying Bond_SP01 material
    theBondMaterial = new Bond_SP01(tag, fy_ksi, sy_inch, fu_ksi, su_inch,
                                    Kz, R, Cd, db_inch, fc_ksi, la_inch);

    if (theBondMaterial == 0) {
        opserr << "Bond_SP01_SI::Bond_SP01_SI - failed to create Bond_SP01\n";
        exit(-1);
    }
}

Bond_SP01_SI::Bond_SP01_SI()
    : UniaxialMaterial(0, MAT_TAG_Bond_SP01_SI), theBondMaterial(0), useDefaultParams(true)
{
}

Bond_SP01_SI::~Bond_SP01_SI()
{
    if (theBondMaterial != 0)
        delete theBondMaterial;
}

int Bond_SP01_SI::setTrialStrain(double strain, double strainRate)
{
    // Input strain is dimensionless (from fiber section)
    // Bond_SP01 interprets this as slip in inches
    // We interpret strain as slip in mm, then convert to inches

    // Strain (dimensionless) â†’ slip in mm (numerically equal for fiber at position y=1mm)
    double slip_mm = strain;

    // Convert to inches for Bond_SP01
    double slip_inch = slip_mm * mm_to_inch;

    // Set trial state in underlying material
    return theBondMaterial->setTrialStrain(slip_inch, strainRate);
}

double Bond_SP01_SI::getStrain()
{
    // Get slip in inches from Bond_SP01
    double slip_inch = theBondMaterial->getStrain();

    // Convert back to mm (returned as "strain")
    double slip_mm = slip_inch * inch_to_mm;

    return slip_mm;
}

double Bond_SP01_SI::getStress()
{
    // Get stress in ksi from Bond_SP01
    double stress_ksi = theBondMaterial->getStress();

    // Convert to MPa
    double stress_MPa = stress_ksi * ksi_to_MPa;

    return stress_MPa;
}

double Bond_SP01_SI::getTangent()
{
    // Get tangent in ksi/inch from Bond_SP01
    double tangent_ksi_per_inch = theBondMaterial->getTangent();

    // Convert to MPa/mm
    // ksi/inch Ã— (MPa/ksi) / (mm/inch) = ksi/inch Ã— 6.89476 / 25.4
    double tangent_MPa_per_mm = tangent_ksi_per_inch * ksi_to_MPa / inch_to_mm;

    return tangent_MPa_per_mm;
}

double Bond_SP01_SI::getInitialTangent()
{
    double tangent_ksi_per_inch = theBondMaterial->getInitialTangent();
    double tangent_MPa_per_mm = tangent_ksi_per_inch * ksi_to_MPa / inch_to_mm;
    return tangent_MPa_per_mm;
}

int Bond_SP01_SI::commitState()
{
    return theBondMaterial->commitState();
}

int Bond_SP01_SI::revertToLastCommit()
{
    return theBondMaterial->revertToLastCommit();
}

int Bond_SP01_SI::revertToStart()
{
    return theBondMaterial->revertToStart();
}

UniaxialMaterial *Bond_SP01_SI::getCopy()
{
    Bond_SP01_SI *theCopy;

    if (useDefaultParams) {
        theCopy = new Bond_SP01_SI(this->getTag(), fy_SI, sy_SI, fu_SI,
                                   su_SI, Kz_val, R_val);
    }
    else {
        theCopy = new Bond_SP01_SI(this->getTag(), fy_SI, sy_SI, fu_SI,
                                   su_SI, Kz_val, R_val, Cd_val, db_SI,
                                   fc_SI, la_SI);
    }

    return theCopy;
}

void Bond_SP01_SI::Print(OPS_Stream &s, int flag)
{
    s << "Bond_SP01_SI tag: " << this->getTag() << endln;
    s << "  SI units - fy: " << fy_SI << " MPa, sy: " << sy_SI << " mm\n";
    s << "  SI units - fu: " << fu_SI << " MPa, su: " << su_SI << " mm\n";
    s << "  Underlying Bond_SP01 material:\n";
    theBondMaterial->Print(s, flag);
}

int Bond_SP01_SI::sendSelf(int commitTag, Channel &theChannel)
{
    int res = 0;
    static Vector data(11);

    data(0) = this->getTag();
    data(1) = fy_SI;
    data(2) = sy_SI;
    data(3) = fu_SI;
    data(4) = su_SI;
    data(5) = Kz_val;
    data(6) = R_val;
    data(7) = useDefaultParams ? 1.0 : 0.0;
    data(8) = Cd_val;
    data(9) = db_SI;
    data(10) = fc_SI;

    res = theChannel.sendVector(this->getDbTag(), commitTag, data);
    if (res < 0) {
        opserr << "Bond_SP01_SI::sendSelf() - failed to send data\n";
        return res;
    }

    // Send underlying material
    res = theBondMaterial->sendSelf(commitTag, theChannel);
    if (res < 0) {
        opserr << "Bond_SP01_SI::sendSelf() - failed to send underlying material\n";
    }

    return res;
}

int Bond_SP01_SI::recvSelf(int commitTag, Channel &theChannel,
                           FEM_ObjectBroker &theBroker)
{
    int res = 0;
    static Vector data(11);

    res = theChannel.recvVector(this->getDbTag(), commitTag, data);
    if (res < 0) {
        opserr << "Bond_SP01_SI::recvSelf() - failed to receive data\n";
        return res;
    }

    this->setTag((int)data(0));
    fy_SI = data(1);
    sy_SI = data(2);
    fu_SI = data(3);
    su_SI = data(4);
    Kz_val = data(5);
    R_val = data(6);
    useDefaultParams = (data(7) == 1.0);
    Cd_val = data(8);
    db_SI = data(9);
    fc_SI = data(10);

    // Recreate underlying material
    if (theBondMaterial != 0)
        delete theBondMaterial;

    double fy_ksi = fy_SI * MPa_to_ksi;
    double sy_inch = sy_SI * mm_to_inch;
    double fu_ksi = fu_SI * MPa_to_ksi;
    double su_inch = su_SI * mm_to_inch;

    if (useDefaultParams) {
        theBondMaterial = new Bond_SP01(this->getTag(), fy_ksi, sy_inch,
                                        fu_ksi, su_inch, Kz_val, R_val);
    }
    else {
        double db_inch = db_SI * mm_to_inch;
        double fc_ksi = fc_SI * MPa_to_ksi;
        theBondMaterial = new Bond_SP01(this->getTag(), fy_ksi, sy_inch,
                                        fu_ksi, su_inch, Kz_val, R_val,
                                        Cd_val, db_inch, fc_ksi, 0.0);
    }

    if (theBondMaterial == 0) {
        opserr << "Bond_SP01_SI::recvSelf() - failed to recreate material\n";
        return -1;
    }

    // Receive underlying material state
    res = theBondMaterial->recvSelf(commitTag, theChannel, theBroker);
    if (res < 0) {
        opserr << "Bond_SP01_SI::recvSelf() - failed to receive underlying material\n";
    }

    return res;
}

