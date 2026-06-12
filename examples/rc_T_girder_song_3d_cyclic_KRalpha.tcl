puts "================================================"
puts "GPU System Hardware Verification"
puts "================================================"


puts "Checking GPU hardware availability..."
if {[catch {gpuCheck} gpuResult]} {
    puts "GPU hardware verification FAILED: $gpuResult"
    puts "No GPU detected or CUDA driver issues"
    puts "Program terminated - hardware prerequisite not met"
    exit -1
} else {
    puts "GPU hardware verified and enabled"
    puts "CUDA capability confirmed"
}

puts "Setting unified concrete damage-plasticity parameters (energy-based model)..."
set s_c 0.8
set s_t 0.2
set s_friction_pos 0.4
set s_friction_neg 0.8
set s_u_pl_pos 0.4
set s_u_pl_neg 0.8
set p_decay 0.6

if {[catch {gpuSetDamageParams $s_c $s_t $s_friction_pos $s_friction_neg $s_u_pl_pos $s_u_pl_neg $p_decay} paramResult]} {
    puts "ERROR: Failed to set damage parameters: $paramResult"
    exit -1
} else {
    puts "Energy-based damage-plasticity parameters configured"
    puts "- s_c=$s_c, s_t=$s_t"
    puts "- s_friction_pos=$s_friction_pos, s_friction_neg=$s_friction_neg"
    puts "- s_u_pl_pos=$s_u_pl_pos, s_u_pl_neg=$s_u_pl_neg"
    puts "- p_decay=$p_decay"
}


puts "Loading GPU-required damage heterogeneity data (3D T-girder fiber-bundle params)..."
if {[catch {gpuLoadDamageData 1 "./utils/fiber_params_3d_T_girder_core.txt"} loadResult]} {
    puts "GPU damage data loading failed for parameter set 1: $loadResult"
    exit -1
} else {
    puts "Parameter set 1 loaded (Core concrete, Ec0=29000 MPa)"
}

if {[catch {gpuLoadDamageData 2 "./utils/fiber_params_3d_T_girder_cover.txt"} loadResult]} {
    puts "GPU damage data loading failed for parameter set 2: $loadResult"
    exit -1
} else {
    puts "Parameter set 2 loaded (Cover concrete, Ec0=23530 MPa)"
}


puts "================================================"
puts "Starting OpenSees Analysis with GPU Acceleration"
puts "================================================"

# Standard OpenSees model definition
wipe;
model BasicBuilder -ndm 3 -ndf 6;

#===============Parameters and Nodes============
node 1 0 0 -800
node 2 1000 0 -800
node 3 2000 0 -800
node 4 3000 0 -800
node 5 3900 0 -800
node 6 4600 0 -800
node 7 5800 0 -800
node 8 7000 0 -800
node 9 8100 0 -800
node 10 9200 0 -800

node 201 0 0 800
node 202 1000 0 800
node 203 2000 0 800
node 204 3000 0 800
node 205 3900 0 800
node 206 4600 0 800
node 207 5800 0 800
node 208 7000 0 800
node 209 8100 0 800
node 210 9200 0 800

node 301 0 0 -2400
node 302 1000 0 -2400
node 303 2000 0 -2400
node 304 3000 0 -2400
node 305 3900 0 -2400
node 306 4600 0 -2400
node 307 5800 0 -2400
node 308 7000 0 -2400
node 309 8100 0 -2400
node 310 9200 0 -2400

node 401 0 0 2400
node 402 1000 0 2400
node 403 2000 0 2400
node 404 3000 0 2400
node 405 3900 0 2400
node 406 4600 0 2400
node 407 5800 0 2400
node 408 7000 0 2400
node 409 8100 0 2400
node 410 9200 0 2400


#============= Boundary=============
fix 1 0 1 0 0 0 0
fix 10 1 1 1 0 0 0
fix 201 0 1 0 0 0 0
fix 210 1 1 1 0 0 0
fix 301 0 1 0 0 0 0
fix 310 1 1 1 0 0 0
fix 401 0 1 0 0 0 0
fix 410 1 1 1 0 0 0

# Define support springs at the 4 left supports (x=0), referencing the 2D model.
# Note: OpenSees units N-mm
#   - Lateral (global Z, dir 3): centroidal translational spring (unchanged).
#   - Longitudinal (global X, dir 1): BOTTOM spring placed d_bottom below the centroid,
#     connected to the support node by a rigid arm. The bottom node then follows
#     u_x = ux + d_bottom*theta_z, so this single spring supplies BOTH horizontal
#     restraint AND rotational (vertical-bending) restraint of the support -- the
#     bending spring + bending-axial coupling (2x2 stiffness K*[[1,d],[d,d^2]]).
#     This restores support rotational stiffness and stiffens loaded girders G1/G2.
# --- Longitudinal X spring (dir-1) = bottom spring via RIGID ARM (synced from
#     calibrated monotonic). FRICTION-SLIP: elastic to Fy then slides at constant Fy
#     (flat plateau); pinchX=0.8/pinchY=0.1 -> on unload returns ~0 force (friction
#     does NOT pull back) -> preserves cyclic residual. ---
set K_xspr  [expr 200*1.0e3]        ;# k = 200 kN/mm (calibrated: softened 300->200, less support rotational restraint)
set Fy_xspr [expr 800*1.0e3]        ;# Fy*d post-yield end restraint (capacity / mid-range)
set e1f [expr $Fy_xspr/$K_xspr]     ;# yield slip deformation
uniaxialMaterial Hysteretic 1001 \
    $Fy_xspr $e1f  $Fy_xspr 50.0  $Fy_xspr 100.0 \
    [expr -$Fy_xspr] [expr -$e1f] [expr -$Fy_xspr] -50.0 [expr -$Fy_xspr] -100.0 \
    0.8 0.1 0.0 0.0 0.0
# --- Lateral Z spring (dir-3) = friction-slip restraint (mat 1002) ---
set K_spring [expr 150*1.0e3]
set F_slip   [expr 320*1.0e3]
set e1s [expr $F_slip/$K_spring]
set Kp  [expr 0.20*$K_spring]
set e2s [expr $e1s + 0.5*$F_slip/$Kp]
set e3s [expr $e1s + $F_slip/$Kp]
set F2s [expr 0.5*$F_slip]
uniaxialMaterial Hysteretic 1002 \
    $F_slip $e1s $F2s $e2s 0.0 $e3s \
    [expr -$F_slip] [expr -$e1s] [expr -$F2s] [expr -$e2s] 0.0 [expr -$e3s] \
    0.80 0.10 0.0 0.0 0.0
# BOTTOM spring via rigid arm: spring sees u = ux + d_bottom*theta_z -> arch + support
# rotational restraint. d=300 (rotational restraint k*d^2 elastic / Fy*d yielded).
set d_bottom 300.0
geomTransf Linear 99 1 0 0          ;# transf for vertical rigid arm (axis Y, vecxz=global X)
set i 0
foreach {ln zc} {1 -800  201 800  301 -2400  401 2400} {
    set zA [expr 6000+$i]; node $zA 0 0 $zc; fix $zA 1 1 1 1 1 1
    element zeroLength [expr 6300+$i] $ln $zA -mat 1002 -dir 3   ;# lateral Z
    set bF [expr 6100+$i]; set bA [expr 6200+$i]
    node $bF 0 [expr -$d_bottom] $zc
    node $bA 0 [expr -$d_bottom] $zc
    fix  $bA 1 1 1 1 1 1
    element elasticBeamColumn [expr 6400+$i] $ln $bF 1.0e6 3.0e7 1.2e7 1.0e11 1.0e11 1.0e11 99  ;# rigid arm
    element zeroLength [expr 6500+$i] $bA $bF -mat 1001 -dir 1   ;# bottom X spring (friction-slip)
    incr i
}
puts "Support: X bottom-spring via rigid arm (d=$d_bottom, friction-slip k=300 Fy=800) + Z lateral"

#======== section ===============
# ---------------material-----------
# Define concrete materials for OpenSees (GPU uses custom damage-plasticity model)
puts "Creating GPU damage-plasticity concrete materials..."
puts "- Each cell contains 1000 CMUs with heterogeneous damage states"
puts "- Core concrete: E0 = 29.0 MPa per CMU (total Ec = 29000 MPa) \[3D mat\]"
puts "- Cover concrete: E0 = 23.53 MPa per CMU (total Ec = 23530 MPa) \[3D mat\]"
uniaxialMaterial Concrete_gpu 11 29.0 1
uniaxialMaterial Concrete_gpu 12 23.53 2

# GPU-accelerated concrete with unified damage-plasticity parameters
# All concrete materials share same damage parameters, differ only in E

#steel (these will be computed on CPU)
uniaxialMaterial Steel02 101 254.8 200000.00 0.0065 17.50 0.95 0.15 0.10 0.30 0.10 0.30
uniaxialMaterial MinMax 201 101 -min -0.5000 -max 0.5000

#---------- section --------
# GPU-accelerated fiber section (concrete fibers processed on GPU, steel on CPU)
set GJ 1.8e14
section Fiber 1  -GJ $GJ {
    puts "Creating hybrid section with damage-plasticity concrete..."

    patch quad 12 12 20   30   800    30  175   290 175   290  800
    patch quad 12 12 20   30   -175     30  -800    290 -800    290  -175
    patch quad 12 35 2    -600 175   -600 155   290 155   290  175
    patch quad 12 35 2    -600  -155   -600  -175   290  -175   290  -155
    patch quad 12 6  10    170 155    170  -155   290  -155   290  155
    patch quad 12 4  10   -600 155   -600  -155  -580  -155  -580  155
    patch quad 11 30 10   -580 155   -580  -155   170  -155   170  155

    fiber   130   0      132.7 201
    fiber   130   -130    132.7 201
    fiber   130   -240    132.7 201
    fiber   130   -350    132.7 201
    fiber   130   -460    132.7 201
    fiber   130   -570    132.7 201
    fiber   130   130   132.7 201
    fiber   130   240   132.7 201
    fiber   130   350   132.7 201
    fiber   130   460   132.7 201
    fiber   130   570   132.7 201

    fiber   -490   -60       804.2 201
    fiber   -490   60      804.2 201
    fiber   -490   -130      804.2 201
    fiber   -490   130     804.2 201
    fiber   -550   -60       804.2 201
    fiber   -550   60      804.2 201
    fiber   -550   -130      804.2 201
    fiber   -550   130     804.2 201
}

#========Elements===============
set IDTransf 1;
geomTransf PDelta $IDTransf  0 1 0;     ;# longitudinal girders: P-Delta (geometric stiffness)
set IDTransfT 2;
geomTransf Linear $IDTransfT 0 1 0;     ;# transverse slab/diaphragm: Linear (no P-Delta, small axial)
set ColSec 1;
set np 4;

# Elements using GPU-accelerated fiber sections
element dispBeamColumn 1 1 2 $np $ColSec $IDTransf;
element dispBeamColumn 2 2 3 $np $ColSec $IDTransf;
element dispBeamColumn 3 3 4 $np $ColSec $IDTransf;
element dispBeamColumn 4 4 5 $np $ColSec $IDTransf;
element dispBeamColumn 5 5 6 $np $ColSec $IDTransf;
element dispBeamColumn 6 6 7 $np $ColSec $IDTransf;
element dispBeamColumn 7 7 8 $np $ColSec $IDTransf;
element dispBeamColumn 8 8 9 $np $ColSec $IDTransf;
element dispBeamColumn 9 9 10 $np $ColSec $IDTransf;

element dispBeamColumn 201 201 202 $np $ColSec $IDTransf;
element dispBeamColumn 202 202 203 $np $ColSec $IDTransf;
element dispBeamColumn 203 203 204 $np $ColSec $IDTransf;
element dispBeamColumn 204 204 205 $np $ColSec $IDTransf;
element dispBeamColumn 205 205 206 $np $ColSec $IDTransf;
element dispBeamColumn 206 206 207 $np $ColSec $IDTransf;
element dispBeamColumn 207 207 208 $np $ColSec $IDTransf;
element dispBeamColumn 208 208 209 $np $ColSec $IDTransf;
element dispBeamColumn 209 209 210 $np $ColSec $IDTransf;

element dispBeamColumn 301 301 302 $np $ColSec $IDTransf;
element dispBeamColumn 302 302 303 $np $ColSec $IDTransf;
element dispBeamColumn 303 303 304 $np $ColSec $IDTransf;
element dispBeamColumn 304 304 305 $np $ColSec $IDTransf;
element dispBeamColumn 305 305 306 $np $ColSec $IDTransf;
element dispBeamColumn 306 306 307 $np $ColSec $IDTransf;
element dispBeamColumn 307 307 308 $np $ColSec $IDTransf;
element dispBeamColumn 308 308 309 $np $ColSec $IDTransf;
element dispBeamColumn 309 309 310 $np $ColSec $IDTransf;

element dispBeamColumn 401 401 402 $np $ColSec $IDTransf;
element dispBeamColumn 402 402 403 $np $ColSec $IDTransf;
element dispBeamColumn 403 403 404 $np $ColSec $IDTransf;
element dispBeamColumn 404 404 405 $np $ColSec $IDTransf;
element dispBeamColumn 405 405 406 $np $ColSec $IDTransf;
element dispBeamColumn 406 406 407 $np $ColSec $IDTransf;
element dispBeamColumn 407 407 408 $np $ColSec $IDTransf;
element dispBeamColumn 408 408 409 $np $ColSec $IDTransf;
element dispBeamColumn 409 409 410 $np $ColSec $IDTransf;
puts "GPU-accelerated elements defined"

# Step 4: GPU sections are now ready for analysis
puts "================================================"
puts "GPU Sections Ready for Analysis"
puts "================================================"
puts "GPU materials and sections have been created and registered successfully"
puts "System is ready for high-performance concrete computation"

set E 23530;
set G [expr $E/2/1.2];

set A_rec 260000;     #rec-section
set J_rec 4.89e9;
set Iy_rec 21.7e9;
set Iz_rec 1.46e9;

set A_T 380000;     #T-section
set J_T 8.16e9;
set Iy_T 22.2e9;
set Iz_T 15.8e9;

# ======== TRANSVERSE CONNECTIONS (gap1/gap2/gap3) â€” REAL geometry, Song et al. 2002 ========
# All transverse members = nonlinear dispBeamColumn + section Aggregator.
#   Deck SLAB strip: 100mm thick x 1000mm tributary; Phi10@180 top+bot.
#       My_theory = 8 kNm -> USE HALF (4 kNm): transverse slab cracks when longitudinal is also damaged.
#       Vy = 62 kN (concrete, no stirrups).  Cracked Iy = 0.35*gross.
#   DIAPHRAGM (260x300): 8-D12 + D10@250 stirrups (stations s=1,6,10).
#       My = 29 kNm, Vy = 99 kN (Vc+Vs).  Cracked Iy = 0.5*gross.
# geomTransf 1 (vecXZ=global Y): for Z-spanning members local-z=global Y(vertical),
#   so section "My" = vertical bending, "Vz" = vertical shear.
set Et 23530.0
set Gt [expr $Et/2.4]
set diaph_stations {1 6 10}
set xstn {0 0 1000 2000 3000 3900 4600 5800 7000 8100 9200}

# SLAB = 2D-plate distribution element. It carries vertical bending (My, transfers
# load on differential girder deflection) + vertical shear (Vz) + lateral spacing (P)
# + TORSION/TWIST (T, FULL): slab twist is a genuine transverse load-distribution
# mechanism (validated -> fixed G3: 9->13.65mm vs exp 14.0). Only the IN-PLANE MEMBRANE
# (in-plane bending Mz=Iz, in-plane shear Vy=Avy) is made negligible (fsl~0), because
# THAT is what would lock the girders longitudinally -> spurious girder axial. Twist (T)
# reacts as a moment about Z, not an X-force, so it distributes load WITHOUT girder axial.
set fsl  0.01
# DIAPHRAGM = real transverse beam: keeps its in-plane/torsion (provides legitimate
# coupling). Left unchanged in this step to isolate the slab effect.
set fip  0.15
# CALIBRATED (from monotonic vs Fig.7): 2D-plate correction applied to SLAB strips only
# (tIy,tJ). DIAPHRAGM kept at f_2D=1 (dIy,dJ) to avoid over-coupling far girder G4.
set f_2D 2.0

# --- SLAB strip geometry (REAL 260mm thick x 1000mm tributary) : VERTICAL-ONLY ---
# Real slab depth 260 (was kludged 100 + fs=6 boost). Effective flange width = 1600 (=spacing,
# ACI/AASHTO/EC2 all governed by spacing) is already in the girder T -> no girder change.
# Hambly grillage: vertical bending I=b*h^3/12, torsion C=2I. fs/fc REMOVED.
set tA   [expr 1000.0*260.0]              ;# 2.6e5 mm^2 (P, lateral spacing - KEEP)
set tIy  [expr 1.46467e9*$f_2D]           ;# vertical bending My = 1000*260^3/12 * f_2D (2D-plate corr)
set tIz  [expr $fsl*260.0*pow(1000.0,3)/12.0]  ;# in-plane Mz -> ~0 (no longitudinal lock)
set tJ   [expr 2.92933e9*$f_2D]           ;# Hambly slab torsion C=2*Iy * f_2D (twist distributes load)
                                         ;#   via adjacent-girder theta_z difference -> moment about Z, NOT
                                         ;#   girder X-axial. Membrane (tIz/tAvy) still ~0 -> no longitudinal lock.
set tAvy [expr $fsl*5.0/6.0*$tA]          ;# in-plane shear Vy -> ~0 (no girder axial)
set tAvz [expr 5.0/6.0*$tA]               ;# vertical shear Vz - KEEP (distribution)
# --- DIAPHRAGM geometry: COMPOSITE T (REAL slab flange 1000x260 + web 260x300), parallel-axis ---
# Slab atop diaphragm web -> composite T. With real 260 slab: A=3.38e5, centroid 194.6mm from top,
# total depth 560mm, Iy_gross=6.754e9 (was 2.42e9 with 100 slab).
set dA   3.380e5                          ;# composite area (flange 2.6e5 + web 7.8e4)
set dIy  6.754e9                          ;# GROSS composite vert. bending (real 260 slab, parallel axis)
set dIz  [expr $fip*2.21e10]              ;# in-plane, cracked (gross ~2.21e10 x fip)
set dJ   1.5e9                            ;# composite torsion (approx, kept)
set dAvy [expr 5.0/6.0*$dA]               ;# horizontal shear
set dAvz [expr 5.0/6.0*260.0*300.0]       ;# VERTICAL shear = web only (6.5e4)
set cd   336.0                            ;# composite centroid-to-bottom-fiber (for Mcr ref)

# --- Capacities (theoretical, REAL 260 slab) ---
# slab: D13@200 two layers at 120/180 from top -> My_sag~29.7 / My_hog~23.0 -> symmetric ~26 kNm.
set My_slab  50.0e6    ;# N*mm = 50 kN*m  (calibrated: 1D-strip underestimates 2D slab yield-line cap; prevents gap2 yield-capping G3)
set Vy_slab  148.0e3   ;# N = 0.17*sqrt(fc)*1000*180 (concrete shear, no stirrups)
# diaphragm: steel not given in paper -> scaled from original by composite-depth ratio (~1.47).
set My_diaph 61.0e6    ;# N*mm = 61 kN*m (was 41.6; scaled by deeper composite lever)
set Vy_diaph 200.0e3   ;# N (was 136.3; scaled by composite depth d)

# --- Helper: build one transverse section (P,T,Mz,Vy elastic + trilinear My + softening Vz) ---
# My trilinear: uncracked EIunc up to Mcr(=0.6My) -> cracked EIcr up to My -> degrade to 0.8My.
proc makeTransSec {secTag mb A Iz J Avy Avz EIunc EIcr My Vy GAvz} {
    global Et Gt
    uniaxialMaterial Elastic [expr $mb+0] [expr $Et*$A]
    uniaxialMaterial Elastic [expr $mb+1] [expr $Gt*$J]
    uniaxialMaterial Elastic [expr $mb+2] [expr $Et*$Iz]
    uniaxialMaterial Elastic [expr $mb+3] [expr $Gt*$Avy]
    set Mcr [expr 0.6*$My]
    set k1  [expr $Mcr/$EIunc]
    set k2  [expr $k1 + ($My-$Mcr)/$EIcr]
    set M3  [expr 0.8*$My]
    uniaxialMaterial Hysteretic [expr $mb+4] \
        $Mcr $k1 $My $k2 $M3 1.0e-4 \
        [expr -$Mcr] [expr -$k1] [expr -$My] [expr -$k2] [expr -$M3] -1.0e-4 \
        0.5 0.5 0.0 0.0 0.0
    set g1 [expr $Vy/$GAvz]
    uniaxialMaterial Hysteretic [expr $mb+5] \
        $Vy $g1 [expr 1.1*$Vy] [expr 3.0*$g1] 0.0 5.0e-3 \
        [expr -$Vy] [expr -$g1] [expr -1.1*$Vy] [expr -3.0*$g1] 0.0 -5.0e-3 \
        0.5 0.5 0.0 0.0 0.0
    section Aggregator $secTag [expr $mb+0] P [expr $mb+1] T [expr $mb+2] Mz [expr $mb+3] Vy [expr $mb+4] My [expr $mb+5] Vz
}

set EIgd  [expr $Et*$dIy];   set EIgs  [expr $Et*$tIy]
set GAvzd [expr $Gt*$dAvz];  set GAvzs [expr $Gt*$tAvz]

# --- ALL 3 gaps use the SAME real-260 properties (no fs/fc, no gap1 vs gap2/3) ---
#   401 = diaphragm section (stations 1,6,10) ; 402 = slab section (other stations)
makeTransSec 401 4100 $dA $dIz $dJ $dAvy $dAvz $EIgd [expr 0.5*$EIgd]  $My_diaph $Vy_diaph $GAvzd ;# diaphragm (real 260)
makeTransSec 402 4120 $tA $tIz $tJ $tAvy $tAvz $EIgs [expr 0.35*$EIgs] $My_slab  $Vy_slab  $GAvzs ;# slab (real 260)

# --- Build all 3 gaps at each of 10 stations (z-order: G4 -2400, G3 -800, G2 800, G1 2400) ---
for {set s 1} {$s <= 10} {incr s} {
    set base [expr 500 + 3*($s-1)]
    if {[lsearch $diaph_stations $s] >= 0} { set sgap 401 } else { set sgap 402 }
    element dispBeamColumn [expr $base+1] [expr 300+$s] $s            3 $sgap $IDTransfT  ;# gap1 G4-G3
    element dispBeamColumn [expr $base+2] $s            [expr 200+$s] 3 $sgap $IDTransfT  ;# gap2 G3-G2
    element dispBeamColumn [expr $base+3] [expr 200+$s] [expr 400+$s] 3 $sgap $IDTransfT  ;# gap3 G2-G1
}


#========Loads (KR-alpha explicit dynamic) ===============
# Four EQUAL jacks (force pattern) scaled by a Path time series = the cyclic force protocol.
# Per-jack reference load = -1000 N (=1 kN); time-series value = per-jack force in kN.
# Cyclic force peaks from exp G1 loops: 480/700/880/1010 kN, unload to ~30 kN between.
set tau 2.0    ;# pseudo-time per ramp segment (s). MUST be >> T1 for quasi-static; raised 1->2 to match monotonic loading rate.
set proto_v {0  480  50  700  50  880  50  1000}  ;# FINAL: peaks 480/700/880/1000 kN/jack, unload to 50 kN between cycles
set proto_t {}
set k 0
foreach v $proto_v { lappend proto_t [expr $k*$tau]; incr k }
timeSeries Path 1 -time $proto_t -values $proto_v
pattern Plain 101 1 {
    load 205 0 -1000.0 0 0 0 0;
    load 209 0 -1000.0 0 0 0 0;
    load 405 0 -1000.0 0 0 0 0;
    load 409 0 -1000.0 0 0 0 0;
}
puts "Force-controlled cyclic protocol (per-jack kN): $proto_v"

# ---- Lumped mass on ALL free DOFs (KR-alpha needs a non-singular mass matrix) ----
# Quasi-static: mass only sets the time scale; keep loading slow vs the 1st period.
set mTrans 1.0     ;# translational lumped mass per node (N*s^2/mm)
set mRot   1.0     ;# small rotational mass (avoids zero-mass rotational DOFs)
foreach nd [getNodeTags] { mass $nd $mTrans $mTrans $mTrans $mRot $mRot $mRot }
puts "Lumped mass on [llength [getNodeTags]] nodes"

file mkdir results
recorder Node -file results/3D_Girder_KRa_U_6.txt   -node 6   -dof 1 2 3 disp;
recorder Node -file results/3D_Girder_KRa_U_206.txt -node 206 -dof 1 2 3 disp;
recorder Node -file results/3D_Girder_KRa_U_306.txt -node 306 -dof 1 2 3 disp;
recorder Node -file results/3D_Girder_KRa_U_406.txt -node 406 -dof 1 2 3 disp;
# --- diagnostic recorders disabled (not needed for plotting) ---
#recorder Element -file results/G4_gap1_KRa.txt -ele 501 504 507 510 513 516 519 522 525 528 force
#recorder Element -file results/G1_sec_MK_KRa.txt   -ele 405 section 1 force deformation
#recorder Element -file results/G1_steel_bot_KRa.txt -ele 405 section 1 fiber -550.0 -60.0 stressStrain
set fileAppliedLoads [open "results/Applied_Loads_History_KRa.txt" w]

# ---- 1st period (to verify quasi-static) + light mass-proportional Rayleigh damping ----
set omega1 0.0
if {[catch {set ev [eigen -fullGenLapack 1]} emsg]} {
    puts "eigen failed ($emsg); proceeding without Rayleigh, check quasi-static manually"
} else {
    set omega1 [expr sqrt([lindex $ev 0])]
    set T1 [expr 2.0*acos(-1)/$omega1]
    puts [format "First period T1 = %.4f s  (segment tau=%.2f s -> %.0f x T1)" $T1 $tau [expr $tau/$T1]]
    rayleigh [expr 2.0*0.05*$omega1] 0.0 0.0 0.0
}

# ---- KR-alpha explicit dynamic analysis (no iteration -> no convergence failure) ----
constraints Plain;
numberer Plain;
system FullGeneral;
test EnergyIncr 1.0e-4 10 0;
integrator KRAlphaExplicit 0.5;   ;# rho_inf: 0.8->0.5 (more numerical damping to suppress F-u oscillation; lower further toward 0 if needed)
algorithm Linear;
analysis Transient;

set Ttot [lindex $proto_t end]
set dt   [expr $tau/100.0]
set nsteps [expr int($Ttot/$dt + 0.5)]
puts "KR-alpha transient: Ttot=$Ttot s, dt=$dt s, nsteps=$nsteps"

# per-jack force (kN) from the protocol at time t, for the load-history file
proc protoForce {t} {
    global proto_t proto_v
    set n [llength $proto_t]
    if {$t <= [lindex $proto_t 0]} { return [lindex $proto_v 0] }
    for {set i 1} {$i < $n} {incr i} {
        set t1 [lindex $proto_t $i]
        if {$t <= $t1} {
            set t0 [lindex $proto_t [expr $i-1]]
            set v0 [lindex $proto_v [expr $i-1]]; set v1 [lindex $proto_v $i]
            return [expr $v0 + ($v1-$v0)*($t-$t0)/($t1-$t0)]
        }
    }
    return [lindex $proto_v end]
}

set gStep 0
for {set i 1} {$i <= $nsteps} {incr i} {
    set ok [analyze 1 $dt]
    incr gStep
    if {$ok != 0} {
        puts "*** KR-alpha analyze FAILED at step $i (t=[getTime]) -- explicit should not fail; check mass/dt/system ***"
        break
    }
    set t [getTime]
    set Fj [protoForce $t]
    set Fn [expr -$Fj*1000.0]
    puts $fileAppliedLoads "$gStep  [format %.6f $Fj]  [format %.3f $Fn]  [format %.3f $Fn]  [format %.3f $Fn]  [format %.3f $Fn]"
    if {$i % 20 == 0 || $i == 1} {
        puts "Step $i/$nsteps | t=[format %.3f $t] | F=[format %7.1f $Fj] kN/jack | u406=[format %8.3f [nodeDisp 406 2]] mm"
        flush stdout
    }
    flush $fileAppliedLoads
}
close $fileAppliedLoads
puts "\n================================================"
puts "KR-alpha CYCLIC ANALYSIS DONE (steps=$gStep)"
puts "================================================"


