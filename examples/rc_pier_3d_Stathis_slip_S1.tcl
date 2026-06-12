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


puts "Loading GPU-required damage heterogeneity data..."
if {[catch {gpuLoadDamageData 1 "./utils/random_strain_3_S1_1.txt"} loadResult]} {
    puts "GPU damage data loading failed for parameter set 1: $loadResult"
    exit -1
} else {
    puts "Parameter set 1 loaded (inner-Core concrete)"
}

if {[catch {gpuLoadDamageData 2 "./utils/random_strain_3_S1_2.txt"} loadResult]} {
    puts "GPU damage data loading failed for parameter set 2: $loadResult"
    exit -1
} else {
    puts "Parameter set 2 loaded (Core concrete)"
}

if {[catch {gpuLoadDamageData 3 "./utils/random_strain_3_S1_3.txt"} loadResult]} {
    puts "GPU damage data loading failed for parameter set 3: $loadResult"
    exit -1
} else {
    puts "Parameter set 3 loaded (Cover concrete)"
}

puts "All damage heterogeneity data loaded (3 parameter sets, 1000 CMUs each)"





puts "================================================"
puts "Starting OpenSees Analysis with GPU Acceleration"
puts "================================================"

# Standard OpenSees model definition
wipe;
model BasicBuilder -ndm 3 -ndf 6;

#===============Parameters and Nodes============
node 1 0    0  0
node 2 200  0  0
node 3 500  0  0
node 4 900  0  0
node 5 1490 0  0
node 6 0    0  0
#============= Boundary=============
fix 6 1 1 1 1 1 1

#======== section ===============
# ---------------material-----------
# Define concrete materials for OpenSees (GPU uses custom damage-plasticity model)
puts "Creating GPU damage-plasticity concrete materials..."
puts "- Each cell contains 1000 CMUs with heterogeneous damage states"
puts "- inner-Core concrete: E0 = 34.5 MPa per CMU (total Ec = 34500 MPa) \[parameter set 1\]"
puts "- Core concrete: E0 = 32.8 MPa per CMU (total Ec = 32800 MPa) \[parameter set 2\]"
puts "- Cover concrete: E0 = 29.2 MPa per CMU (total Ec = 29200 MPa) \[parameter set 3\]"
uniaxialMaterial Concrete_gpu 11 34.5 1
uniaxialMaterial Concrete_gpu 12 32.8 2
uniaxialMaterial Concrete_gpu 13 29.2 3

# GPU-accelerated concrete with unified damage-plasticity parameters
# All concrete materials share same damage parameters, differ only in E

#steel (these will be computed on CPU)
puts "upload steel"
uniaxialMaterial Steel02 101 460.00 202000.00 0.012 20 0.9 0.08 0.039 1 0.029 1
uniaxialMaterial MinMax 201 101 -min -0.13000 -max 0.13000

set hbar 102

#---------- section --------
# GPU-accelerated fiber section (concrete fibers processed on GPU, steel on CPU)
set GJ 7.78e12
section Fiber 1 -GJ $GJ {
    puts "Creating hybrid section with damage-plasticity concrete..."

    # ==============================
    # Geometry parameters
    # ==============================
    set halfD 125.0      ;# outer half-width
    set coreHalf 114.0   ;# core square Â±100
    set a 114.0          ;# diamond vertex distance from center Â±100

    # ==============================
    # (1) Innermost core concrete (diamond region, mat 11)
    # ==============================
    patch quadr 11 20 20   0 -$a   $a 0   0 $a   -$a 0

    # ==============================
    # (2) Core concrete (four triangular regions, mat 12)
    # ==============================
    # bottom-left
    patch quadr 12 10 10   -$coreHalf -$coreHalf   0 -$a   -$a 0   -$coreHalf 0
    # bottom-right
    patch quadr 12 10 10    0 -$a   $coreHalf -$coreHalf   $coreHalf 0   $a 0
    # top-right
    patch quadr 12 10 10   $a 0   $coreHalf 0   $coreHalf $coreHalf   0 $a
    # top-left
    patch quadr 12 10 10  -$coreHalf 0   -$a 0   0 $a   -$coreHalf $coreHalf

    # ==============================
    # (3) Edge concrete (outer square frame, mat 13)
    # ==============================

      # Cover: top edge (50x5 fibers, 250/5=50, 40/5=8)
      patch quad 13 50 5  -125 $a  125 $a  125 125  -125 125

      # Cover: bottom edge (50x5 fibers)
      patch quad 13 50 5  -125 -125  125 -125  125 -$a  -125 -$a

      # Cover: left edge (5x40 fibers)
      patch quad 13 5 40  -125 -$a  -$a -$a  -$a $a  -125 $a

      # Cover: right edge (5x40 fibers)
      patch quad 13 5 40  $a -$a  125 -$a  125 $a  $a $a


    # ==============================
    # (4) Reinforcement layer (mat 201)
    # ==============================
      # 8 rebars
      fiber  -$hbar   $hbar  200  201
      fiber      0    $hbar  200  201
      fiber   $hbar   $hbar  200  201
      fiber  -$hbar       0  200  201
      fiber   $hbar       0  200  201
      fiber  -$hbar  -$hbar  200  201
      fiber    0     -$hbar  200  201
      fiber   $hbar  -$hbar  200  201
}
puts "section define"

# ================== Zero-length section materials ==================
# --- Concrete (Concrete01) - SI units

set epsc0 -0.015
set epsU  -0.2

set fpc501   -46.4     ;# MPa  (core, ~1.6*fc0=29.0, confined; cf. S9 1.6x)
set fpcu501  [expr 0.8*$fpc501]
uniaxialMaterial Concrete01 501 $fpc501 $epsc0 $fpcu501 $epsU

set fpc502   -40.6     ;# MPa  (middle, ~1.4*fc0=29.0, confined; cf. S9 1.4x)
set fpcu502  [expr 0.8*$fpc502]
uniaxialMaterial Concrete01 502 $fpc502 $epsc0 $fpcu502 $epsU

set fpc503   -29.0     ;# MPa  (cover, unconfined = fc0 of S1)
set fpcu503  [expr 0.8*$fpc503]
uniaxialMaterial Concrete01 503 $fpc503 $epsc0 $fpcu503 $epsU

# Note: the original OpenSees command Bond_SP01 takes its parameters in
# imperial units (ksi, in.). Bond_SP01_SI is developed on top of Bond_SP01
# so that the same strain-penetration model can be used directly with SI
# units (MPa, mm), avoiding manual unit conversion in the input.
# --- Reinforcement (Bond_SP01_SI stress-slip) - SI units: MPa, mm
set fy 460.0               ;# MPa, yield strength
set sy 0.5                ;# mm, yield slip
set fu 680               ;# MPa, ultimate strength
set su 30                 ;# mm, ultimate slip
set b 0.5                  ;# hardening ratio
set Rc 0.5                 ;# hysteresis parameter
uniaxialMaterial Bond_SP01_SI 601 $fy $sy $fu $su $b $Rc


section Fiber 900 -GJ $GJ {
    puts "Creating zero-length section..."

    # ==============================
    # Geometry parameters
    # ==============================
    set halfD 125.0      ;# outer half-width
    set coreHalf 114.0   ;# core square Â±114
    set a 114.0          ;# diamond vertex distance from center Â±114

    patch quad 503 25 25  -125 -125  125 -125  125 125  -125 125
    # ==============================
    # (1) Innermost core concrete (diamond region, mat 501)
    # ==============================
    #patch quadr 501 20 20    0 -$a   $a 0   0 $a   -$a 0

    # ==============================
    # (2) Core concrete (four triangular regions, mat 502)
    # ==============================
    # bottom-left
    #patch quadr 502 10 10    -$coreHalf -$coreHalf   0 -$a   -$a 0   -$coreHalf 0
    # bottom-right
    #patch quadr 502 10 10     0 -$a   $coreHalf -$coreHalf   $coreHalf 0   $a 0
    # top-right
    #patch quadr 502 10 10    $a 0   $coreHalf 0   $coreHalf $coreHalf   0 $a
    # top-left
    #patch quadr 502 10 10    -$coreHalf 0   -$a 0   0 $a   -$coreHalf $coreHalf

    # ==============================
    # (3) Edge concrete (outer square frame, mat 503)
    # ==============================

      # Cover: top edge (50x5 fibers, 250/5=50, 40/5=8)
      #patch quad 503 50 5  -125 100  125 100  125 125  -125 125

      # Cover: bottom edge (50x5 fibers)
      #patch quad 503 50 5  -125 -125  125 -125  125 -100  -125 -100

      # Cover: left edge (5x40 fibers)
      #patch quad 503 5 40  -125 -100  -100 -100  -100 100  -125 100

      # Cover: right edge (5x40 fibers)
      #patch quad 503 5 40  100 -100  125 -100  100 100  100 100

      # 8 rebars
      fiber  -$hbar   $hbar  200  601
      fiber      0    $hbar  200  601
      fiber   $hbar   $hbar  200  601
      fiber  -$hbar       0  200  601
      fiber   $hbar       0  200  601
      fiber  -$hbar  -$hbar  200  601
      fiber    0     -$hbar  200  601
      fiber   $hbar  -$hbar  200  601
}

# ========== Zero-length element ==========
# Enforce equal translational DOFs for nodes 1 and 6, allowing only rotation and axial deformation to pass
equalDOF 6 1 2 3 4
element zeroLengthSection 9001 6 1 900


#========Elements===============
set IDColTransf 1;
geomTransf Linear $IDColTransf  0 0 1;   ;# Linear: test setup removed 2nd-order (P-Delta) effects (Bousias 1995)
set ColSec 1;
set np 4;
# Elements using GPU-accelerated fiber sections
element dispBeamColumn 1 1 2 $np $ColSec $IDColTransf;
element dispBeamColumn 2 2 3 $np $ColSec $IDColTransf;
element dispBeamColumn 3 3 4 $np $ColSec $IDColTransf;
element dispBeamColumn 4 4 5 $np $ColSec $IDColTransf;
puts "3D dispBeamColumn elements defined successfully"

# Step 4: GPU sections are now ready for analysis
puts "================================================"
puts "GPU Sections Ready for Analysis"
puts "================================================"
puts "GPU materials and sections have been created and registered successfully"
puts "System is ready for high-performance concrete computation"



#========Loads===============
#================axial force===========
pattern Plain 101 Linear {
load 5 -217500 0 0 0 0 0;   ;# nu=0.12 * fc0(29.0) * a^2(62500) = 217.5 kN (Bousias S1)
}
puts "loads defined"

file mkdir results
recorder Node -file results/Stathis_U_slip_S1.txt -node 5 -dof 1 2 3 disp;
recorder Node -file results/Stathis_U0_slip_S1.txt -node 1 -dof 1 2 3 4 5 6 disp;
recorder Node -file results/rec1_baseR_slip_S1.txt -node 1 -dof 1 2 3 4 5 6 reaction;
recorder Node -file results/rec6_baseR_slip_S1.txt -node 6 -dof 1 2 3 4 5 6 reaction;
constraints Plain;     				# how it handles boundary conditions
numberer Plain;					# renumber dofs to minimize band-width (optimization), if you want to
system BandGeneral;				# how to store and solve the system of equations in the analysis
test EnergyIncr 1e-6 100 0; 				# determine if convergence has been achieved at the end of an iteration step
algorithm Newton;					# use Newton solution algorithm: updates tangent stiffness at every iteration
integrator LoadControl 0.1;				# determine the next time step for an analysis, # apply gravity in 10 steps
analysis Static					# define type of analysis static or transient
analyze 10;					# perform gravity analysis
loadConst -time 0.0;				# hold gravity constant and restart time


#================Lateral Push (cyclic orthogonal Y/Z, adaptive bisection)===========
# MultiDOFDisplacementControl constructs its own reference load, no pattern needed
# Axial load held constant by loadConst above. Step strategy: recursive bisection adaptive (cf. S9)

constraints Transformation;
numberer RCM;
system UmfPack;
test EnergyIncr 1e-4 100 0;
algorithm NewtonLineSearch;
analysis Static;

# ======================================================
# Global parameters
# ======================================================
set maxH      5     ;# max bisection levels: step shrinks to 1/2^5 = 1/32 of original
set maxFails  50    ;# consecutive irrecoverable failures tolerated per sweep
set stepmm    0.1   ;# nominal displacement step size (mm) -> reproduces original step counts

# ======================================================
# Adaptive advance procs â€” recursive bisection on failure
# Return list: {ok newU}; ok=0 success, ok=1 failed after maxH halvings.
# Inactive DOF held (zero increment); axial held by loadConst (no axial lock).
# ======================================================

# Z-only advance (Y held), no axial lock
proc advance_z {node fromUz toUz maxH {d 0}} {
    set dZ [expr {$toUz - $fromUz}]
    # MultiDOFDisplacementControl is a static integrator we developed to drive
    # several nodal DOFs simultaneously along a prescribed displacement path,
    # enabling 3D static path-controlled loading (e.g. coupled Y/Z lateral and
    # axial control) that the standard single-DOF DisplacementControl cannot.
    integrator MultiDOFDisplacementControl 2  $node 2 0.0  $node 3 $dZ
    if {[analyze 1] == 0} { return [list 0 $toUz] }
    if {$d >= $maxH} {
        puts "    FAILED: $maxH halvings exhausted (dZ=[format %.5f $dZ]mm)"
        return [list 1 $fromUz]
    }
    set mZ [expr {($fromUz + $toUz) / 2.0}]
    puts "  halve#[expr {$d+1}] (dZ=[format %.4f $dZ]mm -> split)"
    set r [advance_z $node $fromUz $mZ $maxH [expr {$d+1}]]
    if {[lindex $r 0]} { return [list 1 $fromUz] }
    return [advance_z $node [lindex $r 1] $toUz $maxH [expr {$d+1}]]
}

# Y-only advance (Z held), no axial lock
proc advance_y {node fromUy toUy maxH {d 0}} {
    set dY [expr {$toUy - $fromUy}]
    integrator MultiDOFDisplacementControl 2  $node 2 $dY  $node 3 0.0
    if {[analyze 1] == 0} { return [list 0 $toUy] }
    if {$d >= $maxH} {
        puts "    FAILED: $maxH halvings exhausted (dY=[format %.5f $dY]mm)"
        return [list 1 $fromUy]
    }
    set mY [expr {($fromUy + $toUy) / 2.0}]
    puts "  halve#[expr {$d+1}] (dY=[format %.4f $dY]mm -> split)"
    set r [advance_y $node $fromUy $mY $maxH [expr {$d+1}]]
    if {[lindex $r 0]} { return [list 1 $fromUy] }
    return [advance_y $node [lindex $r 1] $toUy $maxH [expr {$d+1}]]
}

# Sweep one DOF from its current value to target, sub-stepped at ~stepmm, each step adaptive
proc sweep {dir target} {
    global currentUy currentUz maxH maxFails stepmm
    if {$dir eq "Z"} { set from $currentUz } else { set from $currentUy }
    set range [expr {abs($target - $from)}]
    set nSteps [expr {int(ceil($range / $stepmm))}]
    if {$nSteps < 1} { set nSteps 1 }
    set delta [expr {($target - $from) / double($nSteps)}]
    set failCount 0
    for {set i 1} {$i <= $nSteps} {incr i} {
        if {$dir eq "Z"} {
            set r [advance_z 5 $currentUz [expr {$currentUz + $delta}] $maxH]
            if {[lindex $r 0] != 0} {
                incr failCount
                puts "  $dir-sweep step $i: irrecoverable (failCount=$failCount)"
                if {$failCount > $maxFails} { puts "ERROR: $dir-sweep to $target failed"; exit -1 }
            } else { set failCount 0; set currentUz [lindex $r 1] }
        } else {
            set r [advance_y 5 $currentUy [expr {$currentUy + $delta}] $maxH]
            if {[lindex $r 0] != 0} {
                incr failCount
                puts "  $dir-sweep step $i: irrecoverable (failCount=$failCount)"
                if {$failCount > $maxFails} { puts "ERROR: $dir-sweep to $target failed"; exit -1 }
            } else { set failCount 0; set currentUy [lindex $r 1] }
        }
        if {[expr {$i % 40}] == 0} {
            puts "  $dir-sweep $i/$nSteps (Uy=[format %.2f $currentUy], Uz=[format %.2f $currentUz])"
        }
    }
}

# Run one full cyclic phase in a single direction: 0 -> +amp -> -amp -> 0
proc cyclic_phase {label dir amp} {
    global currentUy currentUz
    puts "\n================================================"
    puts "$label: $dir-direction ${amp}mm full cycle"
    puts "================================================"
    sweep $dir $amp
    sweep $dir [expr {-1.0*$amp}]
    sweep $dir 0.0
    puts "$label completed: (Uy=[format %.2f $currentUy], Uz=[format %.2f $currentUz])"
}

# Initialize position tracking
set currentUy 0.0
set currentUz 0.0

# Cyclic protocol: amplitudes 8,16,36,56,76 mm, alternating Z then Y (orthogonal cruciform)
cyclic_phase "PHASE 1"  Z 8.0
cyclic_phase "PHASE 2"  Y 8.0
cyclic_phase "PHASE 3"  Z 16.0
cyclic_phase "PHASE 4"  Y 16.0
cyclic_phase "PHASE 5"  Z 36.0
cyclic_phase "PHASE 6"  Y 36.0
cyclic_phase "PHASE 7"  Z 56.0
cyclic_phase "PHASE 8"  Y 56.0
cyclic_phase "PHASE 9"  Z 76.0
cyclic_phase "PHASE 10" Y 76.0

puts "\n================================================"
puts "ALL S1 CYCLIC PHASES COMPLETED SUCCESSFULLY"
puts "================================================"
puts "Final: Uy=[format %.2f $currentUy]mm, Uz=[format %.2f $currentUz]mm"


