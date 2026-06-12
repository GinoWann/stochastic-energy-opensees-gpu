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
if {[catch {gpuLoadDamageData 1 "./utils/random_strain_3_S9_1.txt"} loadResult]} {
    puts "GPU damage data loading failed for parameter set 1: $loadResult"
    exit -1
} else {
    puts "Parameter set 1 loaded (inner-Core concrete)"
}

if {[catch {gpuLoadDamageData 2 "./utils/random_strain_3_S9_2.txt"} loadResult]} {
    puts "GPU damage data loading failed for parameter set 2: $loadResult"
    exit -1
} else {
    puts "Parameter set 2 loaded (Core concrete)"
}

if {[catch {gpuLoadDamageData 3 "./utils/random_strain_3_S9_3.txt"} loadResult]} {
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
puts "- inner-Core concrete: E0 = 33.0 MPa per CMU (total Ec = 33000 MPa) \[parameter set 1\]"
puts "- Core concrete: E0 = 31.0 MPa per CMU (total Ec = 31000 MPa) \[parameter set 2\]"
puts "- Cover concrete: E0 = 27.0 MPa per CMU (total Ec = 27000 MPa) \[parameter set 3\]"
uniaxialMaterial Concrete_gpu 11 33.0 1
uniaxialMaterial Concrete_gpu 12 31.0 2
uniaxialMaterial Concrete_gpu 13 27.0 3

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

set fpc501   -38.4     ;# MPa
set fpcu501  [expr 0.8*$fpc501]
uniaxialMaterial Concrete01 501 $fpc501 $epsc0 $fpcu501 $epsU

set fpc502   -33.6     ;# MPa
set fpcu502  [expr 0.8*$fpc502]
uniaxialMaterial Concrete01 502 $fpc502 $epsc0 $fpcu502 $epsU

set fpc503   -24     ;# MPa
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
load 5 -45000 0 0 0 0 0;  
}
puts "loads defined"

file mkdir results
recorder Node -file results/Stathis_U_slip_S9.txt -node 5 -dof 1 2 3 disp;
recorder Node -file results/rec1_baseR_slip_S9.txt -node 1 -dof 1 2 3 4 5 6 reaction;
recorder Node -file results/rec6_baseR_slip_S9.txt -node 6 -dof 1 2 3 4 5 6 reaction;
constraints Plain;     				# how it handles boundary conditions
numberer Plain;					# renumber dofs to minimize band-width (optimization), if you want to
system BandGeneral;				# how to store and solve the system of equations in the analysis
test EnergyIncr 1e-6 100 0; 				# determine if convergence has been achieved at the end of an iteration step
algorithm Newton;					# use Newton solution algorithm: updates tangent stiffness at every iteration
integrator LoadControl 0.5;				# determine the next time step for an analysis, # apply gravity in 2 steps
analysis Static					# define type of analysis static or transient
analyze 2;					# perform gravity analysis
loadConst -time 0.0;				# hold gravity constant and restart time


#========Loads===============
#================Lateral Push==========
pattern Plain 102 Linear {
load 5 0 0 1000 0 0 0;
}
puts "Lateral load pattern defined"

constraints Transformation;
numberer RCM;
system UmfPack;
test EnergyIncr 1e-4 150 0;
algorithm NewtonLineSearch;
analysis Static;

# ======================================================
# Global parameters
# ======================================================
set twoPi       6.283185307179586
set maxH        5      ;# max bisection levels: step shrinks to 1/2^5 = 1/32 of original
set ptsPerCycle 200    ;# points per circular cycle
set nCycle      4      ;# cycles per radius level

# ======================================================
# Adaptive advance procs â€” recursive bisection on failure
# Return list: {ok newUy newUz} or {ok newUz}
# ok=0: success; ok=1: failed after maxH halvings
# ======================================================

# 2-DOF: Y+Z control, no axial lock (Phases 2, 4 â€” low axial, N=-45000N)
proc advance_2dof {node fromUy fromUz toUy toUz maxH {d 0}} {
    set dY [expr {$toUy - $fromUy}]
    set dZ [expr {$toUz - $fromUz}]
    # MultiDOFDisplacementControl is a static integrator we developed to drive
    # several nodal DOFs simultaneously along a prescribed displacement path,
    # enabling 3D static path-controlled loading (e.g. coupled Y/Z lateral and
    # axial control) that the standard single-DOF DisplacementControl cannot.
    integrator MultiDOFDisplacementControl 2  $node 2 $dY  $node 3 $dZ
    if {[analyze 1] == 0} { return [list 0 $toUy $toUz] }
    if {$d >= $maxH} {
        puts "    FAILED: $maxH halvings exhausted (mag=[format %.5f [expr {sqrt($dY*$dY+$dZ*$dZ)}]]mm)"
        return [list 1 $fromUy $fromUz]
    }
    set mY [expr {($fromUy + $toUy) / 2.0}]
    set mZ [expr {($fromUz + $toUz) / 2.0}]
    puts "  halve#[expr {$d+1}] (mag=[format %.4f [expr {sqrt($dY*$dY+$dZ*$dZ)}]]mm -> split)"
    set r [advance_2dof $node $fromUy $fromUz $mY $mZ $maxH [expr {$d+1}]]
    if {[lindex $r 0]} { return [list 1 $fromUy $fromUz] }
    return [advance_2dof $node [lindex $r 1] [lindex $r 2] $toUy $toUz $maxH [expr {$d+1}]]
}

# 2-DOF + axial lock: Y+Z control, persistent axial force (Phases 7, 9 â€” high axial, N=-225000N)
proc advance_2dof_axl {node fromUy fromUz toUy toUz maxH {d 0}} {
    set dY [expr {$toUy - $fromUy}]
    set dZ [expr {$toUz - $fromUz}]
    integrator MultiDOFDisplacementControl 2  $node 2 $dY  $node 3 $dZ  1  $node 1 0.0
    if {[analyze 1] == 0} { return [list 0 $toUy $toUz] }
    if {$d >= $maxH} {
        puts "    FAILED: $maxH halvings exhausted (mag=[format %.5f [expr {sqrt($dY*$dY+$dZ*$dZ)}]]mm)"
        return [list 1 $fromUy $fromUz]
    }
    set mY [expr {($fromUy + $toUy) / 2.0}]
    set mZ [expr {($fromUz + $toUz) / 2.0}]
    puts "  halve#[expr {$d+1}] (mag=[format %.4f [expr {sqrt($dY*$dY+$dZ*$dZ)}]]mm -> split)"
    set r [advance_2dof_axl $node $fromUy $fromUz $mY $mZ $maxH [expr {$d+1}]]
    if {[lindex $r 0]} { return [list 1 $fromUy $fromUz] }
    return [advance_2dof_axl $node [lindex $r 1] [lindex $r 2] $toUy $toUz $maxH [expr {$d+1}]]
}

# Z-only advance, Y locked at 0, no axial lock (Phases 1, 3, 5)
proc advance_z {node fromUz toUz maxH {d 0}} {
    set dZ [expr {$toUz - $fromUz}]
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

# Z-only advance with axial lock (Phase 8 â€” high axial, N=-225000N)
proc advance_z_axl {node fromUz toUz maxH {d 0}} {
    set dZ [expr {$toUz - $fromUz}]
    integrator MultiDOFDisplacementControl 2  $node 2 0.0  $node 3 $dZ  1  $node 1 0.0
    if {[analyze 1] == 0} { return [list 0 $toUz] }
    if {$d >= $maxH} {
        puts "    FAILED: $maxH halvings exhausted (dZ=[format %.5f $dZ]mm)"
        return [list 1 $fromUz]
    }
    set mZ [expr {($fromUz + $toUz) / 2.0}]
    puts "  halve#[expr {$d+1}] (dZ=[format %.4f $dZ]mm -> split)"
    set r [advance_z_axl $node $fromUz $mZ $maxH [expr {$d+1}]]
    if {[lindex $r 0]} { return [list 1 $fromUz] }
    return [advance_z_axl $node [lindex $r 1] $toUz $maxH [expr {$d+1}]]
}

# ====== Phase 1: Z 0 â†’ 20mm (N=-45000N) ======
puts "\n================================================"
puts "Phase 1: Pushing to Z=20mm (N=-45000N)"
puts "================================================"
set currentUy 0.0
set currentUz 0.0
set nSteps_p1 50
set dZ_p1 [expr {20.0 / double($nSteps_p1)}]

for {set i 1} {$i <= $nSteps_p1} {incr i} {
    set r [advance_z 5 $currentUz [expr {$currentUz + $dZ_p1}] $maxH]
    if {[lindex $r 0] != 0} { puts "ERROR: Phase 1 failed at step $i"; exit -1 }
    set currentUz [lindex $r 1]
}
puts "Phase 1 done: Uz=[format %.2f $currentUz]mm"
loadConst -time 0.0;


# ====== Phase 2: R=20mm, 4 circles (N=-45000N) ======
puts "\n================================================"
puts "Phase 2: Circular path R=20mm, 4 cycles (N=-45000N)"
puts "================================================"
set R 20.0
set nSteps [expr {$nCycle * $ptsPerCycle}]
set nFail 0

for {set i 1} {$i <= $nSteps} {incr i} {
    set theta [expr {$twoPi * $nCycle * $i / double($nSteps)}]
    set r [advance_2dof 5 $currentUy $currentUz \
               [expr {$R*sin($theta)}] [expr {$R*cos($theta)}] $maxH]
    set currentUy [lindex $r 1]
    set currentUz [lindex $r 2]
    if {[lindex $r 0] != 0} {
        incr nFail
        puts "Step $i: no convergence even after $maxH halvings (nFail=$nFail)"
        if {$nFail > 3} { puts "Too many irrecoverable failures â€” stopping Phase 2"; break }
    } else {
        set nFail 0
    }
    if {[expr {$i % 50}] == 0} {
        puts "  $i/$nSteps: Uy=[format %.2f $currentUy], Uz=[format %.2f $currentUz]"
    }
}
puts "Phase 2 done: Uy=[format %.2f $currentUy], Uz=[format %.2f $currentUz]"


# ====== Phase 3: Z 20 â†’ 50mm (N=-45000N) ======
puts "\n================================================"
puts "Phase 3: Transition Z 20â†’50mm (N=-45000N)"
puts "================================================"
set nSteps_p3 50
set dZ_p3 [expr {(50.0 - $currentUz) / double($nSteps_p3)}]

for {set i 1} {$i <= $nSteps_p3} {incr i} {
    set r [advance_z 5 $currentUz [expr {$currentUz + $dZ_p3}] $maxH]
    if {[lindex $r 0] != 0} { puts "ERROR: Phase 3 failed at step $i"; exit -1 }
    set currentUz [lindex $r 1]
}
puts "Phase 3 done: Uz=[format %.2f $currentUz]mm"


# ====== Phase 4: R=50mm, 4 circles (N=-45000N) ======
puts "\n================================================"
puts "Phase 4: Circular path R=50mm, 4 cycles (N=-45000N)"
puts "================================================"
set R 50.0
set nSteps [expr {$nCycle * $ptsPerCycle}]
set nFail 0

for {set i 1} {$i <= $nSteps} {incr i} {
    set theta [expr {$twoPi * $nCycle * $i / double($nSteps)}]
    set r [advance_2dof 5 $currentUy $currentUz \
               [expr {$R*sin($theta)}] [expr {$R*cos($theta)}] $maxH]
    set currentUy [lindex $r 1]
    set currentUz [lindex $r 2]
    if {[lindex $r 0] != 0} {
        incr nFail
        puts "Step $i: no convergence after $maxH halvings (nFail=$nFail)"
        if {$nFail > 3} { puts "Too many irrecoverable failures â€” stopping Phase 4"; break }
    } else {
        set nFail 0
    }
    if {[expr {$i % 50}] == 0} {
        puts "  $i/$nSteps: Uy=[format %.2f $currentUy], Uz=[format %.2f $currentUz]"
    }
}
puts "Phase 4 done: Uy=[format %.2f $currentUy], Uz=[format %.2f $currentUz]"


# ====== Phase 5: Z 50 â†’ 80mm (N=-45000N) ======
puts "\n================================================"
puts "Phase 5: Transition Z 50â†’80mm (N=-45000N)"
puts "================================================"
set nSteps_p5 50
set dZ_p5 [expr {(80.0 - $currentUz) / double($nSteps_p5)}]

for {set i 1} {$i <= $nSteps_p5} {incr i} {
    set r [advance_z 5 $currentUz [expr {$currentUz + $dZ_p5}] $maxH]
    if {[lindex $r 0] != 0} { puts "ERROR: Phase 5 failed at step $i"; exit -1 }
    set currentUz [lindex $r 1]
}
puts "Phase 5 done: Uz=[format %.2f $currentUz]mm"


# ====== Phase 6: Axial load -45000N â†’ -225000N (at Zâ‰ˆ80mm) ======
puts "\n================================================"
puts "Phase 6: Increasing axial load to -225000N"
puts "================================================"
# Set integrator ONCE â€” cumulative load control requires a single persistent integrator object
set nSteps_p6 10
set axialIncr [expr {-180000.0 / double($nSteps_p6)}]
puts "  $nSteps_p6 steps, [format %.0f $axialIncr]N/step"
integrator MultiDOFDisplacementControl 2  5 2 0.0  5 3 0.0  1  5 1 $axialIncr

for {set i 1} {$i <= $nSteps_p6} {incr i} {
    set ok [analyze 1]
    if {$ok != 0} { puts "ERROR: Phase 6 step $i failed"; exit -1 }
    if {[expr {$i % 2}] == 0} {
        puts "  Step $i/$nSteps_p6: axial â‰ˆ [format %.0f [expr {-45000+$axialIncr*$i}]]N"
    }
}
puts "Phase 6 done: axial load = -225000N"


# ====== Phase 7: R=80mm, 4 circles (N=-225000N) ======
puts "\n================================================"
puts "Phase 7: Circular path R=80mm, 4 cycles (N=-225000N)"
puts "================================================"
set R 80.0
set nSteps [expr {$nCycle * $ptsPerCycle}]
set nFail 0

for {set i 1} {$i <= $nSteps} {incr i} {
    set theta [expr {$twoPi * $nCycle * $i / double($nSteps)}]
    set r [advance_2dof_axl 5 $currentUy $currentUz \
               [expr {$R*sin($theta)}] [expr {$R*cos($theta)}] $maxH]
    set currentUy [lindex $r 1]
    set currentUz [lindex $r 2]
    if {[lindex $r 0] != 0} {
        incr nFail
        puts "Step $i: no convergence after $maxH halvings (nFail=$nFail)"
        if {$nFail > 3} { puts "Too many irrecoverable failures â€” stopping Phase 7"; break }
    } else {
        set nFail 0
    }
    if {[expr {$i % 50}] == 0} {
        puts "  $i/$nSteps: Uy=[format %.2f $currentUy], Uz=[format %.2f $currentUz]"
    }
}
puts "Phase 7 done: Uy=[format %.2f $currentUy], Uz=[format %.2f $currentUz]"


# ====== Phase 8: Z 80 â†’ 110mm (N=-225000N) ======
puts "\n================================================"
puts "Phase 8: Transition Z 80â†’110mm (N=-225000N)"
puts "================================================"
set nSteps_p8 50
set dZ_p8 [expr {(110.0 - $currentUz) / double($nSteps_p8)}]

for {set i 1} {$i <= $nSteps_p8} {incr i} {
    set r [advance_z_axl 5 $currentUz [expr {$currentUz + $dZ_p8}] $maxH]
    if {[lindex $r 0] != 0} { puts "ERROR: Phase 8 failed at step $i"; exit -1 }
    set currentUz [lindex $r 1]
}
puts "Phase 8 done: Uz=[format %.2f $currentUz]mm"


# ====== Phase 9: R=110mm, 4 circles (N=-225000N) ======
puts "\n================================================"
puts "Phase 9: Circular path R=110mm, 4 cycles (N=-225000N)"
puts "================================================"
set R 110.0
set nSteps [expr {$nCycle * $ptsPerCycle}]
set nFail 0

for {set i 1} {$i <= $nSteps} {incr i} {
    set theta [expr {$twoPi * $nCycle * $i / double($nSteps)}]
    set r [advance_2dof_axl 5 $currentUy $currentUz \
               [expr {$R*sin($theta)}] [expr {$R*cos($theta)}] $maxH]
    set currentUy [lindex $r 1]
    set currentUz [lindex $r 2]
    if {[lindex $r 0] != 0} {
        incr nFail
        puts "Step $i: no convergence after $maxH halvings (nFail=$nFail)"
        if {$nFail > 3} { puts "Too many irrecoverable failures â€” stopping Phase 9"; break }
    } else {
        set nFail 0
    }
    if {[expr {$i % 50}] == 0} {
        puts "  $i/$nSteps: Uy=[format %.2f $currentUy], Uz=[format %.2f $currentUz]"
    }
}
puts "Phase 9 done: Uy=[format %.2f $currentUy], Uz=[format %.2f $currentUz]"

puts "\n================================================"
puts "ALL PHASES COMPLETED"
puts "================================================"
puts "Final: Uy=[format %.2f $currentUy]mm, Uz=[format %.2f $currentUz]mm, N=-225000N"



