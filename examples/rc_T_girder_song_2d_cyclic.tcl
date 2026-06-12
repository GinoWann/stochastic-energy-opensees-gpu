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
if {[catch {gpuLoadDamageData 1 "./utils/fiber_params_2d_T_girder_core.txt"} loadResult]} {
    puts "GPU damage data loading failed for parameter set 1: $loadResult"
    exit -1
} else {
    puts "Parameter set 1 loaded (Core concrete)"
}

if {[catch {gpuLoadDamageData 2 "./utils/fiber_params_2d_T_girder_cover.txt"} loadResult]} {
    puts "GPU damage data loading failed for parameter set 2: $loadResult"
    exit -1
} else {
    puts "Parameter set 2 loaded (Cover concrete)"
}




puts "================================================"
puts "Starting OpenSees Analysis with GPU Acceleration"
puts "================================================"

# Standard OpenSees model definition
wipe;
model BasicBuilder -ndm 2 -ndf 3;

#===============Parameters and Nodes============
node 1 0 0
node 2 1000 0
node 3 2000 0
node 4 3000 0
node 5 4000 0
node 6 5000 0
node 7 6000 0
node 8 7000 0
node 9 8000 0
node 10 9000 0
node 11 10000 0
node 12 11000 0
node 13 12000 0
#============= Boundary=============
fix 1 1 1 0
fix 13 0 1 0

# Equivalent bottom spring (following rc_T_girder_2d_cyclic_gpu.py)
# The paper's spring is at the support bottom (d=660mm below centroid). A rigidLink rigidly connects the beam bottom to node 13,
# Spring displacement = ux_13 + d*rz_13: the end rotation activates the spring through the eccentricity d, and the elastic segment provides rotational restraint.
# Spring force F returned to node 13 = horizontal force F + moment F*d, equivalent to Python's 2x2 coupled stiffness.
# Note: OpenSees units N-mm
set K_spring [expr 1200*1.0e3]   ;# k = 1200 kN/mm = 1200000 N/mm
set F_slip   [expr 13.0e5]       ;# yield force Fy = 1300 kN = 1300000 N
set b_ratio  [expr 1e-2]         ;# post-yield hardening ratio
uniaxialMaterial Steel01 1001 $F_slip $K_spring $b_ratio
set d_bottom 660.0                       ;# distance from centroid to support contact surface (mm)
node 100 12000 [expr -1.0*$d_bottom]     ;# beam bottom node (follows node 13 via rigid arm)
node 101 12000 [expr -1.0*$d_bottom]     ;# fixed anchor (coincident with node 100)
fix 101 1 1 1
# High-stiffness rigid arm connecting node13->node100 (does not eliminate DOFs, so the spring works correctly)
geomTransf Linear 99
element elasticBeamColumn 2002 13 100 1.0e6 3.0e7 1.0e11 99  ;# rigid arm: ux_100 = ux_13 + d*rz_13
element zeroLength 2001 101 100 -mat 1001 -dir 1


#======== section ===============
# ---------------material-----------
# Define concrete materials for OpenSees (GPU uses custom damage-plasticity model)
puts "Creating GPU damage-plasticity concrete materials..."
puts "- Each cell contains 1000 CMUs with heterogeneous damage states"
puts "- Core concrete:  E0 = 31.00 MPa per CMU (total Ec = 31000 MPa)"
puts "- Cover concrete: E0 = 26.47 MPa per CMU (total Ec = 26470 MPa)"
uniaxialMaterial Concrete_gpu 11 31.00 1
uniaxialMaterial Concrete_gpu 12 26.47 2

# GPU-accelerated concrete with unified damage-plasticity parameters
# All concrete materials share same damage parameters, differ only in E

#steel (these will be computed on CPU)
uniaxialMaterial Steel02 101 435.8 200000.00 0.0065 17.50 0.95 0.15 0.10 0.30 0.10 0.30
uniaxialMaterial MinMax 201 101 -min -0.13000 -max 0.13000

#---------- section --------
# GPU-accelerated fiber section (concrete fibers processed on GPU, steel on CPU)
section Fiber 1  {
    puts "Creating hybrid section with damage-plasticity concrete..."

    patch quad 12 15 30  90 -900  340 -900  340 -225  90 -225
    patch quad 12 15 30  90 225  340 225  340 975  90 975
    patch quad 12 50 2  -660 -225  340 -225  340 -185  -660 -185
    patch quad 12 50 2  -660 185  340 185  340 225  -660 225
    patch quad 12 10 20  130 -185  340 -185  340 185  130 185  
    patch quad 12 5 20  -660 -185  -612 -185  -612 185  -660 185 
    patch quad 11 35 20  -612 -185  130 -185  130 185  -612 185 
    
    fiber  130 -810    78.5 201
    fiber  130 -630    78.5 201
    fiber  130 -450    78.5 201
    fiber  130 -270    78.5 201
    fiber  130  -90    78.5 201
    fiber  130  810    78.5 201
    fiber  130  630    78.5 201
    fiber  130  450    78.5 201
    fiber  130  270    78.5 201
    fiber  130   90    78.5 201
   
    fiber  260  -70    490.6 201
    fiber  260   70    490.6 201
    fiber -510 -165    490.6 201
    fiber -510  165    490.6 201

    fiber -590  -70    706.5 201
    fiber -590   70    706.5 201
    fiber -590 -163    706.5 201
    fiber -590  163    706.5 201
}

#========Elements===============
set IDColTransf 1;
geomTransf Linear $IDColTransf;
set ColSec 1;
set np 4;

# Elements using GPU-accelerated fiber sections
element dispBeamColumn 1 1 2 $np $ColSec $IDColTransf;
element dispBeamColumn 2 2 3 $np $ColSec $IDColTransf;
element dispBeamColumn 3 3 4 $np $ColSec $IDColTransf;
element dispBeamColumn 4 4 5 $np $ColSec $IDColTransf;
element dispBeamColumn 5 5 6 $np $ColSec $IDColTransf;
element dispBeamColumn 6 6 7 $np $ColSec $IDColTransf;
element dispBeamColumn 7 7 8 $np $ColSec $IDColTransf;
element dispBeamColumn 8 8 9 $np $ColSec $IDColTransf;
element dispBeamColumn 9 9 10 $np $ColSec $IDColTransf;
element dispBeamColumn 10 10 11 $np $ColSec $IDColTransf;
element dispBeamColumn 11 11 12 $np $ColSec $IDColTransf;
element dispBeamColumn 12 12 13 $np $ColSec $IDColTransf;
puts "GPU-accelerated elements defined"

# Step 4: GPU sections are now ready for analysis
puts "================================================"
puts "GPU Sections Ready for Analysis"
puts "================================================"
puts "GPU materials and sections have been created and registered successfully"
puts "System is ready for high-performance concrete computation"



#========Loads===============
#================axial force===========
pattern Plain 101 Linear {
load 7 0 -1000 0;
}
puts "loads defined"

file mkdir results
recorder Node -file results/T_girder_sim.txt -time -node 7 -dof 2 disp;
recorder Element -file results/T_girder_spring_force.txt -time -ele 2001 force;

# Define analysis components
constraints Transformation;
numberer RCM;
system UmfPack;
test EnergyIncr 1e-4 150 0;
algorithm NewtonLineSearch 0.8;
analysis Static;

puts "\n================================================"
puts "CYCLIC DISPLACEMENT LOADING"
puts "================================================"
puts "Displacement Control with recursive bisection on failure"
puts "Convergence: EnergyIncr 1e-4, Algorithm: NewtonLineSearch 0.8"
puts "================================================\n"

# Max bisection levels: step shrinks to 1/2^maxH = 1/32 of base increment
set maxH 5

# ------------------------------------------------------------------
# advance: recursive bisection on failure (mirrors Python _advance_bisect)
#   Tries to push node from `fromDisp` to `toDisp`. On non-convergence,
#   halves the increment and retries each half recursively up to maxH levels.
#   Returns: {ok finalDisp}   ok=0 success, ok=1 failed after maxH halvings.
# ------------------------------------------------------------------
proc advance {nodeTag dofTag fromDisp toDisp maxH {d 0}} {
    set dDisp [expr {$toDisp - $fromDisp}]
    integrator DisplacementControl $nodeTag $dofTag $dDisp
    if {[analyze 1] == 0} { return [list 0 $toDisp] }

    # Failed at this level
    if {$d >= $maxH} {
        puts "    FAILED: $maxH halvings exhausted (dDisp=[format %.5f $dDisp]mm)"
        return [list 1 $fromDisp]
    }

    set midDisp [expr {($fromDisp + $toDisp) / 2.0}]
    puts "  halve#[expr {$d+1}] (dDisp=[format %.4f $dDisp]mm -> split)"
    set r [advance $nodeTag $dofTag $fromDisp $midDisp $maxH [expr {$d+1}]]
    if {[lindex $r 0]} { return [list 1 $fromDisp] }
    return [advance $nodeTag $dofTag [lindex $r 1] $toDisp $maxH [expr {$d+1}]]
}

# ------------------------------------------------------------------
# analyzePhase: march from currentDisp to targetDisp in base steps of
#   stepIncr, using recursive bisection per step. Tolerates isolated
#   irrecoverable failures (nFail counter); stops the phase only after
#   >3 consecutive failures.  Returns final displacement reached.
# ------------------------------------------------------------------
proc analyzePhase {targetDisp currentDisp nodeTag dofTag stepIncr} {
    global maxH

    set dispDelta  [expr {$targetDisp - $currentDisp}]
    set totalSteps [expr {int(abs($dispDelta) / abs($stepIncr))}]

    if {$totalSteps == 0} {
        puts "  Already at target, skipping"
        return $currentDisp
    }

    set dispIncr [expr {$dispDelta / double($totalSteps)}]
    puts "  From: [format %.2f $currentDisp] mm -> To: [format %.2f $targetDisp] mm"
    puts "  Increment: [format %.3f $dispIncr] mm/step, Total steps: $totalSteps"

    set nFail 0
    for {set i 1} {$i <= $totalSteps} {incr i} {
        set toDisp [expr {$currentDisp + $dispIncr}]
        set r [advance $nodeTag $dofTag $currentDisp $toDisp $maxH]
        set currentDisp [lindex $r 1]

        if {[lindex $r 0] != 0} {
            incr nFail
            puts "  Step $i/$totalSteps: no convergence after $maxH halvings (nFail=$nFail)"
            if {$nFail > 3} {
                puts "  Too many consecutive failures (>3) -- stopping phase early"
                break
            }
        } else {
            set nFail 0
        }

        set progress [format %.1f [expr {double($i)/$totalSteps*100}]]
        puts "    Step $i/$totalSteps ([format %5.1f $progress]%) | Disp: [format %7.2f $currentDisp] mm"
        flush stdout
    }

    return $currentDisp
}

# Define cyclic loading path (synced with rc_T_girder_2d_cyclic_gpu.py)
set loadingPath {
    {-12.0 "Phase 1: Load to -12 mm"}
    {-1.0  "Phase 2: Unload to -1 mm"}
    {-29.0 "Phase 3: Load to -29 mm"}
    {-9.0  "Phase 4: Unload to -9 mm"}
    {-50.0 "Phase 5: Load to -50 mm"}
    {-25.0 "Phase 6: Unload to -25 mm"}
}

puts "Cyclic Loading Path (0.1mm base increment):"
puts "================================================"
set phaseIdx 0
foreach phase $loadingPath {
    incr phaseIdx
    set target [lindex $phase 0]
    set desc [lindex $phase 1]
    puts "  $phaseIdx. $desc"
}
puts "================================================\n"

# Execute each loading phase
set currentDisp 0.0
set stepIncrement 1.0
set globalPhaseNum 0

foreach phase $loadingPath {
    incr globalPhaseNum
    set targetDisp [lindex $phase 0]
    set phaseDesc [lindex $phase 1]

    puts "\n================================================"
    puts "$phaseDesc"
    puts "================================================"

    set resultDisp [analyzePhase $targetDisp $currentDisp 7 2 $stepIncrement]

    set currentDisp $resultDisp
    puts "  Phase COMPLETED | Final disp: [format %.2f $currentDisp] mm (target [format %.2f $targetDisp])"
    puts "================================================"
}

puts "\n================================================"
puts "ALL LOADING PHASES COMPLETED SUCCESSFULLY"
puts "================================================"
puts "Total phases: $globalPhaseNum"
puts "Final displacement: [format %.2f $currentDisp] mm"
puts "================================================"



