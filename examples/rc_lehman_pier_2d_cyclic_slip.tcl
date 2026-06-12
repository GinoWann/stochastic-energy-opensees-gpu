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
if {[catch {gpuLoadDamageData 1 "./utils/random_strain_3_lehman_1.txt"} loadResult]} {
    puts "GPU damage data loading failed for parameter set 1: $loadResult"
    exit -1
} else {
    puts "Parameter set 1 loaded (Core concrete)"
}

if {[catch {gpuLoadDamageData 2 "./utils/random_strain_3_lehman_2.txt"} loadResult]} {
    puts "GPU damage data loading failed for parameter set 2: $loadResult"
    exit -1
} else {
    puts "Parameter set 2 loaded (Cover concrete)"
}

puts "All damage heterogeneity data loaded (2 parameter sets, 1000 CMUs each)"


puts "================================================"
puts "Starting OpenSees Analysis with GPU Acceleration"
puts "================================================"

# Standard OpenSees model definition
wipe;
model BasicBuilder -ndm 2 -ndf 3;

#===============Parameters and Nodes============
node 1 0 0
node 2 900 0
node 3 2000 0
node 4 3300 0
node 5 4877 0
node 6 0 0
#============= Boundary=============
fix 6 1 1 1

#======== section ===============
# ---------------material-----------
# Define concrete materials for OpenSees (GPU uses custom damage-plasticity model)
puts "Creating GPU damage-plasticity concrete materials..."
puts "- Each cell contains 1000 CMUs with heterogeneous damage states"
puts "- Core concrete: E0 = 31.7 MPa per CMU (total Ec = 31700 MPa)"
puts "- Cover concrete: E0 = 30.8 MPa per CMU (total Ec = 30800 MPa)"
uniaxialMaterial Concrete_gpu 11 31.700 1
uniaxialMaterial Concrete_gpu 12 30.800 2

# GPU-accelerated concrete with unified damage-plasticity parameters
# All concrete materials share same damage parameters, differ only in E

#steel (these will be computed on CPU)
uniaxialMaterial Steel02 101 497.00 202000.00 0.012 20 0.9 0.08 0.039 1 0.029 1
uniaxialMaterial MinMax 201 101 -min -0.13000 -max 0.13000

#---------- section --------
# GPU-accelerated fiber section (concrete fibers processed on GPU, steel on CPU)
section Fiber 1  {
    puts "Creating hybrid section with damage-plasticity concrete..."

    patch circ 11 20 6 0.00 0.00 0.00 90 0.00 360
    patch circ 11 40 6 0.00 0.00 90 180 0.00 360
    patch circ 11 80 8 0.00 0.00 180 290 0.00 360
    patch circ 12 120 2 0.00 0.00 290 305 0.00 360

    fiber  280.00    0.00    197.93 201
    fiber  268.66   78.89    197.93 201
    fiber  235.55  151.38    197.93 201
    fiber  183.36  211.61    197.93 201
    fiber  116.32  254.70    197.93 201
    fiber   39.85  277.15    197.93 201
    fiber  -39.85  277.15    197.93 201
    fiber -116.32  254.70    197.93 201
    fiber -183.36  211.61    197.93 201
    fiber -235.55  151.38    197.93 201
    fiber -268.66   78.89    197.93 201
    fiber -280.00    0.00    197.93 201
    fiber -268.66  -78.89    197.93 201
    fiber -235.55 -151.38    197.93 201
    fiber -183.36 -211.61    197.93 201
    fiber -116.32 -254.70    197.93 201
    fiber  -39.85 -277.15    197.93 201
    fiber   39.85 -277.15    197.93 201
    fiber  116.32 -254.70    197.93 201
    fiber  183.36 -211.61    197.93 201
    fiber  235.55 -151.38    197.93 201
    fiber  268.66  -78.89    197.93 201
}


# ================== Zero-length section materials ==================
# --- Concrete (Concrete01) - SI units

set epsc0 -0.015
set epsU  -0.2

set fpc501   -34     ;# MPa
set fpcu501  [expr 0.8*$fpc501]
uniaxialMaterial Concrete01 501 $fpc501 $epsc0 $fpcu501 $epsU

# Note: the original OpenSees command Bond_SP01 takes its parameters in
# imperial units (ksi, in.). Bond_SP01_SI is developed on top of Bond_SP01
# so that the same strain-penetration model can be used directly with SI
# units (MPa, mm), avoiding manual unit conversion in the input.
# --- Reinforcement (Bond_SP01_SI stress-slip) - SI units: MPa, mm
set fy 480.0               ;# MPa, yield strength
set sy 0.6                ;# mm, yield slip
set fu 650               ;# MPa, ultimate strength
set su 20                 ;# mm, ultimate slip
set b 0.5                  ;# hardening ratio
set Rc 0.5                 ;# hysteresis parameter
uniaxialMaterial Bond_SP01_SI 601 $fy $sy $fu $su $b $Rc

section Fiber 900  {
    puts "Creating zero-length section..."

    patch circ 501 20 6 0.00 0.00 0.00 90 0.00 360
    patch circ 501 40 6 0.00 0.00 90 180 0.00 360
    patch circ 501 80 8 0.00 0.00 180 290 0.00 360
    patch circ 501 120 2 0.00 0.00 290 305 0.00 360

    fiber  280.00    0.00    197.93 601
    fiber  268.66   78.89    197.93 601
    fiber  235.55  151.38    197.93 601
    fiber  183.36  211.61    197.93 601
    fiber  116.32  254.70    197.93 601
    fiber   39.85  277.15    197.93 601
    fiber  -39.85  277.15    197.93 601
    fiber -116.32  254.70    197.93 601
    fiber -183.36  211.61    197.93 601
    fiber -235.55  151.38    197.93 601
    fiber -268.66   78.89    197.93 601
    fiber -280.00    0.00    197.93 601
    fiber -268.66  -78.89    197.93 601
    fiber -235.55 -151.38    197.93 601
    fiber -183.36 -211.61    197.93 601
    fiber -116.32 -254.70    197.93 601
    fiber  -39.85 -277.15    197.93 601
    fiber   39.85 -277.15    197.93 601
    fiber  116.32 -254.70    197.93 601
    fiber  183.36 -211.61    197.93 601
    fiber  235.55 -151.38    197.93 601
    fiber  268.66  -78.89    197.93 601
}

# ========== Zero-length element ==========
# Enforce equal y-translation DOF for nodes 1 and 6, allowing only rotation and x-axial deformation to pass
equalDOF 6 1 2
element zeroLengthSection 9001 6 1 900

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
load 5 -654500 0 0;
}
puts "loads defined"

file mkdir results
recorder Node -file results/c815_sim_slip.txt -time -node 5 -dof 2 disp;
constraints Plain;     				# how it handles boundary conditions
numberer Plain;					# renumber dofs to minimize band-width (optimization), if you want to
system BandGeneral;				# how to store and solve the system of equations in the analysis
test EnergyIncr 1e-3 150 0; 				# determine if convergence has been achieved at the end of an iteration step
algorithm Newton;					# use Newton solution algorithm: updates tangent stiffness at every iteration
integrator LoadControl 0.1;				# determine the next time step for an analysis, # apply gravity in 10 steps
analysis Static					# define type of analysis static or transient
analyze 10;					# perform gravity analysis
loadConst -time 0.0;				# hold gravity constant and restart time


#========Loads===============
#================lateral force===========
pattern Plain 102 Linear {
load 5 0 1000 0;
}
puts "loads defined"

constraints Transformation;
numberer RCM;
system UmfPack;
test EnergyIncr 1e-4 100 0;
algorithm KrylovNewton;
analysis Static;

# Adaptive displacement control: 1mm base step, halve up to 5 times on non-convergence.
# Each failure doubles the remaining step count and halves the increment.
proc run_analysis {nSteps incr halves} {
    set remaining $nSteps
    set currIncr  $incr
    set halveDone 0
    integrator DisplacementControl 5 2 $currIncr
    while {$remaining > 0} {
        set ok [analyze 1]
        if {$ok == 0} {
            incr remaining -1
        } elseif {$halveDone < $halves} {
            incr halveDone
            set remaining [expr {$remaining * 2}]
            set currIncr  [expr {$currIncr  / 2.0}]
            puts "  step -> $currIncr mm (halving #$halveDone)"
            integrator DisplacementControl 5 2 $currIncr
        } else {
            puts "ERROR: non-convergence after $halves halvings"
            return $ok
        }
    }
    return 0
}

run_analysis   4  1.0 5
run_analysis   8 -1.0 5
run_analysis   4  1.0 5
run_analysis   4  1.0 5
run_analysis   8 -1.0 5
run_analysis   4  1.0 5
run_analysis   4  1.0 5
run_analysis   8 -1.0 5
run_analysis   4  1.0 5
puts "current displacement +-4mm (3 cycles)"
run_analysis  15  1.0 5
run_analysis  30 -1.0 5
run_analysis  15  1.0 5
run_analysis  15  1.0 5
run_analysis  30 -1.0 5
run_analysis  15  1.0 5
run_analysis  15  1.0 5
run_analysis  30 -1.0 5
run_analysis  15  1.0 5
puts "current displacement +-15mm (3 cycles)"
run_analysis  45  1.0 5
run_analysis  90 -1.0 5
run_analysis  45  1.0 5
run_analysis  45  1.0 5
run_analysis  90 -1.0 5
run_analysis  45  1.0 5
run_analysis  45  1.0 5
run_analysis  90 -1.0 5
run_analysis  45  1.0 5
puts "current displacement +-45mm (3 cycles)"
run_analysis  89  1.0 5
run_analysis 178 -1.0 5
run_analysis  89  1.0 5
run_analysis  89  1.0 5
run_analysis 178 -1.0 5
run_analysis  89  1.0 5
run_analysis  89  1.0 5
run_analysis 178 -1.0 5
run_analysis  89  1.0 5
puts "current displacement +-89mm (3 cycles)"
run_analysis 133  1.0 5
run_analysis 266 -1.0 5
run_analysis 133  1.0 5
run_analysis 133  1.0 5
run_analysis 266 -1.0 5
run_analysis 133  1.0 5
run_analysis 133  1.0 5
run_analysis 266 -1.0 5
run_analysis 133  1.0 5
puts "current displacement +-133mm (3 cycles)"
run_analysis 178  1.0 5
run_analysis 356 -1.0 5
run_analysis 178  1.0 5
run_analysis 178  1.0 5
run_analysis 356 -1.0 5
run_analysis 178  1.0 5
run_analysis 178  1.0 5
run_analysis 356 -1.0 5
run_analysis 178  1.0 5
puts "current displacement +-178mm (3 cycles)"
run_analysis 267  1.0 5
run_analysis 534 -1.0 5
run_analysis 267  1.0 5
run_analysis 267  1.0 5
run_analysis 534 -1.0 5
run_analysis 267  1.0 5
run_analysis 267  1.0 5
run_analysis 534 -1.0 5
run_analysis 267  1.0 5
puts "current displacement +-267mm (3 cycles)"
run_analysis 445  1.0 5
run_analysis 890 -1.0 5
run_analysis 445  1.0 5
run_analysis 445  1.0 5
run_analysis 890 -1.0 5
run_analysis 445  1.0 5
run_analysis 445  1.0 5
run_analysis 890 -1.0 5
run_analysis 445  1.0 5
puts "current displacement +-445mm (3 cycles)"



