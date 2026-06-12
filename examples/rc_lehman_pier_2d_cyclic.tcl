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

#============= Boundary=============
fix 1 1 1 1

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
recorder Node -file results/c815_sim.txt -time -node 5 -dof 2 disp;
constraints Plain;     				# how it handles boundary conditions
numberer Plain;					# renumber dofs to minimize band-width (optimization), if you want to
system BandGeneral;				# how to store and solve the system of equations in the analysis
test EnergyIncr 1e-3 200 0; 				# determine if convergence has been achieved at the end of an iteration step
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

run_analysis   2  1.0 5
run_analysis   4 -1.0 5
run_analysis   2  1.0 5
run_analysis   2  1.0 5
run_analysis   4 -1.0 5
run_analysis   2  1.0 5
run_analysis   2  1.0 5
run_analysis   4 -1.0 5
run_analysis   2  1.0 5
puts "current displacement +-2mm (3 cycles, base 4x0.6=2)"
run_analysis   9  1.0 5
run_analysis  18 -1.0 5
run_analysis   9  1.0 5
run_analysis   9  1.0 5
run_analysis  18 -1.0 5
run_analysis   9  1.0 5
run_analysis   9  1.0 5
run_analysis  18 -1.0 5
run_analysis   9  1.0 5
puts "current displacement +-9mm (3 cycles, base 15x0.6=9)"
run_analysis  27  1.0 5
run_analysis  54 -1.0 5
run_analysis  27  1.0 5
run_analysis  27  1.0 5
run_analysis  54 -1.0 5
run_analysis  27  1.0 5
run_analysis  27  1.0 5
run_analysis  54 -1.0 5
run_analysis  27  1.0 5
puts "current displacement +-27mm (3 cycles, base 45x0.6=27)"
run_analysis  53  1.0 5
run_analysis 106 -1.0 5
run_analysis  53  1.0 5
run_analysis  53  1.0 5
run_analysis 106 -1.0 5
run_analysis  53  1.0 5
run_analysis  53  1.0 5
run_analysis 106 -1.0 5
run_analysis  53  1.0 5
puts "current displacement +-53mm (3 cycles, base 89x0.6=53)"
run_analysis  80  1.0 5
run_analysis 160 -1.0 5
run_analysis  80  1.0 5
run_analysis  80  1.0 5
run_analysis 160 -1.0 5
run_analysis  80  1.0 5
run_analysis  80  1.0 5
run_analysis 160 -1.0 5
run_analysis  80  1.0 5
puts "current displacement +-80mm (3 cycles, base 133x0.6=80)"
run_analysis 107  1.0 5
run_analysis 214 -1.0 5
run_analysis 107  1.0 5
run_analysis 107  1.0 5
run_analysis 214 -1.0 5
run_analysis 107  1.0 5
run_analysis 107  1.0 5
run_analysis 214 -1.0 5
run_analysis 107  1.0 5
puts "current displacement +-107mm (3 cycles, base 178x0.6=107)"
run_analysis 160  1.0 5
run_analysis 320 -1.0 5
run_analysis 160  1.0 5
run_analysis 160  1.0 5
run_analysis 320 -1.0 5
run_analysis 160  1.0 5
run_analysis 160  1.0 5
run_analysis 320 -1.0 5
run_analysis 160  1.0 5
puts "current displacement +-160mm (3 cycles, base 267x0.6=160)"
run_analysis 267  1.0 5
run_analysis 534 -1.0 5
run_analysis 267  1.0 5
run_analysis 267  1.0 5
run_analysis 534 -1.0 5
run_analysis 267  1.0 5
run_analysis 267  1.0 5
run_analysis 534 -1.0 5
run_analysis 267  1.0 5
puts "current displacement +-267mm (3 cycles, base 445x0.6=267)"



