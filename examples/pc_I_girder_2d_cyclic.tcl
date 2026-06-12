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
if {[catch {gpuLoadDamageData 1 "./utils/fiber_params_I_girder.txt"} loadResult]} {
    puts "GPU damage data loading failed for parameter set 1: $loadResult"
    exit -1
} else {
    puts "Parameter set 1 loaded (I-girder fiber params: strain0_pos, strain0_neg, alpha_pos, alpha_neg, W_pos, W_neg, f_peak_pos, strain_peak_pos)"
}




puts "================================================"
puts "Starting OpenSees Analysis with GPU Acceleration"
puts "================================================"

# Standard OpenSees model definition
wipe;
model BasicBuilder -ndm 2 -ndf 3;

#===============Parameters and Nodes============
# Half-span model with symmetry boundary at node 13 (9400mm)
# Load application at node 12 (9200mm, slightly offset from symmetry)
# Mesh refined near symmetry axis (6000-9400mm: 500mm elements)
node 1     0 0
node 2  1200 0
node 3  2400 0
node 4  3600 0
node 5  4800 0
node 6  6000 0
node 7  6900 0
node 8  7400 0
node 9  7900 0
node 10 8400 0
node 11 8900 0
node 12 9200 0
node 13 9400 0

#============= Boundary=============
# Left support (roller): X-free, Y-fixed, Rotation-free
fix 1 0 1 0
# Symmetry axis: X-fixed, Y-free, Rotation-fixed
fix 13 1 0 1


#======== section ===============
# ---------------material-----------
# Define concrete materials for OpenSees (GPU uses custom damage-plasticity model)
puts "Creating GPU damage-plasticity concrete materials..."
puts "- Each cell contains 1000 CMUs with heterogeneous damage states"
puts "- concrete: E0 = 28.0 MPa per CMU (total Ec = 28000 MPa)"
uniaxialMaterial Concrete_gpu 11 28.0 1

# GPU-accelerated concrete with unified damage-plasticity parameters
# All concrete materials share same damage parameters, differ only in E

#steel (these will be computed on CPU)
# Prestress steel with initial stress 614 MPa (compression)
# Steel02 definition (12 parameters): fy, E, b, R0, cR1, cR2, a1, a2, a3, a4
uniaxialMaterial Steel02 101 1486 195000 0.0285 17.50 0.95 0.15 0.10 0.30 0.10 0.30 528
# Apply initial strain using InitStrainMaterial wrapper
# Initial strain = initial_stress / E = 614 / 195000 = 0.00315
# uniaxialMaterial InitStrainMaterial 201 101 [expr 614.0/195000]
uniaxialMaterial MinMax 201 101 -min -0.05 -max 0.05

#---------- section --------
# GPU-accelerated fiber section (concrete fibers processed on GPU, steel on CPU)
# Coordinate system: centroid at y=0, bottom y=-396, top y=504
section Fiber 1  {
    puts "Creating hybrid section with damage-plasticity concrete..."
    puts "  Section centroid at y=0 (396mm from bottom in original coordinates)"

    patch quad 11 10 20   404 170   404 -170   504 -170   504 170
    patch quad 11 10 10   354 80    354 -80    404 -170   404 170
    patch quad 11 8 100  -226 80   -226 -80    354 -80    354 80
    patch quad 11 10 15   -306 290  -306 -290   -226 -80   -226 80
    patch quad 11 10 18   -396 290  -396 -290   -306 -290  -306 290

    # Prestressing tendons (bottom, after z-coordinate adjustment)
    # original z=40 -> new z=40-396=-356
    fiber  -356  0    99 201
    fiber  -356  60   99 201
    fiber  -356 -60   99 201
    fiber  -356 120   99 201
    fiber  -356 -120  99 201
    fiber  -356 180   99 201
    fiber  -356 -180  99 201
    fiber  -356 240   99 201
    fiber  -356 -240  99 201

    # original z=80 -> new z=80-396=-316
    fiber  -316  60   99 201
    fiber  -316 -60   99 201
    fiber  -316 120   99 201
    fiber  -316 -120  99 201
    fiber  -316 180   99 201
    fiber  -316 -180  99 201
    fiber  -316 240   99 201
    fiber  -316 -240  99 201

    # Top tendons (original z=860 -> new z=860-396=464)
    fiber   464   0    99 201
    fiber   464  80    99 201
    fiber   464 -80    99 201
}

#========Elements===============
set IDColTransf 1;
geomTransf Linear $IDColTransf;
set ColSec 1;
set np 4;

# Elements using GPU-accelerated fiber sections
# 12 elements total: 6 uniform (1200mm) + 6 refined near symmetry (300-500mm)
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
puts "GPU-accelerated elements defined (12 elements, symmetry-refined mesh)"

# Step 4: GPU sections are now ready for analysis
puts "================================================"
puts "GPU Sections Ready for Analysis"
puts "================================================"
puts "GPU materials and sections have been created and registered successfully"
puts "System is ready for high-performance concrete computation"



puts "\n================================================"
puts "Applying Prestress Equivalent Loads"
puts "================================================"


pattern Plain 100 Constant {
    
}

# Define analysis for prestress activation
constraints Transformation
numberer RCM
system UmfPack
test EnergyIncr 1e-4 200 0
algorithm Newton
integrator LoadControl 1.0
analysis Static

# Activate prestress
puts "\nActivating prestress..."
set ok [analyze 1]
if {$ok != 0} {
    puts "ERROR: Prestress activation failed!"
    exit -1
}

# Check symmetry axis displacement (actual midspan of full beam)
set disp13_prestress [nodeDisp 13 2]
puts "\n================================================"
puts "Prestress Effect Verification"
puts "================================================"
puts "Node 13 (symmetry axis = actual midspan) Y-displacement after prestress:"
puts "  Displacement: [format %.4f $disp13_prestress] mm"
if {$disp13_prestress > 0} {
    puts "  Direction: UPWARD (correct for prestress)"
} else {
    puts "  Direction: DOWNWARD (unexpected!)"
}
puts "================================================"

# Lock prestress state for subsequent loading
loadConst -time 0.0
puts "Prestress locked for subsequent loading"

#========External Static Load at Node 12 (9200mm)===============
puts "\n================================================"
puts "Applying Static Load at Node 12 (9200mm, offset from symmetry)"
puts "================================================"

# Apply -24000 N static load at node 12 (9200mm position)
pattern Plain 101 Constant {
    load 12 0 -33000 0;
}
puts "Static load -33000 N defined at node 12 (9200mm)"

# Define analysis for static load application
wipeAnalysis
constraints Transformation
numberer RCM
system UmfPack
test EnergyIncr 1e-6 100 0
algorithm Newton
integrator LoadControl 0.1
analysis Static

# Apply static load in 10 steps
puts "\nApplying static load in increments..."
set ok [analyze 10]
if {$ok != 0} {
    puts "ERROR: Static load application failed!"
    exit -1
}

# Check node 13 (symmetry axis) displacement after static load
set disp13_static [nodeDisp 13 2]
puts "\n================================================"
puts "Static Load Application Completed"
puts "================================================"
puts "Node 13 (symmetry axis) Y-displacement after static load:"
puts "  Displacement: [format %.4f $disp13_static] mm"
puts "  This will be recorded during cyclic loading"
puts "================================================"

# Lock all loads (prestress + static load) for subsequent displacement control
loadConst -time 0.0
puts "All loads locked for displacement-controlled cyclic loading"

# Setup recorders
# Displacement control will be at node 12 (9200mm)
# But we record node 13 (9400mm, symmetry axis) displacement
file mkdir results
recorder Node -file results/I_girder_reaction.txt -node 1 -dof 2 reaction;
recorder Node -file results/I_girder_disp.txt -node 13 -dof 2 disp;
# Record section response at node 13 (symmetry axis, element 12, integration point 4)
# Output: Column 1 = axial strain, Column 2 = curvature
#recorder Element -file I_girder_section.txt -ele 12 section 4 deformation;
pattern Plain 102 Linear {
    load 12 0 -1000 0;
}
wipeAnalysis
constraints Transformation
numberer RCM
system UmfPack
test EnergyIncr 1e-5 150 0
algorithm NewtonLineSearch 0.8
analysis Static;

puts "\n================================================"
puts "CYCLIC DISPLACEMENT LOADING"
puts "================================================"
puts "Reference: Current displacement after -24000N static load"
puts "Control Point: Node 12 (9200mm, offset from symmetry)"
puts "Recording Point: Node 13 (9400mm, symmetry axis)"
puts "Phase 1: Downward 100 mm (Loading)"
puts "Phase 2: Upward 70 mm (Partial Unloading)"
puts "Phase 3: Downward 120 mm (Reloading to Failure)"
puts "Algorithm: NewtonLineSearch (tolerance: 0.8)"
puts "Convergence: EnergyIncr 1e-5, Max iterations: 150"
puts "================================================\n"

# Enhanced 7-level ultra-conservative adaptive procedure
# Level 0: Displacement (0.1mm, 1e-5, 150 iter)
# Level 1: Displacement (0.05mm, 1e-5, 200 iter) - 2 steps
# Level 2: Displacement (0.02mm, 1e-4, 250 iter) - 5 steps
# Level 3: ArcLength (0.01, 0.001, 1e-4, 250 iter)
# Level 4: ArcLength (0.001, 0.0001, 1e-3, 300 iter)
# Level 5: Micro displacement (0.0001mm, 1e-2, 500 iter) - 1000 steps
# Level 6: Ultra-relaxed (0.00001mm, 1e-1, 1000 iter) - 10000 steps
proc analyzePhase {targetDisp currentDisp nodeTag dofTag stepIncr} {
    set phaseStep 0
    set currentAlgorithm "NewtonLineSearch"

    # Calculate displacement increment for this phase
    set dispDelta [expr {$targetDisp - $currentDisp}]
    set totalSteps [expr {int(abs($dispDelta) / abs($stepIncr))}]

    if {$totalSteps == 0} {
        puts "  Already at target, skipping"
        return $currentDisp
    }

    set dispIncr [expr {$dispDelta / double($totalSteps)}]

    puts "  From: [format %.2f $currentDisp] mm -> To: [format %.2f $targetDisp] mm"
    puts "  Increment: [format %.3f $dispIncr] mm/step, Total steps: $totalSteps"

    # Set integrator for this phase
    integrator DisplacementControl $nodeTag $dofTag $dispIncr

    while {$phaseStep < $totalSteps} {
        incr phaseStep

        # Level 0: Try standard displacement control (0.1mm, 1e-5, 150 iter)
        set ok [analyze 1]

        if {$ok != 0} {
            puts "\n  *** Step $phaseStep FAILED (Level 0: 0.1mm, 1e-5) ***"

            # Level 1: Reduce step to 50%, increase iterations
            puts "  *** Level 1: 0.05mm, 1e-5, 200 iter ***"
            test EnergyIncr 1e-5 200 0
            set reducedIncr1 [expr {$dispIncr * 0.5}]
            integrator DisplacementControl $nodeTag $dofTag $reducedIncr1
            set ok [analyze 2]

            if {$ok == 0} {
                puts "  *** Level 1 SUCCEEDED ***"
                set currentAlgorithm "Disp(0.05mm)"
                test EnergyIncr 1e-5 150 0
                integrator DisplacementControl $nodeTag $dofTag $dispIncr
            } else {
                # Level 2: Smaller step + relaxed tolerance
                puts "  *** Level 2: 0.02mm, 1e-4, 250 iter ***"
                test EnergyIncr 1e-4 250 0
                set reducedIncr2 [expr {$dispIncr * 0.2}]
                integrator DisplacementControl $nodeTag $dofTag $reducedIncr2
                set ok [analyze 5]

                if {$ok == 0} {
                    puts "  *** Level 2 SUCCEEDED ***"
                    set currentAlgorithm "Disp(0.02mm)"
                    test EnergyIncr 1e-5 150 0
                    integrator DisplacementControl $nodeTag $dofTag $dispIncr
                } else {
                    # Level 3: Arc-Length moderate
                    puts "  *** Level 3: ArcLength(0.01, 0.001), 1e-4, 250 iter ***"
                    test EnergyIncr 1e-4 250 0
                    integrator ArcLength 0.01 0.001
                    set ok [analyze 1]

                    if {$ok == 0} {
                        puts "  *** Level 3 SUCCEEDED ***"
                        set currentAlgorithm "Arc(0.01)"
                        test EnergyIncr 1e-5 150 0
                        integrator DisplacementControl $nodeTag $dofTag $dispIncr
                    } else {
                        # Level 4: Arc-Length extreme
                        puts "  *** Level 4: ArcLength(0.001, 0.0001), 1e-3, 300 iter ***"
                        test EnergyIncr 1e-3 300 0
                        integrator ArcLength 0.001 0.0001
                        set ok [analyze 1]

                        if {$ok == 0} {
                            puts "  *** Level 4 SUCCEEDED ***"
                            set currentAlgorithm "Arc(0.001)"
                            test EnergyIncr 1e-5 150 0
                            integrator DisplacementControl $nodeTag $dofTag $dispIncr
                        } else {
                            # Level 5: Micro displacement steps
                            puts "  *** Level 5: Micro 0.0001mm, 1e-2, 500 iter ***"
                            test EnergyIncr 1e-2 500 0
                            set microIncr [expr {$dispIncr * 0.001}]
                            integrator DisplacementControl $nodeTag $dofTag $microIncr
                            set ok [analyze 1000]

                            if {$ok == 0} {
                                puts "  *** Level 5 SUCCEEDED ***"
                                set currentAlgorithm "Micro(0.0001mm)"
                                test EnergyIncr 1e-5 150 0
                                integrator DisplacementControl $nodeTag $dofTag $dispIncr
                            } else {
                                # Level 6: Ultra-relaxed last resort
                                puts "  *** Level 6: Ultra-micro 0.00001mm, 1e-1, 1000 iter ***"
                                test EnergyIncr 1e-1 1000 0
                                set ultraIncr [expr {$dispIncr * 0.0001}]
                                integrator DisplacementControl $nodeTag $dofTag $ultraIncr
                                set ok [analyze 10000]

                                if {$ok == 0} {
                                    puts "  *** Level 6 SUCCEEDED ***"
                                    set currentAlgorithm "Ultra(0.00001mm)"
                                    test EnergyIncr 1e-5 150 0
                                    integrator DisplacementControl $nodeTag $dofTag $dispIncr
                                } else {
                                    puts "\n  *** ALL 7 LEVELS FAILED at step $phaseStep ***"
                                    set currDisp [nodeDisp $nodeTag $dofTag]
                                    puts "  *** Current displacement: [format %.6f $currDisp] mm ***"
                                    # Restore settings
                                    test EnergyIncr 1e-5 150 0
                                    algorithm NewtonLineSearch 0.8
                                    return -999
                                }
                            }
                        }
                    }
                }
            }
        } else {
            set currentAlgorithm "NewtonLineSearch"
        }

        # Get current displacement
        set currDisp [nodeDisp $nodeTag $dofTag]

        # Display progress
        if {[expr $phaseStep % 10] == 0 || $currentAlgorithm != "NewtonLineSearch"} {
            set progress [format %.1f [expr {double($phaseStep)/$totalSteps*100}]]
            puts "    Step $phaseStep/$totalSteps ([format %5.1f $progress]%) | Disp: [format %7.2f $currDisp] mm | Method: $currentAlgorithm"
        }

        flush stdout
    }

    # Return final displacement
    set finalDisp [nodeDisp $nodeTag $dofTag]
    return $finalDisp
}

# Get reference displacement after static load at control point (node 12, 9200mm)
set currentDisp [nodeDisp 12 2]
puts "\nReference displacement at Node 12 (9200mm, control point): [format %.3f $currentDisp] mm"

# Calculate target displacements relative to reference (control at node 12)
set disp12_ref $currentDisp
set targetDisp1 [expr {$disp12_ref - 100.0}]
set targetDisp2 [expr {$disp12_ref - 30.0}]
set targetDisp3 [expr {$disp12_ref - 150.0}]

# Base step increment (direction determined automatically by analyzePhase)
set stepIncrement 0.1

# ========= PHASE 1: Downward 100 mm =========
puts "\n=========================================="
puts "PHASE 1: Downward 100 mm"
puts "=========================================="
set resultDisp [analyzePhase $targetDisp1 $currentDisp 12 2 $stepIncrement]

if {$resultDisp == -999} {
    puts "\n*** PHASE 1 FAILED ***"
    exit -1
}
set currentDisp $resultDisp
puts "  Phase COMPLETED | Final disp: [format %.2f $currentDisp] mm"
puts "================================================\n"

# ========= PHASE 2: Upward 70 mm (Partial Unloading) =========
puts "\n=========================================="
puts "PHASE 2: Upward 70 mm (Partial Unloading)"
puts "=========================================="
set resultDisp [analyzePhase $targetDisp2 $currentDisp 12 2 $stepIncrement]

if {$resultDisp == -999} {
    puts "\n*** PHASE 2 FAILED ***"
    exit -1
}
set currentDisp $resultDisp
puts "  Phase COMPLETED | Final disp: [format %.2f $currentDisp] mm"
puts "================================================\n"

# ========= PHASE 3: Downward 120 mm (Reloading to Failure) =========
puts "\n=========================================="
puts "PHASE 3: Downward 120 mm (Reloading to Failure)"
puts "=========================================="
set resultDisp [analyzePhase $targetDisp3 $currentDisp 12 2 $stepIncrement]

if {$resultDisp == -999} {
    puts "\n*** PHASE 3 FAILED ***"
    exit -1
}
set currentDisp $resultDisp
puts "  Phase COMPLETED | Final disp: [format %.2f $currentDisp] mm"
puts "================================================\n"

# ========= SUMMARY =========
set totalDisp [expr {$currentDisp - $disp12_ref}]
puts "\n================================================"
puts "CYCLIC LOADING COMPLETED SUCCESSFULLY"
puts "================================================"
puts "Reference displacement:      [format %.3f $disp12_ref] mm"
puts "Final displacement:          [format %.3f $currentDisp] mm"
puts "Total displacement change:   [format %.3f $totalDisp] mm"
puts "All three phases completed successfully"
puts "================================================"


