# OpenSees GPU extension for stochastic energy-based concrete damage simulation

This repository contains OpenSees source-code extensions developed for the paper
"Stochastic energy-based framework for damage simulation of concrete structures".

The code is not a full OpenSees distribution. It is a compact source package that
contains the GPU extension, the OpenSees integration files modified to register
new commands/materials/sections/integrators, and the example Tcl scripts used in
the numerical studies.

## Main contributions

This package collects three OpenSees extensions developed for the structural
simulations in the associated paper:

1. CUDA/GPU hybrid fiber sections for stochastic energy-based concrete damage
   computation.
2. `Bond_SP01_SI`, an SI-unit wrapper/adaptation of the OpenSees `Bond_SP01`
   bond-slip material for use with MPa and mm input units.
3. `MultiDOFDisplacementControl`, a static integrator for simultaneously driving
   multiple nodal degrees of freedom with prescribed displacement increments.

## Contents

- `SRC/opensees_gpu/`: CUDA-accelerated hybrid fiber-section implementation,
  GPU kernels, preprocessor/logger utilities, and Tcl section interfaces.
- `SRC/material/uniaxial/Concrete_gpu.*`: GPU-aware concrete material wrapper.
- `SRC/material/uniaxial/Bond_SP01_SI.*`: SI-unit bond-slip material wrapper.
- `SRC/analysis/integrator/MultiDOFDisplacementControl.*`: multi-DOF static
  displacement-control integrator.
- `SRC/material/section/`, `SRC/tcl/`, `SRC/runtime/`, `SRC/interpreter/`,
  `SRC/actor/objectBroker/`, `SRC/classTags.h`, and
  `SRC/element/dispBeamColumn/`: OpenSees integration files modified to expose
  the added commands, materials, sections, and integrator.
- `Win64/`: Visual Studio/OpenSees project files modified for the extension.
- `examples/`: Tcl examples for the structural simulations.
- `LICENSE` and `COPYRIGHT_OPENSEES`: original OpenSees copyright/license terms.
- `NOTICE`: summary of authorship and licensing notes for this extension package.

## Tcl usage

The examples use the following added Tcl-level functionality:

```tcl
uniaxialMaterial Concrete_gpu matTag E0 paramSetID
uniaxialMaterial Bond_SP01_SI matTag fy sy fu su b Rc
section FiberSection2dHybrid secTag { ... }
section FiberSection3dHybrid secTag { ... }
integrator MultiDOFDisplacementControl numDOFs node1 dof1 incr1 node2 dof2 incr2 ...
```

The GPU workflow also includes initialization/data-loading commands implemented
through the modified OpenSees Tcl command interface.

## How to use

1. Obtain a compatible OpenSees source tree.
2. Copy the contents of this repository into the root of that OpenSees source
   tree, preserving the directory structure. Existing files with the same names
   are the integration files modified for this extension.
3. Build the Windows x64 Release configuration with Visual Studio, MSBuild, and
   the NVIDIA CUDA Toolkit installed. The Visual Studio project files use
   `CUDA_PATH` for CUDA, `TCL_ROOT` for Tcl include/lib paths, and `ONEAPI_ROOT`
   for Intel oneAPI library paths where those dependencies are needed.
4. Run the example Tcl files with the resulting `OpenSees.exe`.

The repository intentionally does not include the full OpenSees source tree,
compiled object files, Visual Studio user settings, or `OpenSees.exe` binary.
Those files are either upstream OpenSees material or machine-specific build
outputs.

## Notes for reviewers

This package is source-focused. If a precompiled Windows executable is needed for
review convenience, it should be distributed separately as a release asset rather
than committed to the git repository.
