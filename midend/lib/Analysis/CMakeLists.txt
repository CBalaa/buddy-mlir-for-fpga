add_mlir_library(BuddyKernelContract
  KernelContract.cpp
  KernelContractCore.cpp

  PARTIAL_SOURCES_INTENDED

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRSCFDialect
  MLIRSideEffectInterfaces
  MLIRViewLikeInterface
)

add_mlir_library(BuddyBOSCAMEAnalysis
  BOSCAMELaunchFacts.cpp
  LinalgComputationFacts.cpp
  LinalgComputationFactsPrinter.cpp

  PARTIAL_SOURCES_INTENDED

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRSideEffectInterfaces
)

add_mlir_library(BuddyARefGemm
  ARefGemm.cpp
  ARefGrid.cpp
  ARefGridHost.cpp
  PARTIAL_SOURCES_INTENDED
  DEPENDS MLIRARefIncGen
  LINK_LIBS PUBLIC
  BuddyARef
  BuddyKernelContract
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRPass
)
