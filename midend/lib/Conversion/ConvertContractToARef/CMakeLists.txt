add_mlir_library(ConvertContractToARefPass
  ConvertContractToARef.cpp
  ARefVerify.cpp
  ARefOptimize.cpp
  ARefGraph.cpp
  ARefMachine.cpp
  ARefSchedule.cpp
  DEPENDS MLIRARefIncGen
  LINK_LIBS PUBLIC
  BuddyARef
  BuddyARefGemm
  BuddyKernelContract
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRPass
  )
