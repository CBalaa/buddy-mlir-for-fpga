add_mlir_library(ConvertContractToARefPass
  ConvertContractToARef.cpp
  ARefVerify.cpp
  ARefOptimize.cpp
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
